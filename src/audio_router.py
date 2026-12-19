"""Windows WASAPI real-time audio router connecting virtual input -> Apollo GPU -> DAC output."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import sounddevice as sd

from src.dsp_effects import DSPFinishChain
from src.realtime_engine import (
    PairedOutputRingBuffer,
    StereoRingBuffer,
    StreamingApolloProcessor,
)


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: int
    is_default_input: bool
    is_default_output: bool


def get_wasapi_devices() -> Tuple[List[AudioDeviceInfo], List[AudioDeviceInfo]]:
    """Return (inputs, outputs) filtered to Windows WASAPI when available."""
    hostapis = sd.query_hostapis()
    wasapi_idx = None
    for idx, api in enumerate(hostapis):
        if "WASAPI" in api["name"].upper():
            wasapi_idx = idx
            break

    default_in, default_out = sd.default.device
    if wasapi_idx is not None:
        default_in = hostapis[wasapi_idx]["default_input_device"]
        default_out = hostapis[wasapi_idx]["default_output_device"]

    inputs: List[AudioDeviceInfo] = []
    outputs: List[AudioDeviceInfo] = []

    for idx, dev in enumerate(sd.query_devices()):
        if wasapi_idx is not None and dev["hostapi"] != wasapi_idx:
            continue
        info = AudioDeviceInfo(
            index=idx,
            name=dev["name"],
            hostapi=hostapis[dev["hostapi"]]["name"],
            max_input_channels=int(dev["max_input_channels"]),
            max_output_channels=int(dev["max_output_channels"]),
            default_samplerate=int(round(dev["default_samplerate"])),
            is_default_input=(idx == default_in),
            is_default_output=(idx == default_out),
        )
        if info.max_input_channels >= 2:
            inputs.append(info)
        if info.max_output_channels >= 2:
            outputs.append(info)

    return inputs, outputs


def resolve_device(spec: Optional[str], is_input: bool) -> AudioDeviceInfo:
    """Resolve device by index, substring match, or smart default (CABLE Output / default DAC)."""
    inputs, outputs = get_wasapi_devices()
    pool = inputs if is_input else outputs
    if not pool:
        raise RuntimeError(f"No stereo WASAPI {'input' if is_input else 'output'} devices found.")

    if spec is None:
        if is_input:
            # Prefer VB-Cable / Virtual Cable automatically for input
            for d in pool:
                name_up = d.name.upper()
                if "CABLE OUTPUT" in name_up or "VB-AUDIO" in name_up or "VIRTUAL" in name_up:
                    return d
            for d in pool:
                if d.is_default_input:
                    return d
            return pool[0]
        else:
            for d in pool:
                if d.is_default_output:
                    return d
            return pool[0]

    # Try exact integer device index first
    try:
        target_idx = int(spec)
        for d in pool:
            if d.index == target_idx:
                return d
    except ValueError:
        pass

    # Substring match (case-insensitive)
    needle = spec.lower()
    matches = [d for d in pool if needle in d.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return matches[0]

    kind = "input" if is_input else "output"
    available = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in pool)
    raise ValueError(f"Could not find WASAPI {kind} device matching '{spec}'. Available:\n{available}")


class RealtimeAudioRouter:
    """Coordinates WASAPI input -> background GPU Apollo worker -> WASAPI output."""

    def __init__(
        self,
        processor: StreamingApolloProcessor,
        input_device: AudioDeviceInfo,
        output_device: AudioDeviceInfo,
        blocksize: int = 512,
        wet_mix: float = 1.0,
        bypass: bool = False,
        output_volume: float = 1.0,
        dsp_chain: Optional[DSPFinishChain] = None,
    ) -> None:
        self.processor = processor
        self.input_device = input_device
        self.output_device = output_device
        self.sr = processor.io_sr
        self.channels = processor.channels
        self.blocksize = int(blocksize)
        self.dsp_chain = dsp_chain if dsp_chain is not None else DSPFinishChain(sr=self.sr, channels=self.channels)

        # Live interactive parameters (read safely from audio callback)
        self.bypass = bool(bypass)
        self.wet_mix = float(np.clip(wet_mix, 0.0, 1.0))
        self.output_volume = float(np.clip(output_volume, 0.0, 1.0))
        self.muted = False
        self._current_mix = 0.0 if self.bypass else self.wet_mix
        self._current_gain = self._volume_to_gain(self.output_volume, self.muted)
        self._mix_ramp_step = 1.0 / max(1, int(0.020 * self.sr))  # 20 ms click-free crossfade
        self._gain_ramp_step = 1.0 / max(1, int(0.015 * self.sr))  # 15 ms click-free volume ramp

        # Buffers sized generously for quality-first streaming
        in_cap = int(round((processor.preset.total_window_sec + 3.0) * self.sr))
        out_cap = int(round((processor.preset.hop_sec * 4.0 + 2.0) * self.sr))
        self.in_ring = StereoRingBuffer(in_cap, channels=self.channels)
        self.out_ring = PairedOutputRingBuffer(out_cap, channels=self.channels)

        self.prebuffer_frames = int(
            round(min(processor.preset.hop_sec * 0.9, max(0.35, processor.preset.prebuffer_sec)) * self.sr)
        )
        self.max_output_buffer_frames = int(
            round((processor.preset.hop_sec * 2.0 + processor.preset.prebuffer_sec) * self.sr)
        )
        self._playback_primed = False
        self.input_peak_db: float = -99.0
        self.output_peak_db: float = -99.0
        self.input_lr_db: Tuple[float, float] = (-99.0, -99.0)
        self.output_lr_db: Tuple[float, float] = (-99.0, -99.0)

        # Rolling 2048-sample buffers for 30fps live Dry vs Wet FFT visualizer in GUI
        self._spec_len = 2048
        self._spec_lock = threading.Lock()
        self._spec_dry = np.zeros(self._spec_len, dtype=np.float32)
        self._spec_wet = np.zeros(self._spec_len, dtype=np.float32)

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._in_stream: Optional[sd.InputStream] = None
        self._out_stream: Optional[sd.OutputStream] = None
        self.worker_error: Optional[BaseException] = None
        self.drift_trims = 0

    @staticmethod
    def _volume_to_gain(vol: float, muted: bool) -> float:
        """Perceptual audio volume taper (0.0 -> silence, 1.0 -> 0 dB unity)."""
        if muted or vol <= 1e-4:
            return 0.0
        v = float(np.clip(vol, 0.0, 1.0))
        return v * v

    def _push_spectrum_tap(self, dry: np.ndarray, processed: np.ndarray) -> None:
        d_mono = np.mean(dry, axis=1).astype(np.float32)
        w_mono = np.mean(processed, axis=1).astype(np.float32)
        n = min(len(d_mono), self._spec_len)
        if self._spec_lock.acquire(blocking=False):
            try:
                if n >= self._spec_len:
                    self._spec_dry[:] = d_mono[-self._spec_len :]
                    self._spec_wet[:] = w_mono[-self._spec_len :]
                else:
                    self._spec_dry[:-n] = self._spec_dry[n:]
                    self._spec_dry[-n:] = d_mono
                    self._spec_wet[:-n] = self._spec_wet[n:]
                    self._spec_wet[-n:] = w_mono
            finally:
                self._spec_lock.release()

    def get_spectrum_snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return copies of the latest 2048-sample mono (dry, processed) buffers."""
        with self._spec_lock:
            return self._spec_dry.copy(), self._spec_wet.copy()

    def _input_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if indata.size:
            p_l = float(np.max(np.abs(indata[:, 0])))
            p_r = float(np.max(np.abs(indata[:, 1]))) if indata.shape[1] > 1 else p_l
            self.input_lr_db = (20.0 * float(np.log10(p_l + 1e-6)), 20.0 * float(np.log10(p_r + 1e-6)))
            self.input_peak_db = max(self.input_lr_db)
        else:
            self.input_lr_db = (-99.0, -99.0)
            self.input_peak_db = -99.0

        if indata.shape[1] == 1 and self.channels == 2:
            stereo = np.repeat(indata, 2, axis=1)
            self.in_ring.write(stereo)
        else:
            self.in_ring.write(indata[:, : self.channels])

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._playback_primed:
            if self.out_ring.available() >= self.prebuffer_frames:
                self._playback_primed = True
            else:
                outdata.fill(0.0)
                self.output_peak_db = -99.0
                self.output_lr_db = (-99.0, -99.0)
                return

        dry, wet, underrun = self.out_ring.read_pair(frames)
        if underrun:
            self._playback_primed = False
            outdata.fill(0.0)
            self.output_peak_db = -99.0
            self.output_lr_db = (-99.0, -99.0)
            return

        # Apply optional studio DSP finish chain on the wet branch so Bypass compares raw Dry vs AI+DSP
        wet_finished = self.dsp_chain.process(wet) if self.dsp_chain is not None else wet

        target_mix = 0.0 if self.bypass else float(np.clip(self.wet_mix, 0.0, 1.0))
        cur = self._current_mix

        if abs(target_mix - cur) < 1e-6:
            if cur <= 0.0:
                outdata[:] = dry
            elif cur >= 1.0:
                outdata[:] = wet_finished
            else:
                outdata[:] = dry * (1.0 - cur) + wet_finished * cur
        else:
            # Per-sample linear ramp (~20 ms) so instant ON/OFF & mix changes have zero clicks
            direction = 1.0 if target_mix > cur else -1.0
            ramp = cur + direction * self._mix_ramp_step * np.arange(1, frames + 1, dtype=np.float32)
            if direction > 0:
                ramp = np.minimum(ramp, target_mix)
            else:
                ramp = np.maximum(ramp, target_mix)
            self._current_mix = float(ramp[-1])
            mix_col = ramp[:, None]
            outdata[:] = dry * (1.0 - mix_col) + wet_finished * mix_col

        self._push_spectrum_tap(dry, outdata)

        # Apply click-free master output volume (works identically in AI ON and BYPASS modes)
        target_gain = self._volume_to_gain(self.output_volume, self.muted)
        cur_g = self._current_gain
        if abs(target_gain - cur_g) < 1e-6:
            if cur_g <= 0.0:
                outdata.fill(0.0)
            elif cur_g < 0.9999:
                outdata *= cur_g
        else:
            direction = 1.0 if target_gain > cur_g else -1.0
            g_ramp = cur_g + direction * self._gain_ramp_step * np.arange(1, frames + 1, dtype=np.float32)
            if direction > 0:
                g_ramp = np.minimum(g_ramp, target_gain)
            else:
                g_ramp = np.maximum(g_ramp, target_gain)
            self._current_gain = float(g_ramp[-1])
            outdata *= g_ramp[:, None]

        if outdata.size:
            p_l = float(np.max(np.abs(outdata[:, 0])))
            p_r = float(np.max(np.abs(outdata[:, 1]))) if outdata.shape[1] > 1 else p_l
            self.output_lr_db = (20.0 * float(np.log10(p_l + 1e-6)), 20.0 * float(np.log10(p_r + 1e-6)))
            self.output_peak_db = max(self.output_lr_db)
        else:
            self.output_lr_db = (-99.0, -99.0)
            self.output_peak_db = -99.0

    def _gpu_worker(self) -> None:
        read_chunk = max(self.blocksize, int(round(0.05 * self.sr)))  # 50 ms polling chunk
        try:
            while not self._stop_event.is_set():
                avail = self.in_ring.available()
                if avail < read_chunk:
                    time.sleep(0.005)
                    continue

                # Drain all currently available input frames into processor
                data = self.in_ring.read(avail)
                if data is None:
                    continue

                pairs = self.processor.push_and_process(data)
                for dry_hop, wet_hop in pairs:
                    self.out_ring.write_pair(dry_hop, wet_hop)

                # Guard against slow input/output crystal clock drift over long sessions
                trimmed = self.out_ring.trim_excess(self.max_output_buffer_frames)
                if trimmed > 0:
                    self.drift_trims += 1
        except BaseException as exc:  # noqa: BLE001
            self.worker_error = exc
            self._stop_event.set()

    def start(self) -> None:
        self.processor.reset_state()
        if self.dsp_chain is not None:
            self.dsp_chain.reset_state()
        self.in_ring.clear()
        self.out_ring.clear()
        self._playback_primed = False
        self._stop_event.clear()
        self.worker_error = None

        self._worker_thread = threading.Thread(target=self._gpu_worker, name="ApolloGPUWorker", daemon=True)
        self._worker_thread.start()

        self._in_stream = sd.InputStream(
            device=self.input_device.index,
            samplerate=self.sr,
            channels=self.channels,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._input_callback,
        )
        self._out_stream = sd.OutputStream(
            device=self.output_device.index,
            samplerate=self.sr,
            channels=self.channels,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._output_callback,
        )
        self._in_stream.start()
        self._out_stream.start()

    def stop(self) -> None:
        self._stop_event.set()
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        self._in_stream = None
        self._out_stream = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3.0)
            self._worker_thread = None

    @property
    def buffered_output_sec(self) -> float:
        return self.out_ring.available() / self.sr

    @property
    def estimated_total_latency_sec(self) -> float:
        return self.processor.preset.algorithmic_latency_sec + self.buffered_output_sec
