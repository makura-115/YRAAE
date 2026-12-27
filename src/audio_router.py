"""Windows WASAPI real-time audio router connecting virtual input -> Apollo GPU -> DAC output.

Phase 2 improvements:
- Prebuffer priming delay absorbs next-hop inference time (including silence -> active transitions).
- Underrun recovery fades out remaining sub-block frames and fades in smoothly on resume.
- Bidirectional subtle clock-drift resampling (+/-0.15% max, dry & wet locked) prevents dropouts
  and unbounded latency creep between independent virtual-cable and USB DAC clocks.
- Input discontinuity detection resyncs processor history & OLA tail cleanly.
- Reduced callback load: pre-allocated buffers, DSP skipped during bypass, meter/FFT offloaded.
- Full stream health telemetry: PortAudio status flags, callback exception guard, unexpected stop.
"""

from __future__ import annotations

import math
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


def is_virtual_cable_input(dev: AudioDeviceInfo) -> bool:
    name_up = dev.name.upper()
    return "CABLE OUTPUT" in name_up or "VB-AUDIO" in name_up or "VIRTUAL CABLE" in name_up


def is_virtual_cable_output(dev: AudioDeviceInfo) -> bool:
    name_up = dev.name.upper()
    return "CABLE INPUT" in name_up or "CABLE IN " in name_up or "VB-AUDIO" in name_up


def is_self_loop_route(in_dev: AudioDeviceInfo, out_dev: AudioDeviceInfo) -> bool:
    """Detect virtual-cable feedback loop (e.g. CABLE Output -> CABLE Input)."""
    return is_virtual_cable_input(in_dev) and is_virtual_cable_output(out_dev)


def _make_wasapi_extra():
    """Return WasapiSettings(auto_convert=True) so 48 kHz streams work on 96/192/384 kHz DACs."""
    wasapi_cls = getattr(sd, "WasapiSettings", None)
    if callable(wasapi_cls):
        try:
            return wasapi_cls(auto_convert=True)
        except Exception:  # noqa: BLE001
            return None
    return None


def check_audio_device_format(
    in_dev: AudioDeviceInfo,
    out_dev: AudioDeviceInfo,
    sr: int,
    channels: int = 2,
) -> None:
    """Validate that input and output devices support the requested stereo float32 rate."""
    if is_self_loop_route(in_dev, out_dev):
        raise ValueError(
            f"Virtual cable feedback loop detected: '{in_dev.name}' -> '{out_dev.name}'. "
            "Select a physical DAC/speakers as output."
        )
    extra = _make_wasapi_extra()
    check_in = getattr(sd, "check_input_settings", None)
    if callable(check_in):
        try:
            if extra is not None:
                check_in(device=in_dev.index, channels=channels, dtype="float32", samplerate=sr, extra_settings=extra)
            else:
                check_in(device=in_dev.index, channels=channels, dtype="float32", samplerate=sr)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Input device [{in_dev.index}] '{in_dev.name}' does not support "
                f"{sr} Hz / {channels}ch float32: {exc}"
            ) from exc
    check_out = getattr(sd, "check_output_settings", None)
    if callable(check_out):
        try:
            if extra is not None:
                check_out(device=out_dev.index, channels=channels, dtype="float32", samplerate=sr, extra_settings=extra)
            else:
                check_out(device=out_dev.index, channels=channels, dtype="float32", samplerate=sr)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Output device [{out_dev.index}] '{out_dev.name}' does not support "
                f"{sr} Hz / {channels}ch float32: {exc}"
            ) from exc


def resolve_device(
    spec: Optional[str],
    is_input: bool,
    allow_fallback_input: bool = False,
) -> AudioDeviceInfo:
    """Resolve WASAPI device by exact index, unique substring, or safe default."""
    inputs, outputs = get_wasapi_devices()
    pool = inputs if is_input else outputs
    kind = "input" if is_input else "output"
    if not pool:
        raise RuntimeError(f"No stereo WASAPI {kind} devices found.")

    if spec is None:
        if is_input:
            vb_matches = [d for d in pool if is_virtual_cable_input(d)]
            if len(vb_matches) == 1:
                return vb_matches[0]
            if len(vb_matches) > 1:
                available = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in vb_matches)
                raise ValueError(
                    "Multiple virtual cable input devices found; specify --input-device explicitly:\n"
                    + available
                )
            if not allow_fallback_input:
                available = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in pool)
                raise ValueError(
                    "VB-Cable ('CABLE Output') was not detected. Refusing to auto-capture a microphone.\n"
                    "Install VB-Cable or pass --input-device explicitly. Available inputs:\n"
                    + available
                )
            for d in pool:
                if d.is_default_input:
                    return d
            return pool[0]
        else:
            for d in pool:
                if d.is_default_output:
                    return d
            return pool[0]

    spec_str = str(spec).strip()
    if spec_str.isdigit():
        target_idx = int(spec_str)
        for d in pool:
            if d.index == target_idx:
                return d
        available = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in pool)
        raise ValueError(f"WASAPI {kind} device index [{target_idx}] not found. Available:\n{available}")

    needle = spec_str.lower()
    exact_matches = [d for d in pool if d.name.lower() == needle]
    if len(exact_matches) == 1:
        return exact_matches[0]

    matches = [d for d in pool if needle in d.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        listed = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in matches)
        raise ValueError(
            f"Ambiguous WASAPI {kind} device '{spec_str}' matched multiple devices; specify index:\n{listed}"
        )

    available = "\n".join(f"  [{d.index}] {d.name} ({d.default_samplerate} Hz)" for d in pool)
    raise ValueError(f"Could not find WASAPI {kind} device matching '{spec_str}'. Available:\n{available}")


class _PairedDriftResampler:
    """Lightweight continuous fractional-ratio linear resampler for +/-0.15% clock drift absorption.

    Processes dry and wet with identical phase/ratio so A/B bypass stays 0-sample aligned.
    """

    def __init__(self, channels: int = 2) -> None:
        self.channels = channels
        self.reset()

    def reset(self) -> None:
        self._buf_d = np.empty((0, self.channels), dtype=np.float32)
        self._buf_w = np.empty((0, self.channels), dtype=np.float32)
        self._pos = 0.0

    def pull(
        self,
        ring: PairedOutputRingBuffer,
        n_out: int,
        ratio: float,
        dry_dst: np.ndarray,
        wet_dst: np.ndarray,
    ) -> Tuple[int, bool]:
        """Pull n_out frames at playback step `ratio` (1.001 = slightly faster, 0.999 = slightly slower)."""
        if abs(ratio - 1.0) < 1e-6 and len(self._buf_d) == 0:
            return ring.read_pair_into(dry_dst, wet_dst, n_out)

        # Calculate exact input samples needed to cover output indices [0..n_out-1]
        end_pos = self._pos + (n_out - 1) * ratio
        needed_total = int(math.floor(end_pos)) + 2
        shortfall = needed_total - len(self._buf_d)

        underrun = False
        if shortfall > 0:
            tmp_d = np.empty((shortfall, self.channels), dtype=np.float32)
            tmp_w = np.empty((shortfall, self.channels), dtype=np.float32)
            got, underrun = ring.read_pair_into(tmp_d, tmp_w, shortfall)
            if got > 0:
                if len(self._buf_d) == 0:
                    self._buf_d = tmp_d[:got].copy()
                    self._buf_w = tmp_w[:got].copy()
                else:
                    self._buf_d = np.vstack((self._buf_d, tmp_d[:got]))
                    self._buf_w = np.vstack((self._buf_w, tmp_w[:got]))

        if len(self._buf_d) < 2:
            take = len(self._buf_d)
            if take > 0:
                dry_dst[:take] = self._buf_d
                wet_dst[:take] = self._buf_w
            self.reset()
            return take, True

        # Determine how many valid output samples we can interpolate
        max_idx = len(self._buf_d) - 1
        positions = self._pos + np.arange(n_out, dtype=np.float64) * ratio
        valid_mask = positions <= (max_idx - 1e-9)
        valid_n = int(np.sum(valid_mask))
        if valid_n == 0:
            self.reset()
            return 0, True

        pos_v = positions[:valid_n]
        idx0 = np.floor(pos_v).astype(np.int64)
        frac = (pos_v - idx0).astype(np.float32)[:, None]
        idx1 = np.minimum(idx0 + 1, max_idx)

        dry_dst[:valid_n] = self._buf_d[idx0] * (1.0 - frac) + self._buf_d[idx1] * frac
        wet_dst[:valid_n] = self._buf_w[idx0] * (1.0 - frac) + self._buf_w[idx1] * frac

        next_pos = self._pos + valid_n * ratio
        consume = int(math.floor(next_pos))
        if consume > 0:
            self._buf_d = self._buf_d[consume:]
            self._buf_w = self._buf_w[consume:]
            self._pos = next_pos - consume
        else:
            self._pos = next_pos

        return valid_n, (underrun or valid_n < n_out)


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
        muted: bool = False,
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
        self.muted = bool(muted)
        self._current_mix = 0.0 if self.bypass else self.wet_mix
        self._current_gain = 0.0
        self._mix_ramp_step = 1.0 / max(1, int(0.020 * self.sr))
        self._gain_ramp_step = 1.0 / max(1, int(0.015 * self.sr))

        # Buffers sized generously for quality-first streaming
        in_cap = int(round((processor.preset.total_window_sec + 3.0) * self.sr))
        out_cap = int(round((processor.preset.hop_sec * 4.5 + 2.0) * self.sr))
        self.in_ring = StereoRingBuffer(in_cap, channels=self.channels)
        self.out_ring = PairedOutputRingBuffer(out_cap, channels=self.channels)

        # Prebuffer design: hold playback for prebuffer_sec after first hop arrives so next hop's
        # GPU compute (~270-440 ms) finishes before hop 0 drains, without adding a full extra hop.
        self.prebuffer_frames = int(round(max(0.25, processor.preset.prebuffer_sec) * self.sr))
        self._prime_hold_remaining = self.prebuffer_frames
        self._prime_hop_seen = False
        self._playback_primed = False
        self._need_resume_fade = False

        # Bidirectional clock-drift servo (targets hop + prebuffer right after each hop write)
        self._target_post_hop_frames = float(processor.hop_samples + self.prebuffer_frames)
        self._buf_ema_frames: Optional[float] = None
        self._drift_ratio: float = 1.0
        self._drift_resampler = _PairedDriftResampler(channels=self.channels)
        self.max_output_buffer_frames = int(
            round((processor.preset.hop_sec * 3.5 + processor.preset.prebuffer_sec) * self.sr)
        )
        self.drift_trims = 0

        # Pre-allocated callback scratch buffers (avoids per-callback heap allocation)
        self._cb_dry = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        self._cb_wet = np.zeros((self.blocksize, self.channels), dtype=np.float32)

        # Lightweight visualization tap (meter & mono FFT computed on UI thread, NOT in callback!)
        self._spec_len = 2048
        self._tap_lock = threading.Lock()
        self._tap_in = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        self._tap_out = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        self._spec_dry = np.zeros((self._spec_len, self.channels), dtype=np.float32)
        self._spec_mix = np.zeros((self._spec_len, self.channels), dtype=np.float32)

        # Stream & callback health telemetry
        self.host_input_overflows = 0
        self.host_output_underflows = 0
        self.host_status_events = 0
        self.missing_output_frames = 0
        self.callback_error: Optional[BaseException] = None
        self.stream_unexpected_stop = False
        self._stopping_pending = False

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._in_stream: Optional[sd.InputStream] = None
        self._out_stream: Optional[sd.OutputStream] = None
        self.worker_error: Optional[BaseException] = None
        self._last_in_discontinuity = 0

    @staticmethod
    def _volume_to_gain(vol: float, muted: bool) -> float:
        """Perceptual audio volume taper (0.0 -> silence, 1.0 -> 0 dB unity)."""
        if muted or vol <= 1e-4:
            return 0.0
        v = float(np.clip(vol, 0.0, 1.0))
        return v * v

    @staticmethod
    def _lr_peak_db(stereo: np.ndarray) -> Tuple[float, float]:
        if stereo.size == 0 or not bool(np.isfinite(stereo).all()):
            return (-99.0, -99.0)
        p_l = float(np.max(np.abs(stereo[:, 0])))
        p_r = float(np.max(np.abs(stereo[:, 1]))) if stereo.shape[1] > 1 else p_l
        return (20.0 * float(np.log10(p_l + 1e-6)), 20.0 * float(np.log10(p_r + 1e-6)))

    @property
    def input_lr_db(self) -> Tuple[float, float]:
        with self._tap_lock:
            snap = self._tap_in.copy()
        return self._lr_peak_db(snap)

    @property
    def output_lr_db(self) -> Tuple[float, float]:
        with self._tap_lock:
            snap = self._tap_out.copy()
        return self._lr_peak_db(snap)

    @property
    def input_peak_db(self) -> float:
        return max(self.input_lr_db)

    @property
    def output_peak_db(self) -> float:
        return max(self.output_lr_db)

    @property
    def drift_ppm(self) -> float:
        return (self._drift_ratio - 1.0) * 1_000_000.0

    def get_spectrum_snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return mono copies of latest 2048-sample (dry, pre-volume mix) buffers."""
        with self._tap_lock:
            d_s = self._spec_dry.copy()
            m_s = self._spec_mix.copy()
        d_mono = np.nan_to_num(np.mean(d_s, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        m_mono = np.nan_to_num(np.mean(m_s, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return d_mono, m_mono

    def get_ui_telemetry_snapshot(self) -> Tuple[Tuple[float, float], Tuple[float, float], np.ndarray, np.ndarray]:
        """Single lock acquisition for 30fps GUI meters + dual-trace spectrum."""
        with self._tap_lock:
            in_b = self._tap_in.copy()
            out_b = self._tap_out.copy()
            d_s = self._spec_dry.copy()
            m_s = self._spec_mix.copy()
        in_lr = self._lr_peak_db(in_b)
        out_lr = self._lr_peak_db(out_b)
        d_mono = np.nan_to_num(np.mean(d_s, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        m_mono = np.nan_to_num(np.mean(m_s, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return in_lr, out_lr, d_mono, m_mono

    def _on_stream_finished(self) -> None:
        if not self._stop_event.is_set():
            self.stream_unexpected_stop = True

    def _input_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        try:
            if status:
                self.host_status_events += 1
                if getattr(status, "input_overflow", False):
                    self.host_input_overflows += 1

            if indata.shape[1] == 1 and self.channels == 2:
                stereo = np.repeat(indata, 2, axis=1)
            else:
                stereo = indata[:, : self.channels]

            self.in_ring.write(stereo)

            if self._tap_lock.acquire(blocking=False):
                try:
                    n = min(frames, self._tap_in.shape[0])
                    self._tap_in[:n] = stereo[:n]
                finally:
                    self._tap_lock.release()
        except BaseException as exc:  # noqa: BLE001
            self.callback_error = exc

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        try:
            if status:
                self.host_status_events += 1
                if getattr(status, "output_underflow", False):
                    self.host_output_underflows += 1

            if not self._playback_primed:
                avail = self.out_ring.available()
                hop_n = self.processor.hop_samples
                if avail >= hop_n + self.prebuffer_frames:
                    self._playback_primed = True
                    self._prime_hop_seen = True
                    self._prime_hold_remaining = 0
                elif avail >= hop_n or self._prime_hop_seen:
                    self._prime_hop_seen = True
                    self._prime_hold_remaining -= frames
                    if self._prime_hold_remaining <= 0 and avail >= frames:
                        self._playback_primed = True
                if not self._playback_primed:
                    outdata.fill(0.0)
                    if self._tap_lock.acquire(blocking=False):
                        try:
                            self._tap_out.fill(0.0)
                        finally:
                            self._tap_lock.release()
                    return

            if frames == self.blocksize:
                dry = self._cb_dry
                wet = self._cb_wet
            else:
                dry = np.empty((frames, self.channels), dtype=np.float32)
                wet = np.empty((frames, self.channels), dtype=np.float32)

            got, underrun = self._drift_resampler.pull(
                self.out_ring, frames, self._drift_ratio, dry, wet
            )

            if underrun:
                self.missing_output_frames += max(0, frames - got)
                self._playback_primed = False
                self._prime_hop_seen = False
                self._prime_hold_remaining = self.prebuffer_frames
                self._need_resume_fade = True
                self._drift_resampler.reset()
                if got == 0:
                    outdata.fill(0.0)
                    if self._tap_lock.acquire(blocking=False):
                        try:
                            self._tap_out.fill(0.0)
                        finally:
                            self._tap_lock.release()
                    return
                # Smooth fade-out on whatever partial frames remained so underrun never clicks
                fade_out = np.linspace(1.0, 0.0, got, dtype=np.float32)[:, None]
                dry[:got] *= fade_out
                wet[:got] *= fade_out
                dry[got:].fill(0.0)
                wet[got:].fill(0.0)

            target_mix = 0.0 if self.bypass else float(np.clip(self.wet_mix, 0.0, 1.0))
            cur = self._current_mix

            # Skip DSP completely when fully bypassed to cut callback load
            if target_mix <= 0.0 and cur <= 1e-6:
                outdata[:] = dry
            else:
                wet_finished = self.dsp_chain.process(wet) if self.dsp_chain is not None else wet
                if abs(target_mix - cur) < 1e-6:
                    if cur >= 1.0:
                        outdata[:] = wet_finished
                    else:
                        outdata[:] = dry * (1.0 - cur) + wet_finished * cur
                else:
                    direction = 1.0 if target_mix > cur else -1.0
                    ramp = cur + direction * self._mix_ramp_step * np.arange(1, frames + 1, dtype=np.float32)
                    if direction > 0:
                        ramp = np.minimum(ramp, target_mix)
                    else:
                        ramp = np.maximum(ramp, target_mix)
                    self._current_mix = float(ramp[-1])
                    mix_col = ramp[:, None]
                    outdata[:] = dry * (1.0 - mix_col) + wet_finished * mix_col

            if self._need_resume_fade and not underrun:
                self._need_resume_fade = False
                flen = min(frames, max(1, int(0.010 * self.sr)))
                outdata[:flen] *= np.linspace(0.0, 1.0, flen, dtype=np.float32)[:, None]

            # Copy dry & pre-volume mix into non-blocking UI tap before master volume
            if self._tap_lock.acquire(blocking=False):
                try:
                    n_s = min(frames, self._spec_len)
                    if n_s >= self._spec_len:
                        self._spec_dry[:] = dry[-self._spec_len :]
                        self._spec_mix[:] = outdata[-self._spec_len :]
                    else:
                        self._spec_dry[:-n_s] = self._spec_dry[n_s:]
                        self._spec_dry[-n_s:] = dry[:n_s]
                        self._spec_mix[:-n_s] = self._spec_mix[n_s:]
                        self._spec_mix[-n_s:] = outdata[:n_s]
                finally:
                    self._tap_lock.release()

            # Apply click-free master output volume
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

            # Final finiteness guard before DAC
            if not bool(np.isfinite(outdata).all()):
                outdata.fill(0.0)

            if self._tap_lock.acquire(blocking=False):
                try:
                    n = min(frames, self._tap_out.shape[0])
                    self._tap_out[:n] = outdata[:n]
                finally:
                    self._tap_lock.release()
        except BaseException as exc:  # noqa: BLE001
            self.callback_error = exc
            outdata.fill(0.0)

    def _update_drift_servo(self) -> None:
        """Adjust subtle +/-0.15% clock-drift ratio based on smoothed post-hop buffer depth."""
        avail = float(self.out_ring.available())
        if self._buf_ema_frames is None:
            self._buf_ema_frames = avail
        else:
            self._buf_ema_frames = 0.85 * self._buf_ema_frames + 0.15 * avail

        err_sec = (self._buf_ema_frames - self._target_post_hop_frames) / self.sr
        if abs(err_sec) < 0.15:
            # Inside deadband: lock cleanly to unity 1.0 (zero resampling cost)
            self._drift_ratio = 1.0
        else:
            # Proportional gentle correction clamped to +/-0.15% (+/-1500 ppm, imperceptible pitch)
            corr = float(np.clip(err_sec * 0.0012, -0.0015, 0.0015))
            self._drift_ratio = 1.0 + corr

    def _publish_hop(self, dry_hop: np.ndarray, wet_hop: np.ndarray) -> None:
        self.out_ring.write_pair(dry_hop, wet_hop)
        self._update_drift_servo()
        trimmed = self.out_ring.trim_excess(self.max_output_buffer_frames)
        if trimmed > 0:
            self.drift_trims += 1
            if self.dsp_chain is not None:
                self.dsp_chain.reset_state()

    def _gpu_worker(self) -> None:
        read_chunk = max(self.blocksize, int(round(0.05 * self.sr)))
        try:
            while not self._stop_event.is_set():
                avail = self.in_ring.available()
                if avail < read_chunk:
                    time.sleep(0.005)
                    continue

                data, disc_seq = self.in_ring.read_with_meta(avail)
                if data is None:
                    continue

                if disc_seq != self._last_in_discontinuity:
                    self._last_in_discontinuity = disc_seq
                    self.processor.handle_discontinuity()
                    if self.dsp_chain is not None:
                        self.dsp_chain.reset_state()

                self.processor.push_and_process(
                    data,
                    on_hop=self._publish_hop,
                    cancel_event=self._stop_event,
                )
        except BaseException as exc:  # noqa: BLE001
            self.worker_error = exc
            self._stop_event.set()

    def _open_stream(self, cls, **kwargs):
        extra = _make_wasapi_extra()
        if extra is not None:
            try:
                return cls(**kwargs, extra_settings=extra, finished_callback=self._on_stream_finished)
            except TypeError:
                pass
        try:
            return cls(**kwargs, finished_callback=self._on_stream_finished)
        except TypeError:
            # Compatibility with simple test mocks that don't accept finished_callback/extra_settings
            return cls(**kwargs)

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            raise RuntimeError("Router is already running or waiting for previous worker to stop.")

        self.processor.reset_state()
        if self.dsp_chain is not None:
            self.dsp_chain.reset_state()
        self.in_ring.clear()
        self.out_ring.clear()
        self._drift_resampler.reset()
        self._buf_ema_frames = None
        self._drift_ratio = 1.0
        self._playback_primed = False
        self._prime_hop_seen = False
        self._prime_hold_remaining = self.prebuffer_frames
        self._need_resume_fade = False
        self._current_mix = 0.0 if self.bypass else float(np.clip(self.wet_mix, 0.0, 1.0))
        self._current_gain = 0.0
        self._last_in_discontinuity = self.in_ring.discontinuity_seq
        self.host_input_overflows = 0
        self.host_output_underflows = 0
        self.host_status_events = 0
        self.missing_output_frames = 0
        self.callback_error = None
        self.stream_unexpected_stop = False
        self._stop_event.clear()
        self._stopping_pending = False
        self.worker_error = None

        try:
            self._in_stream = self._open_stream(
                sd.InputStream,
                device=self.input_device.index,
                samplerate=self.sr,
                channels=self.channels,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._input_callback,
            )
            self._out_stream = self._open_stream(
                sd.OutputStream,
                device=self.output_device.index,
                samplerate=self.sr,
                channels=self.channels,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._output_callback,
            )
            self._worker_thread = threading.Thread(
                target=self._gpu_worker, name="ApolloGPUWorker", daemon=True
            )
            self._worker_thread.start()
            self._in_stream.start()
            self._out_stream.start()
        except BaseException:
            self.stop()
            raise

    def stop(self, timeout: float = 3.0) -> bool:
        """Stop streams and worker idempotently. Returns True if worker fully exited."""
        self._stop_event.set()
        for attr in ("_out_stream", "_in_stream"):
            stream = getattr(self, attr, None)
            if stream is not None:
                try:
                    try:
                        stream.stop()
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    try:
                        stream.close()
                    except Exception:  # noqa: BLE001
                        pass
                    setattr(self, attr, None)

        worker = self._worker_thread
        if worker is not None:
            if worker.is_alive():
                worker.join(timeout=timeout)
            if worker.is_alive():
                self._stopping_pending = True
                return False
            self._worker_thread = None
            self._stopping_pending = False
        return True

    @property
    def is_worker_alive(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def buffered_output_sec(self) -> float:
        return self.out_ring.available() / self.sr

    @property
    def estimated_total_latency_sec(self) -> float:
        """Steady-state algorithmic + prebuffer latency (stable, separate from sawtooth buf)."""
        return self.processor.preset.algorithmic_latency_sec + (self.prebuffer_frames / self.sr)
