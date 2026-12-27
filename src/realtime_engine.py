"""Real-time causal streaming Apollo engine with raised-cosine overlap-add & dry/wet sync."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from src.apollo_runner import (
    APOLLO_SAMPLE_RATE,
    ApolloFP16Adapter,
    load_apollo_model,
)
from src.audio_io import additive_high_band, blend_with_low_crossover, resample_audio

RESTORE_MODES = ("additive", "crossover", "full")
CROSSOVER_STEPS_HZ = (6000.0, 8000.0, 10000.0, 12000.0, 14000.0, 16000.0, 18000.0)


@dataclass(frozen=True)
class StreamingPreset:
    name: str
    hop_sec: float
    overlap_sec: float
    pad_left_sec: float
    pad_right_sec: float
    prebuffer_sec: float
    description: str

    @property
    def total_window_sec(self) -> float:
        return self.pad_left_sec + self.hop_sec + self.overlap_sec + self.pad_right_sec

    @property
    def algorithmic_latency_sec(self) -> float:
        return self.hop_sec + self.overlap_sec + self.pad_right_sec


PRESETS = {
    "quality": StreamingPreset(
        name="quality",
        hop_sec=1.00,
        overlap_sec=0.25,
        pad_left_sec=0.75,
        pad_right_sec=0.50,
        prebuffer_sec=0.55,
        description="音質重視（推奨）：広い前後コンテキストで繋ぎ目ノイズ極小・遅延約2.3秒",
    ),
    "ultra_quality": StreamingPreset(
        name="ultra_quality",
        hop_sec=1.50,
        overlap_sec=0.40,
        pad_left_sec=1.00,
        pad_right_sec=0.60,
        prebuffer_sec=0.65,
        description="最高音質：長チャンク＋最大コンテキスト・遅延約3.2秒",
    ),
    "balanced": StreamingPreset(
        name="balanced",
        hop_sec=0.75,
        overlap_sec=0.20,
        pad_left_sec=0.50,
        pad_right_sec=0.35,
        prebuffer_sec=0.42,
        description="バランス：音質と遅延の両立・遅延約1.7秒",
    ),
    "low_latency": StreamingPreset(
        name="low_latency",
        hop_sec=0.50,
        overlap_sec=0.15,
        pad_left_sec=0.35,
        pad_right_sec=0.25,
        prebuffer_sec=0.32,
        description="低遅延寄り：動画視聴時のズレ抑制・遅延約1.2秒",
    ),
}


@dataclass
class EngineStats:
    chunks_processed: int = 0
    silent_chunks_skipped: int = 0
    nonfinite_recoveries: int = 0
    discontinuity_resyncs: int = 0
    warmup_infer_ms: float = 0.0
    last_infer_ms: float = 0.0
    avg_infer_ms: float = 0.0
    last_rtf: float = 0.0
    peak_vram_mb: float = 0.0
    is_silent: bool = False


def soft_limit(audio: np.ndarray, threshold: float = 0.98) -> np.ndarray:
    """Transparent soft limiter above threshold with strict NaN/Inf sanitization."""
    if audio.size == 0:
        return audio
    if not bool(np.isfinite(audio).all()):
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio)))
    if peak <= threshold:
        return audio
    out = audio.copy()
    mask = np.abs(out) > threshold
    sign = np.sign(out[mask])
    excess = (np.abs(out[mask]) - threshold) / (1.0 - threshold)
    out[mask] = sign * (threshold + (1.0 - threshold) * np.tanh(excess))
    return out


class StereoRingBuffer:
    """Thread-safe circular FIFO for interleaved [frames, channels] float32 audio."""

    def __init__(self, capacity_frames: int, channels: int = 2) -> None:
        self.capacity = int(capacity_frames)
        self.channels = int(channels)
        self._buf = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self._lock = threading.Lock()
        self.overflow_count = 0
        self.overflow_frames = 0
        self.discontinuity_seq = 0

    def available(self) -> int:
        with self._lock:
            return self._size

    def clear(self) -> None:
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._size = 0

    def mark_discontinuity(self) -> None:
        """Record an external host stream drop (e.g., WASAPI input_overflow) for worker resync."""
        with self._lock:
            self.discontinuity_seq += 1

    def write_after_discontinuity(self, frames: np.ndarray) -> int:
        """Atomically drop stale pre-gap frames, bump discontinuity_seq, and write post-gap frames."""
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        n = arr.shape[0]
        with self._lock:
            if self._size > 0:
                self.overflow_frames += self._size
            self._read_pos = 0
            self._write_pos = 0
            self._size = 0
            self.overflow_count += 1
            self.discontinuity_seq += 1
            if n == 0:
                return 0
            if n > self.capacity:
                dropped = n - self.capacity
                self.overflow_frames += dropped
                arr = arr[-self.capacity :]
                n = self.capacity
            self._buf[:n] = arr
            self._write_pos = n % self.capacity
            self._size = n
            return n

    def write(self, frames: np.ndarray) -> int:
        """Append [N, C] float32 frames; drops oldest frames on overflow and records discontinuity."""
        data = np.asarray(frames, dtype=np.float32)
        n = data.shape[0]
        if n == 0:
            return 0
        with self._lock:
            if n > self.capacity:
                dropped = self._size + (n - self.capacity)
                data = data[-self.capacity :]
                n = self.capacity
                self._read_pos = 0
                self._write_pos = 0
                self._size = 0
                self.overflow_count += 1
                self.overflow_frames += dropped
                self.discontinuity_seq += 1
            else:
                free = self.capacity - self._size
                if n > free:
                    drop = n - free
                    self._read_pos = (self._read_pos + drop) % self.capacity
                    self._size -= drop
                    self.overflow_count += 1
                    self.overflow_frames += drop
                    self.discontinuity_seq += 1

            first = min(n, self.capacity - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = data[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = data[first:]
            self._write_pos = (self._write_pos + n) % self.capacity
            self._size += n
            return n

    def read(self, n_frames: int) -> Optional[np.ndarray]:
        """Pop exactly n_frames [N, C], or return None if insufficient frames."""
        with self._lock:
            if self._size < n_frames:
                return None
            out = np.empty((n_frames, self.channels), dtype=np.float32)
            first = min(n_frames, self.capacity - self._read_pos)
            out[:first] = self._buf[self._read_pos : self._read_pos + first]
            rem = n_frames - first
            if rem > 0:
                out[first:] = self._buf[:rem]
            self._read_pos = (self._read_pos + n_frames) % self.capacity
            self._size -= n_frames
            return out

    def read_with_meta(self, n_frames: int) -> Tuple[Optional[np.ndarray], int]:
        """Pop n_frames alongside current discontinuity_seq atomically."""
        with self._lock:
            if self._size < n_frames:
                return None, self.discontinuity_seq
            out = np.empty((n_frames, self.channels), dtype=np.float32)
            first = min(n_frames, self.capacity - self._read_pos)
            out[:first] = self._buf[self._read_pos : self._read_pos + first]
            rem = n_frames - first
            if rem > 0:
                out[first:] = self._buf[:rem]
            self._read_pos = (self._read_pos + n_frames) % self.capacity
            self._size -= n_frames
            return out, self.discontinuity_seq


class PairedOutputRingBuffer:
    """Thread-safe FIFO storing time-aligned (dry, wet) stereo pairs for instant bypass."""

    def __init__(self, capacity_frames: int, channels: int = 2) -> None:
        self.capacity = int(capacity_frames)
        self.channels = int(channels)
        self._dry = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._wet = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self._lock = threading.Lock()
        self.overflow_count = 0
        self.overflow_frames = 0
        self.underrun_count = 0

    def available(self) -> int:
        with self._lock:
            return self._size

    def clear(self) -> None:
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._size = 0

    def mark_discontinuity(self) -> None:
        """Record an external host stream drop (e.g., WASAPI input_overflow) for worker resync."""
        with self._lock:
            self.discontinuity_seq += 1

    def write_after_discontinuity(self, frames: np.ndarray) -> int:
        """Atomically drop stale pre-gap frames, bump discontinuity_seq, and write post-gap frames."""
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        n = arr.shape[0]
        with self._lock:
            if self._size > 0:
                self.overflow_frames += self._size
            self._read_pos = 0
            self._write_pos = 0
            self._size = 0
            self.overflow_count += 1
            self.discontinuity_seq += 1
            if n == 0:
                return 0
            if n > self.capacity:
                dropped = n - self.capacity
                self.overflow_frames += dropped
                arr = arr[-self.capacity :]
                n = self.capacity
            self._buf[:n] = arr
            self._write_pos = n % self.capacity
            self._size = n
            return n

    def write_pair(self, dry: np.ndarray, wet: np.ndarray) -> int:
        """Append time-aligned [N, C] dry and wet frames."""
        n = dry.shape[0]
        if n == 0:
            return 0
        with self._lock:
            if n > self.capacity:
                dropped = self._size + (n - self.capacity)
                dry = dry[-self.capacity :]
                wet = wet[-self.capacity :]
                n = self.capacity
                self._read_pos = 0
                self._write_pos = 0
                self._size = 0
                self.overflow_count += 1
                self.overflow_frames += dropped
            else:
                free = self.capacity - self._size
                if n > free:
                    drop = n - free
                    self._read_pos = (self._read_pos + drop) % self.capacity
                    self._size -= drop
                    self.overflow_count += 1
                    self.overflow_frames += drop

            first = min(n, self.capacity - self._write_pos)
            self._dry[self._write_pos : self._write_pos + first] = dry[:first]
            self._wet[self._write_pos : self._write_pos + first] = wet[:first]
            rem = n - first
            if rem > 0:
                self._dry[:rem] = dry[first:]
                self._wet[:rem] = wet[first:]
            self._write_pos = (self._write_pos + n) % self.capacity
            self._size += n
            return n

    def read_pair(self, n_frames: int) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Read exactly n_frames of (dry, wet). Returns (zeros, zeros, True) on underrun."""
        with self._lock:
            if self._size < n_frames:
                self.underrun_count += 1
                z = np.zeros((n_frames, self.channels), dtype=np.float32)
                return z, z, True
            dry_out = np.empty((n_frames, self.channels), dtype=np.float32)
            wet_out = np.empty((n_frames, self.channels), dtype=np.float32)
            first = min(n_frames, self.capacity - self._read_pos)
            dry_out[:first] = self._dry[self._read_pos : self._read_pos + first]
            wet_out[:first] = self._wet[self._read_pos : self._read_pos + first]
            rem = n_frames - first
            if rem > 0:
                dry_out[first:] = self._dry[:rem]
                wet_out[first:] = self._wet[:rem]
            self._read_pos = (self._read_pos + n_frames) % self.capacity
            self._size -= n_frames
            return dry_out, wet_out, False

    def read_pair_into(self, dry_dst: np.ndarray, wet_dst: np.ndarray, n_frames: int) -> Tuple[int, bool]:
        """Zero-allocation read into caller buffers.

        If fewer than n_frames are available, drains whatever remains (for smooth fade-out),
        increments underrun_count, and returns (frames_read, True).
        """
        with self._lock:
            if self._size >= n_frames:
                take = n_frames
                underrun = False
            else:
                take = self._size
                underrun = True
                self.underrun_count += 1

            if take > 0:
                first = min(take, self.capacity - self._read_pos)
                dry_dst[:first] = self._dry[self._read_pos : self._read_pos + first]
                wet_dst[:first] = self._wet[self._read_pos : self._read_pos + first]
                rem = take - first
                if rem > 0:
                    dry_dst[first:take] = self._dry[:rem]
                    wet_dst[first:take] = self._wet[:rem]
                self._read_pos = (self._read_pos + take) % self.capacity
                self._size -= take
            return take, underrun

    def trim_excess(self, max_frames: int) -> int:
        """Emergency cap: drop oldest buffered audio if latency grows beyond max_frames."""
        with self._lock:
            if self._size <= max_frames:
                return 0
            drop = self._size - max_frames
            self._read_pos = (self._read_pos + drop) % self.capacity
            self._size -= drop
            return drop


class StreamingApolloProcessor:
    """Causal overlap-add streaming processor for Apollo (44.1 kHz internal, any I/O SR)."""

    def __init__(
        self,
        io_sr: int = 48_000,
        channels: int = 2,
        preset: StreamingPreset = PRESETS["quality"],
        use_fp16: bool = True,
        restore_mode: str = "additive",
        crossover_hz: Optional[float] = 12000.0,
        checkpoint: str = "official",
        device: str = "auto",
        silence_threshold: float = 1e-5,
        *,
        expected_sha256: Optional[str] = None,
    ) -> None:
        if preset.overlap_sec > preset.hop_sec:
            raise ValueError("overlap_sec must be <= hop_sec for causal overlap-add.")
        if restore_mode not in RESTORE_MODES:
            raise ValueError(f"restore_mode must be one of {RESTORE_MODES}, got {restore_mode}")

        self.io_sr = int(io_sr)
        self.channels = int(channels)
        self.preset = preset
        self.use_fp16 = bool(use_fp16)
        self.restore_mode = restore_mode
        self.crossover_hz = float(crossover_hz) if crossover_hz is not None else 12000.0
        self.checkpoint = checkpoint
        self.expected_sha256 = expected_sha256
        self.silence_threshold = float(silence_threshold)
        self.model_meta: dict = {}

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.hop_samples = int(round(preset.hop_sec * self.io_sr))
        self.overlap_samples = int(round(preset.overlap_sec * self.io_sr))
        self.pad_left_samples = int(round(preset.pad_left_sec * self.io_sr))
        self.pad_right_samples = int(round(preset.pad_right_sec * self.io_sr))
        self.total_win_samples = (
            self.pad_left_samples + self.hop_samples + self.overlap_samples + self.pad_right_samples
        )

        # C1-smooth raised-cosine crossfade curves (fade_in + fade_out == 1.0 exactly)
        if self.overlap_samples > 0:
            t = np.linspace(0.0, 1.0, self.overlap_samples, endpoint=False, dtype=np.float32)
            self._fade_in = (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)[None, :]
            self._fade_out = (1.0 - self._fade_in).astype(np.float32)
        else:
            self._fade_in = np.empty((1, 0), dtype=np.float32)
            self._fade_out = np.empty((1, 0), dtype=np.float32)

        self.model = None
        self.adapter: Optional[ApolloFP16Adapter] = None
        self.stats = EngineStats()
        self._infer_ema_ms: float = 0.0
        self._need_resync_fade = False
        self.reset_state()

    @property
    def effective_fp16(self) -> bool:
        return bool(self.use_fp16 and self.device.type == "cuda")

    def reset_state(self) -> None:
        """Reset streaming history buffers (e.g., on startup or stream restart)."""
        self._history = np.zeros((self.channels, self.pad_left_samples), dtype=np.float32)
        self._overlap_tail_wet = np.zeros((self.channels, self.overlap_samples), dtype=np.float32)
        self._started = False
        self._need_resync_fade = False

    def handle_discontinuity(self) -> None:
        """Reset sliding history & OLA tail after an input drop so disjoint audio is never stitched."""
        self.stats.discontinuity_resyncs += 1
        self._history = np.zeros((self.channels, self.pad_left_samples), dtype=np.float32)
        self._overlap_tail_wet.fill(0.0)
        self._started = False
        self._need_resync_fade = True

    def load(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        self.model, self.model_meta = load_apollo_model(
            self.checkpoint,
            self.device,
            expected_sha256=self.expected_sha256,
        )
        self.adapter = ApolloFP16Adapter(self.model)

        # Warmup on exact streaming window size so first live chunk has zero JIT lag
        warm_samples_44k = int(round(self.preset.total_window_sec * APOLLO_SAMPLE_RATE))
        dummy = torch.zeros((1, self.channels, warm_samples_44k), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            out_w = self.adapter(dummy, use_fp16=self.effective_fp16)
            if not bool(torch.isfinite(out_w).all()):
                raise RuntimeError("Apollo warmup output contained NaN or Inf.")
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            # Measure steady-state inference duration (2nd pass, after kernel JIT) for prebuffer sizing
            tw0 = time.perf_counter()
            out_w2 = self.adapter(dummy, use_fp16=self.effective_fp16)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.stats.warmup_infer_ms = (time.perf_counter() - tw0) * 1000.0
        del dummy, out_w, out_w2

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.stats.peak_vram_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 1
            )
        return time.perf_counter() - t0

    def unload(self) -> None:
        self.adapter = None
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _run_apollo_window(self, window_io: np.ndarray) -> np.ndarray:
        """Run Apollo on [channels, total_win_samples] at io_sr, returning same shape at io_sr."""
        win_44k = resample_audio(window_io, self.io_sr, APOLLO_SAMPLE_RATE)
        tensor_in = torch.from_numpy(np.ascontiguousarray(win_44k)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            if self.adapter is not None:
                out_tensor = self.adapter(tensor_in, use_fp16=self.effective_fp16)
            else:
                out_tensor = self.model(tensor_in)

        out_44k = out_tensor.squeeze(0).float().cpu().numpy()
        if not bool(np.isfinite(out_44k).all()):
            self.stats.nonfinite_recoveries += 1
            return window_io.copy()

        out_io = resample_audio(out_44k, APOLLO_SAMPLE_RATE, self.io_sr)
        target_len = window_io.shape[-1]
        if out_io.shape[-1] > target_len:
            out_io = out_io[:, :target_len]
        elif out_io.shape[-1] < target_len:
            out_io = np.pad(out_io, ((0, 0), (0, target_len - out_io.shape[-1])))
        if not bool(np.isfinite(out_io).all()):
            self.stats.nonfinite_recoveries += 1
            return window_io.copy()
        return np.ascontiguousarray(out_io, dtype=np.float32)

    def push_and_process(
        self,
        new_frames_interleaved: np.ndarray,
        on_hop: Optional[Callable[[np.ndarray, np.ndarray], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> list[Tuple[np.ndarray, np.ndarray]]:
        """Feed [N, C] frames at io_sr and emit time-aligned (dry, wet) [hop, C] hops.

        If on_hop is provided, publishes each hop immediately as soon as it finishes so the
        output ring never waits behind multiple queued hops. Checks cancel_event between hops.
        """
        if self.model is None:
            raise RuntimeError("Call load() before push_and_process().")

        if not bool(np.isfinite(new_frames_interleaved).all()):
            self.stats.nonfinite_recoveries += 1
            new_frames_interleaved = np.nan_to_num(
                new_frames_interleaved, nan=0.0, posinf=0.0, neginf=0.0
            )

        chunk_c_t = np.ascontiguousarray(new_frames_interleaved.T, dtype=np.float32)
        self._history = np.concatenate([self._history, chunk_c_t], axis=-1)

        emitted: list[Tuple[np.ndarray, np.ndarray]] = []
        valid_len = self.hop_samples + self.overlap_samples

        while self._history.shape[-1] >= self.total_win_samples:
            if cancel_event is not None and cancel_event.is_set():
                break

            window = self._history[:, : self.total_win_samples]
            dry_valid = window[:, self.pad_left_samples : self.pad_left_samples + valid_len]
            dry_hop = window[:, self.pad_left_samples : self.pad_left_samples + self.hop_samples].copy()

            peak = float(np.max(np.abs(window)))
            t0 = time.perf_counter()

            if peak < self.silence_threshold:
                wet_valid = np.zeros_like(dry_valid)
                self.stats.silent_chunks_skipped += 1
                self.stats.is_silent = True
            else:
                self.stats.is_silent = False
                wet_window = self._run_apollo_window(window)

                if not bool(np.isfinite(wet_window).all()):
                    self.stats.nonfinite_recoveries += 1
                    wet_window = window.copy()
                    self._overlap_tail_wet.fill(0.0)

                mode = self.restore_mode
                xover = self.crossover_hz
                guard = min(2048, self.pad_left_samples, self.pad_right_samples)
                g_start = self.pad_left_samples - guard
                g_end = self.pad_left_samples + valid_len + guard

                if mode == "additive" and xover is not None and xover > 0:
                    blended = additive_high_band(
                        window[:, g_start:g_end],
                        wet_window[:, g_start:g_end],
                        self.io_sr,
                        crossover_hz=xover,
                        wet_mix=1.0,
                    )
                    wet_valid = blended[:, guard : guard + valid_len]
                elif mode == "crossover" and xover is not None and xover > 0:
                    blended = blend_with_low_crossover(
                        window[:, g_start:g_end],
                        wet_window[:, g_start:g_end],
                        self.io_sr,
                        crossover_hz=xover,
                        wet_mix=1.0,
                    )
                    wet_valid = blended[:, guard : guard + valid_len]
                else:
                    wet_valid = wet_window[:, self.pad_left_samples : self.pad_left_samples + valid_len]

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    self.stats.peak_vram_mb = round(
                        torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 1
                    )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.chunks_processed += 1
            if not self.stats.is_silent:
                self.stats.last_infer_ms = elapsed_ms
                self._infer_ema_ms = (
                    elapsed_ms if self._infer_ema_ms == 0.0 else 0.8 * self._infer_ema_ms + 0.2 * elapsed_ms
                )
                self.stats.avg_infer_ms = self._infer_ema_ms
                self.stats.last_rtf = (elapsed_ms / 1000.0) / self.preset.hop_sec

            # Raised-cosine overlap-add
            wet_hop = wet_valid[:, : self.hop_samples].copy()
            if self._started and self.overlap_samples > 0:
                wet_hop[:, : self.overlap_samples] = (
                    self._overlap_tail_wet + wet_valid[:, : self.overlap_samples] * self._fade_in
                )
            if self.overlap_samples > 0:
                self._overlap_tail_wet = (
                    wet_valid[:, self.hop_samples : self.hop_samples + self.overlap_samples] * self._fade_out
                )
            self._started = True

            if self._need_resync_fade:
                self._need_resync_fade = False
                flen = min(self.hop_samples, max(1, int(0.010 * self.io_sr)))
                ramp = np.linspace(0.0, 1.0, flen, dtype=np.float32)[None, :]
                wet_hop[:, :flen] *= ramp
                dry_hop[:, :flen] *= ramp

            wet_hop = soft_limit(wet_hop, threshold=0.98)

            self._history = self._history[:, self.hop_samples :]

            pair = (np.ascontiguousarray(dry_hop.T), np.ascontiguousarray(wet_hop.T))
            if on_hop is not None:
                on_hop(pair[0], pair[1])
            emitted.append(pair)

        return emitted

    def flush(self) -> list[Tuple[np.ndarray, np.ndarray]]:
        """Flush remaining audio in history (used for offline file streaming verification)."""
        zeros = np.zeros((self.total_win_samples, self.channels), dtype=np.float32)
        return self.push_and_process(zeros)
