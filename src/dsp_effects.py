"""Zero-latency stateful studio finishing DSP chain (Exciter, 3-Band EQ, Stereo Width)."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from src.realtime_engine import soft_limit


@dataclass
class DSPParams:
    enabled: bool = True
    exciter: float = 0.15       # 0.0 .. 1.0 (subtle harmonic sheen & punch)
    eq_low_db: float = 0.0      # -6.0 .. +6.0 dB @ 80 Hz Low Shelf
    eq_mid_db: float = 0.0      # -6.0 .. +6.0 dB @ 3500 Hz Vocal Presence Peak
    eq_air_db: float = 0.0      # -6.0 .. +6.0 dB @ 14000 Hz Air Shelf
    stereo_width: float = 1.00  # 0.80 .. 1.40 (1.00 = neutral)


def _biquad_low_shelf(sr: int, freq: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    """RBJ Audio EQ Cookbook low-shelf biquad returned as [1, 6] SOS."""
    if abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    sqrt_a = math.sqrt(a)

    b0 = a * ((a + 1.0) - (a - 1.0) * cw + 2.0 * sqrt_a * alpha)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw)
    b2 = a * ((a + 1.0) - (a - 1.0) * cw - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) + (a - 1.0) * cw + 2.0 * sqrt_a * alpha
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw)
    a2 = (a + 1.0) + (a - 1.0) * cw - 2.0 * sqrt_a * alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf(sr: int, freq: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    """RBJ Audio EQ Cookbook high-shelf biquad returned as [1, 6] SOS."""
    if abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    sqrt_a = math.sqrt(a)

    b0 = a * ((a + 1.0) + (a - 1.0) * cw + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cw - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) - (a - 1.0) * cw + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
    a2 = (a + 1.0) - (a - 1.0) * cw - 2.0 * sqrt_a * alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_peaking(sr: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking EQ biquad returned as [1, 6] SOS."""
    if abs(gain_db) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class DSPFinishChain:
    """Stateful real-time DSP finishing chain for [frames, channels] float32 callbacks."""

    def __init__(self, sr: int = 48_000, channels: int = 2, params: DSPParams | None = None) -> None:
        self.sr = int(sr)
        self.channels = int(channels)
        self._lock = threading.Lock()
        self.params = params if params is not None else DSPParams()

        # Pre-computed Butterworth high-pass SOS filters for Harmonic Exciter
        self._exc_hp_in = butter(2, min(5500.0, sr * 0.42), btype="highpass", fs=sr, output="sos")
        self._exc_hp_out = butter(2, min(7000.0, sr * 0.44), btype="highpass", fs=sr, output="sos")

        self._eq_sos = np.zeros((3, 6), dtype=np.float64)
        self._eq_active = False
        self._rebuild_eq_sos()
        self.reset_state()

    def reset_state(self) -> None:
        with self._lock:
            self._zi_eq = np.zeros((3, 2, self.channels), dtype=np.float64)
            self._zi_exc_in = np.zeros((self._exc_hp_in.shape[0], 2, self.channels), dtype=np.float64)
            self._zi_exc_out = np.zeros((self._exc_hp_out.shape[0], 2, self.channels), dtype=np.float64)

    def _rebuild_eq_sos(self) -> None:
        p = self.params
        self._eq_sos = np.vstack(
            [
                _biquad_low_shelf(self.sr, 80.0, p.eq_low_db, q=0.707),
                _biquad_peaking(self.sr, 3500.0, p.eq_mid_db, q=1.0),
                _biquad_high_shelf(self.sr, min(14000.0, self.sr * 0.42), p.eq_air_db, q=0.707),
            ]
        )
        self._eq_active = (
            abs(p.eq_low_db) >= 1e-3 or abs(p.eq_mid_db) >= 1e-3 or abs(p.eq_air_db) >= 1e-3
        )

    def update(self, **kwargs) -> None:
        """Thread-safe real-time parameter update from GUI sliders."""
        with self._lock:
            eq_changed = False
            for key, val in kwargs.items():
                if not hasattr(self.params, key):
                    continue
                if key == "enabled":
                    self.params.enabled = bool(val)
                elif key == "exciter":
                    self.params.exciter = float(np.clip(val, 0.0, 1.0))
                elif key in ("eq_low_db", "eq_mid_db", "eq_air_db"):
                    setattr(self.params, key, float(np.clip(val, -6.0, 6.0)))
                    eq_changed = True
                elif key == "stereo_width":
                    self.params.stereo_width = float(np.clip(val, 0.80, 1.40))
            if eq_changed:
                self._rebuild_eq_sos()

    def process(self, frames: np.ndarray) -> np.ndarray:
        """Process [N, C] float32 block in-place-safe fashion with zero added latency."""
        with self._lock:
            p = self.params
            if not p.enabled:
                return frames

            x = frames.astype(np.float64, copy=True)

            # 1. Harmonic Exciter (restores crisp upper harmonics & micro-punch)
            if p.exciter > 1e-4:
                hi, self._zi_exc_in = sosfilt(self._exc_hp_in, x, axis=0, zi=self._zi_exc_in)
                # Asymmetric soft saturation produces both even (gloss) and odd (air) harmonics
                drive = 2.2
                shaped = np.tanh(drive * hi + 0.18 * (hi * hi)) / drive - hi
                harmonics, self._zi_exc_out = sosfilt(
                    self._exc_hp_out, shaped, axis=0, zi=self._zi_exc_out
                )
                # Studio-safe blend ceiling (0.0 .. 0.45)
                x = x + (p.exciter * 0.45) * harmonics

            # 2. 3-Band Mastering EQ (Low 80 Hz / Vocal 3.5 kHz / Air 14 kHz)
            if self._eq_active:
                x, self._zi_eq = sosfilt(self._eq_sos, x, axis=0, zi=self._zi_eq)

            # 3. Mid/Side Stereo Width (for 2ch stereo)
            if self.channels == 2 and abs(p.stereo_width - 1.0) > 1e-4:
                mid = 0.5 * (x[:, 0] + x[:, 1])
                side = 0.5 * (x[:, 0] - x[:, 1]) * p.stereo_width
                x[:, 0] = mid + side
                x[:, 1] = mid - side

            out = x.astype(np.float32)
            return soft_limit(out, threshold=0.985)
