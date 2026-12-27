"""Zero-latency stateful studio finishing DSP chain (2x Oversampled Exciter, 3-Band EQ, Width).

Design guarantees:
- Audio callback never acquires a mutex: UI updates swap an immutable _DSPSnapshot reference.
- Strict NaN/Inf defense on input and output with automatic state reset and click-free fade-in.
- Zero stale IIR state replay: re-enabling EQ/Exciter/DSP resets state cleanly & crossfades.
- Click-free EQ coefficient changes via dual-filter crossfade across one block.
- 2x oversampled Exciter nonlinear stage with 20 kHz anti-aliasing to suppress audible foldback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, ellip, sosfilt

from src.realtime_engine import soft_limit


@dataclass
class DSPParams:
    enabled: bool = True
    exciter: float = 0.15       # 0.0 .. 1.0 (subtle harmonic sheen & punch)
    eq_low_db: float = 0.0      # -6.0 .. +6.0 dB @ 80 Hz Low Shelf
    eq_mid_db: float = 0.0      # -6.0 .. +6.0 dB @ 3500 Hz Vocal Presence Peak
    eq_air_db: float = 0.0      # -6.0 .. +6.0 dB @ 14000 Hz Air Shelf
    stereo_width: float = 1.00  # 0.80 .. 1.40 (1.00 = neutral)


@dataclass(frozen=True)
class _DSPSnapshot:
    enabled: bool
    exciter: float
    eq_low_db: float
    eq_mid_db: float
    eq_air_db: float
    stereo_width: float
    eq_sos: np.ndarray
    eq_active: bool
    eq_version: int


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


def _ramp_vector(current: float, target: float, n: int, step: float) -> tuple[np.ndarray, float]:
    if abs(target - current) < 1e-6:
        return np.full(n, target, dtype=np.float64), target
    direction = 1.0 if target > current else -1.0
    vec = current + direction * step * np.arange(1, n + 1, dtype=np.float64)
    if direction > 0:
        vec = np.minimum(vec, target)
    else:
        vec = np.maximum(vec, target)
    return vec, float(vec[-1])


class DSPFinishChain:
    """Lockless-callback, stateful studio DSP finishing chain for [N, C] float32 blocks."""

    def __init__(self, sr: int = 48_000, channels: int = 2, params: DSPParams | None = None) -> None:
        self.sr = int(sr)
        self.channels = int(channels)
        self.params = params if params is not None else DSPParams()

        # Band-limit Exciter sidechain input to 5.5 kHz .. 13.5 kHz so audible harmonic sparkle
        # (2nd/3rd harmonics = 11..24 kHz) is preserved while ultrasonic 17-18 kHz fundamentals
        # cannot generate 5th-harmonic foldback aliasing at 96 kHz (5*17k=85k -> 11kHz).
        self._exc_hp_in = butter(2, min(5500.0, sr * 0.42), btype="highpass", fs=sr, output="sos")
        self._exc_lp_in = butter(4, min(13500.0, sr * 0.30), btype="lowpass", fs=sr, output="sos")
        self._exc_hp_out = butter(2, min(7000.0, sr * 0.44), btype="highpass", fs=sr, output="sos")
        # 6th-order Elliptic anti-imaging / anti-aliasing lowpass at 2x rate:
        # +/-0.1 dB flat passband up to 19.2 kHz (0.40 * sr) with >=70 dB stopband rejection by 30 kHz.
        aa_pass = min(19200.0, sr * 0.40)
        self._exc_aa_up = ellip(6, 0.1, 70.0, aa_pass, btype="lowpass", fs=sr * 2, output="sos")
        self._exc_aa_dn = ellip(6, 0.1, 70.0, aa_pass, btype="lowpass", fs=sr * 2, output="sos")

        self._eq_version = 1
        self._snapshot = self._make_snapshot(self.params, self._eq_version)

        # Audio-thread-exclusive states (never touched by UI thread directly)
        self._reset_flag = False
        self._applied_eq_version = self._eq_version
        self._applied_eq_sos = self._snapshot.eq_sos
        self._applied_eq_active = self._snapshot.eq_active
        self._applied_exc_active = self._snapshot.exciter > 1e-4

        self._cur_dsp_mix = 1.0 if self._snapshot.enabled else 0.0
        self._cur_exciter = self._snapshot.exciter
        self._cur_width = self._snapshot.stereo_width
        self._ramp_step = 1.0 / max(1, int(0.015 * self.sr))  # 15 ms smooth transitions
        self._need_recovery_fade = False
        self._reset_to_dry_mix = False
        self.nonfinite_events = 0

        self._init_filter_states()

    def _init_filter_states(self) -> None:
        self._zi_eq = np.zeros((3, 2, self.channels), dtype=np.float64)
        self._zi_exc_in = np.zeros((self._exc_hp_in.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_exc_lp_in = np.zeros((self._exc_lp_in.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_exc_up = np.zeros((self._exc_aa_up.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_exc_dn = np.zeros((self._exc_aa_dn.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_exc_out = np.zeros((self._exc_hp_out.shape[0], 2, self.channels), dtype=np.float64)

    def _make_snapshot(self, p: DSPParams, eq_version: int) -> _DSPSnapshot:
        eq_sos = np.vstack(
            [
                _biquad_low_shelf(self.sr, 80.0, p.eq_low_db, q=0.707),
                _biquad_peaking(self.sr, 3500.0, p.eq_mid_db, q=1.0),
                _biquad_high_shelf(self.sr, min(14000.0, self.sr * 0.42), p.eq_air_db, q=0.707),
            ]
        )
        eq_active = (
            abs(p.eq_low_db) >= 1e-3 or abs(p.eq_mid_db) >= 1e-3 or abs(p.eq_air_db) >= 1e-3
        )
        return _DSPSnapshot(
            enabled=bool(p.enabled),
            exciter=float(p.exciter),
            eq_low_db=float(p.eq_low_db),
            eq_mid_db=float(p.eq_mid_db),
            eq_air_db=float(p.eq_air_db),
            stereo_width=float(p.stereo_width),
            eq_sos=eq_sos,
            eq_active=eq_active,
            eq_version=eq_version,
        )

    def reset_state(self, fade_in: bool = False, crossfade_from_dry: bool = False) -> None:
        """Request clean filter state reset (safe to call from UI or audio thread)."""
        self._reset_flag = True
        if fade_in:
            self._need_recovery_fade = True
        if crossfade_from_dry:
            self._reset_to_dry_mix = True

    def update(self, **kwargs) -> None:
        """Compute new coefficients on caller thread and atomically publish immutable snapshot."""
        eq_changed = False
        for key, val in kwargs.items():
            if not hasattr(self.params, key):
                continue
            if key == "enabled":
                self.params.enabled = bool(val)
            elif key == "exciter":
                f = float(val)
                if math.isfinite(f):
                    self.params.exciter = float(np.clip(f, 0.0, 1.0))
            elif key in ("eq_low_db", "eq_mid_db", "eq_air_db"):
                f = float(val)
                if math.isfinite(f):
                    clamped = float(np.clip(f, -6.0, 6.0))
                    if abs(getattr(self.params, key) - clamped) > 1e-6:
                        setattr(self.params, key, clamped)
                        eq_changed = True
            elif key == "stereo_width":
                f = float(val)
                if math.isfinite(f):
                    self.params.stereo_width = float(np.clip(f, 0.80, 1.40))

        if eq_changed:
            self._eq_version += 1
        self._snapshot = self._make_snapshot(self.params, self._eq_version)

    def _run_oversampled_exciter(self, x: np.ndarray, exc_vec: np.ndarray) -> np.ndarray:
        """2x oversampled asymmetric soft-saturation exciter to avoid audible aliasing."""
        hi, self._zi_exc_in = sosfilt(self._exc_hp_in, x, axis=0, zi=self._zi_exc_in)
        hi, self._zi_exc_lp_in = sosfilt(self._exc_lp_in, hi, axis=0, zi=self._zi_exc_lp_in)

        # 2x zero-stuffed upsampling + anti-imaging filter
        n, c = hi.shape
        up = np.zeros((n * 2, c), dtype=np.float64)
        up[0::2] = hi * 2.0
        up_filt, self._zi_exc_up = sosfilt(self._exc_aa_up, up, axis=0, zi=self._zi_exc_up)

        # Asymmetric soft saturation produces both even (gloss) and odd (air) harmonics
        drive = 2.2
        shaped = np.tanh(drive * up_filt + 0.18 * (up_filt * up_filt)) / drive - up_filt

        # Anti-aliasing filter before decimation back to 1x
        dn_filt, self._zi_exc_dn = sosfilt(self._exc_aa_dn, shaped, axis=0, zi=self._zi_exc_dn)
        dec = dn_filt[0::2]

        harmonics, self._zi_exc_out = sosfilt(self._exc_hp_out, dec, axis=0, zi=self._zi_exc_out)
        return x + (exc_vec[:, None] * 0.45) * harmonics

    def process(self, frames: np.ndarray) -> np.ndarray:
        """Process [N, C] float32 block with zero locking, NaN safety, and click-free transitions."""
        n = frames.shape[0]
        if n == 0:
            return frames

        snap = self._snapshot

        # Deferred reset request
        if self._reset_flag:
            self._reset_flag = False
            self._init_filter_states()
            self._applied_eq_version = snap.eq_version
            self._applied_eq_sos = snap.eq_sos
            self._applied_eq_active = snap.eq_active
            self._applied_exc_active = snap.exciter > 1e-4
            if self._reset_to_dry_mix:
                self._reset_to_dry_mix = False
                # Smoothly crossfade from continuous dry signal into fresh DSP output (zero drop to 0.0!)
                self._cur_dsp_mix = 0.0

        # Strict NaN/Inf defense on input
        if not bool(np.isfinite(frames).all()):
            self.nonfinite_events += 1
            self._init_filter_states()
            self._need_recovery_fade = True
            clean_in = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            clean_in = frames

        # Smooth DSP overall ON/OFF mix
        target_dsp_mix = 1.0 if snap.enabled else 0.0
        if target_dsp_mix <= 0.0 and self._cur_dsp_mix <= 1e-6:
            # Fully disabled: clear stale IIR states once so future re-enable never replays history
            if self._applied_eq_active or self._applied_exc_active:
                self._init_filter_states()
                self._applied_eq_active = False
                self._applied_exc_active = False
            return clean_in

        dsp_mix_vec, self._cur_dsp_mix = _ramp_vector(self._cur_dsp_mix, target_dsp_mix, n, self._ramp_step)

        x = clean_in.astype(np.float64, copy=True)

        # 1. 2x Oversampled Harmonic Exciter (with smooth amount ramp & stale-state clear)
        target_exc = snap.exciter
        if target_exc > 1e-4 or self._cur_exciter > 1e-4:
            if not self._applied_exc_active:
                # Clear stale exciter IIR states on re-enable
                self._zi_exc_in.fill(0.0)
                self._zi_exc_lp_in.fill(0.0)
                self._zi_exc_up.fill(0.0)
                self._zi_exc_dn.fill(0.0)
                self._zi_exc_out.fill(0.0)
                self._applied_exc_active = True
            exc_vec, self._cur_exciter = _ramp_vector(self._cur_exciter, target_exc, n, self._ramp_step)
            x = self._run_oversampled_exciter(x, exc_vec)
            if target_exc <= 1e-4 and self._cur_exciter <= 1e-4:
                self._applied_exc_active = False
                self._zi_exc_in.fill(0.0)
                self._zi_exc_lp_in.fill(0.0)
                self._zi_exc_up.fill(0.0)
                self._zi_exc_dn.fill(0.0)
                self._zi_exc_out.fill(0.0)

        # 2. 3-Band Mastering EQ (zero stale replay + click-free crossfade on coefficient change)
        if not snap.eq_active:
            if self._applied_eq_active:
                # Crossfade smoothly from old EQ out to dry x, then zero EQ state
                y_old, _ = sosfilt(self._applied_eq_sos, x, axis=0, zi=self._zi_eq)
                fade = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
                x = y_old * (1.0 - fade) + x * fade
                self._zi_eq.fill(0.0)
                self._applied_eq_active = False
                self._applied_eq_sos = snap.eq_sos
                self._applied_eq_version = snap.eq_version
        else:
            if not self._applied_eq_active:
                # Re-enabling EQ from flat: ALWAYS start from clean zeroed state + short crossfade!
                self._zi_eq.fill(0.0)
                y_new, self._zi_eq = sosfilt(snap.eq_sos, x, axis=0, zi=self._zi_eq)
                fade = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
                x = x * (1.0 - fade) + y_new * fade
                self._applied_eq_active = True
                self._applied_eq_sos = snap.eq_sos
                self._applied_eq_version = snap.eq_version
            elif snap.eq_version != self._applied_eq_version:
                # Dual-filter crossfade across this block so dragging EQ sliders never clicks
                y_old, _ = sosfilt(self._applied_eq_sos, x, axis=0, zi=self._zi_eq)
                zi_new = np.zeros_like(self._zi_eq)
                y_new, zi_new = sosfilt(snap.eq_sos, x, axis=0, zi=zi_new)
                fade = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
                x = y_old * (1.0 - fade) + y_new * fade
                self._zi_eq = zi_new
                self._applied_eq_sos = snap.eq_sos
                self._applied_eq_version = snap.eq_version
            else:
                x, self._zi_eq = sosfilt(snap.eq_sos, x, axis=0, zi=self._zi_eq)

        # 3. Mid/Side Stereo Width (smoothed)
        if self.channels == 2 and (abs(snap.stereo_width - 1.0) > 1e-4 or abs(self._cur_width - 1.0) > 1e-4):
            w_vec, self._cur_width = _ramp_vector(self._cur_width, snap.stereo_width, n, self._ramp_step)
            mid = 0.5 * (x[:, 0] + x[:, 1])
            side = 0.5 * (x[:, 0] - x[:, 1]) * w_vec
            x[:, 0] = mid + side
            x[:, 1] = mid - side

        # Blend DSP ON/OFF smoothly
        if target_dsp_mix < 1.0 or dsp_mix_vec[0] < 1.0:
            m = dsp_mix_vec[:, None]
            x = clean_in.astype(np.float64) * (1.0 - m) + x * m

        if self._need_recovery_fade:
            self._need_recovery_fade = False
            fade_len = min(n, max(1, int(0.005 * self.sr)))
            x[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float64)[:, None]

        # Final finiteness guard
        if not bool(np.isfinite(x).all()):
            self.nonfinite_events += 1
            self._init_filter_states()
            return clean_in

        out = x.astype(np.float32)
        return soft_limit(out, threshold=0.985)
