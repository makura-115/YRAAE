"""Audio I/O, FFmpeg decoding/simulation, resampling, and crossover blending."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import istft, resample_poly, stft


def load_audio(
    path: Path,
    target_sr: int | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> Tuple[np.ndarray, int]:
    """Load audio as float32 array with shape [channels, samples].

    Uses soundfile when supported and falls back to FFmpeg for AAC/M4A/OPUS/MP4/MP3.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        info = sf.info(str(path))
        sr = info.samplerate
        start_frame = max(0, int(round(start_sec * sr)))
        frames = int(round(duration_sec * sr)) if duration_sec is not None else -1
        data, sr = sf.read(
            str(path),
            start=start_frame,
            frames=frames,
            dtype="float32",
            always_2d=True,
        )
        audio = np.ascontiguousarray(data.T, dtype=np.float32)  # [C, T]
    except Exception:
        audio, sr = _load_via_ffmpeg(
            path,
            target_sr=target_sr,
            start_sec=start_sec,
            duration_sec=duration_sec,
        )

    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr

    if audio.shape[1] == 0:
        raise ValueError(f"Loaded audio is empty: {path}")

    return audio, sr


def _load_via_ffmpeg(
    path: Path,
    target_sr: int | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> Tuple[np.ndarray, int]:
    """Decode any FFmpeg-supported media container into a temporary WAV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded.wav"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if start_sec > 0:
            cmd += ["-ss", f"{start_sec:.6f}"]
        cmd += ["-i", str(path)]
        if duration_sec is not None:
            cmd += ["-t", f"{duration_sec:.6f}"]
        if target_sr is not None:
            cmd += ["-ar", str(target_sr)]
        cmd += ["-c:a", "pcm_f32le", str(tmp_wav)]
        subprocess.run(cmd, check=True)
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.T, dtype=np.float32), sr


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling for [channels, samples] float32 arrays."""
    if orig_sr == target_sr:
        return audio
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(audio, up, down, axis=-1)
    return np.ascontiguousarray(resampled.astype(np.float32))


def save_wav(path: Path, audio: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    """Save [channels, samples] audio to WAV with peak guard (no harsh clipping)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.999:
        arr = arr * (0.999 / peak)
    sf.write(str(path), arr.T, sr, subtype=subtype)


def simulate_youtube_compression(
    audio: np.ndarray,
    sr: int,
    codec: str = "opus",
    bitrate: str = "128k",
) -> Tuple[np.ndarray, int]:
    """Encode and decode audio through FFmpeg Opus or AAC to mimic YouTube streaming."""
    codec = codec.lower()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_wav = Path(tmpdir) / "out.wav"
        sf.write(str(in_wav), audio.T, sr, subtype="FLOAT")

        if codec == "opus":
            encoded = Path(tmpdir) / "yt.opus"
            encode_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav),
                "-c:a", "libopus", "-b:a", bitrate, "-ar", "48000",
                str(encoded),
            ]
        elif codec == "aac":
            encoded = Path(tmpdir) / "yt.m4a"
            encode_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav),
                "-c:a", "aac", "-b:a", bitrate, "-ar", "44100",
                str(encoded),
            ]
        elif codec == "mp3":
            encoded = Path(tmpdir) / "yt.mp3"
            encode_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav),
                "-c:a", "libmp3lame", "-b:a", bitrate,
                str(encoded),
            ]
        else:
            raise ValueError(f"Unsupported codec: {codec} (choose opus, aac, or mp3)")

        subprocess.run(encode_cmd, check=True)

        decode_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(encoded),
            "-ar", str(sr),
            "-c:a", "pcm_f32le",
            str(out_wav),
        ]
        subprocess.run(decode_cmd, check=True)
        degraded, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        degraded = np.ascontiguousarray(degraded.T, dtype=np.float32)

    # Match exact length to original for fair A/B comparison
    target_len = audio.shape[-1]
    if degraded.shape[-1] > target_len:
        degraded = degraded[..., :target_len]
    elif degraded.shape[-1] < target_len:
        pad = target_len - degraded.shape[-1]
        degraded = np.pad(degraded, ((0, 0), (0, pad)))
    return degraded, out_sr


def blend_with_low_crossover(
    dry: np.ndarray,
    wet: np.ndarray,
    sr: int,
    crossover_hz: float | None = None,
    wet_mix: float = 1.0,
) -> np.ndarray:
    """Optionally preserve original frequencies below crossover_hz and mix dry/wet.

    Uses a smooth linear-phase frequency-domain cosine transition (+/- 1000 Hz)
    so bass/mids remain transparent while AI-reconstructed highs are grafted cleanly.
    """
    min_len = min(dry.shape[-1], wet.shape[-1])
    dry = dry[..., :min_len]
    wet = wet[..., :min_len]

    if crossover_hz is not None and crossover_hz > 0:
        n_fft = 1 << (min_len - 1).bit_length()
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        bw = min(1000.0, crossover_hz * 0.25)
        f_low = max(0.0, crossover_hz - bw)
        f_high = crossover_hz + bw

        # 0 below f_low (pure dry), 1 above f_high (pure wet)
        hi_mask = np.zeros_like(freqs, dtype=np.float32)
        hi_mask[freqs >= f_high] = 1.0
        trans = (freqs > f_low) & (freqs < f_high)
        if np.any(trans):
            t = (freqs[trans] - f_low) / (f_high - f_low)
            hi_mask[trans] = (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)

        dry_spec = np.fft.rfft(dry, n=n_fft, axis=-1)
        wet_spec = np.fft.rfft(wet, n=n_fft, axis=-1)
        mixed_spec = dry_spec * (1.0 - hi_mask[None, :]) + wet_spec * hi_mask[None, :]
        wet = np.fft.irfft(mixed_spec, n=n_fft, axis=-1)[..., :min_len].astype(np.float32)

    wet_mix = float(np.clip(wet_mix, 0.0, 1.0))
    if wet_mix < 1.0:
        return (dry * (1.0 - wet_mix) + wet * wet_mix).astype(np.float32)
    return wet.astype(np.float32)


def additive_high_band(
    dry: np.ndarray,
    wet: np.ndarray,
    sr: int,
    crossover_hz: float = 12000.0,
    wet_mix: float = 1.0,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Phase-safe DSEE-style Additive High-Band restoration.

    - Below crossover_hz - bw: keeps original dry audio untouched.
    - Above crossover_hz - bw: target magnitude is |D| + mask * max(|W| - |D|, 0),
      so existing dry energy is NEVER attenuated even if Wet is anti-phase to Dry.
    - Uses Dry phase where Dry has meaningful energy, smoothly rotating on the unit
      circle to Wet phase only in brick-wall cutoff bins where Dry is near zero.
    """
    min_len = min(dry.shape[-1], wet.shape[-1])
    dry = np.nan_to_num(np.asarray(dry[..., :min_len], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    wet = np.nan_to_num(np.asarray(wet[..., :min_len], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    freqs, _, d_spec = stft(
        dry,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        axis=-1,
    )
    _, _, w_spec = stft(
        wet,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        axis=-1,
    )

    bw = min(1500.0, max(500.0, crossover_hz * 0.18))
    f_low = max(0.0, crossover_hz - bw)
    f_high = crossover_hz + bw

    hi_mask = np.zeros_like(freqs, dtype=np.float32)
    hi_mask[freqs >= f_high] = 1.0
    trans = (freqs > f_low) & (freqs < f_high)
    if np.any(trans):
        t = (freqs[trans] - f_low) / (f_high - f_low)
        hi_mask[trans] = (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)

    eps = np.float32(1e-8)
    y_spec = d_spec.copy()
    hi_rows = np.flatnonzero(hi_mask > 0.0)
    if hi_rows.size > 0:
        d_hi = d_spec[:, hi_rows, :]
        w_hi = w_spec[:, hi_rows, :]
        m_hi = hi_mask[None, hi_rows, None]

        d_mag = np.abs(d_hi).astype(np.float32)
        w_mag = np.abs(w_hi).astype(np.float32)

        # Strictly non-decreasing magnitude target: |Y| >= |D| regardless of Dry/Wet phase difference
        excess_mag = np.maximum(w_mag - d_mag, 0.0)
        active = excess_mag > 0.0
        if np.any(active):
            target_mag = d_mag + m_hi * excess_mag
            # Fast path (95%+ of bins): keep exact Dry phase via real scalar scaling
            scale = np.where(active, target_mag / np.maximum(d_mag, eps), np.float32(1.0))
            out_hi = d_hi * scale

            # Cutoff / very-low-Dry bins (r < 0.08): smooth unit-circle rotation to Wet phase
            ratio = d_mag / (w_mag + eps)
            rot_mask = active & (ratio < 0.08)
            if np.any(rot_mask):
                t_dry = np.clip((ratio[rot_mask] - 0.02) / 0.06, 0.0, 1.0).astype(np.float32)
                w_dry_phase = t_dry * t_dry * (3.0 - 2.0 * t_dry)
                d_sub = d_hi[rot_mask]
                w_sub = w_hi[rot_mask]
                d_mag_sub = d_mag[rot_mask]
                d_ang = np.angle(d_sub).astype(np.float32)
                w_ang = np.angle(w_sub).astype(np.float32)
                # When Dry is effectively zero (codec cutoff / silence), angle(0)=0 is arbitrary;
                # use Wet phase directly and scale only the magnitude by target_mag (= m_hi * |W|).
                zero_dry = d_mag_sub <= (eps * np.float32(10.0))
                m_rot = np.broadcast_to(m_hi, d_hi.shape)[rot_mask]
                delta = np.arctan2(np.sin(w_ang - d_ang), np.cos(w_ang - d_ang)).astype(np.float32)
                blend_ang = d_ang + (1.0 - w_dry_phase) * m_rot * delta
                out_ang = np.where(zero_dry, w_ang, blend_ang)
                out_hi[rot_mask] = target_mag[rot_mask] * (np.cos(out_ang) + 1j * np.sin(out_ang))

            y_spec[:, hi_rows, :] = out_hi

    _, out = istft(
        y_spec,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        input_onesided=True,
        freq_axis=-2,
        time_axis=-1,
    )
    out = np.nan_to_num(np.ascontiguousarray(out[..., :min_len], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    wet_mix = float(np.clip(wet_mix, 0.0, 1.0))
    if wet_mix < 1.0:
        return (dry * (1.0 - wet_mix) + out * wet_mix).astype(np.float32)
    return out
