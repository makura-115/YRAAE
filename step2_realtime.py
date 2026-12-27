"""Step 2: Real-time YouTube audio enhancer (VB-Cable -> Apollo FP16 -> External DAC)."""

from __future__ import annotations

import argparse
import msvcrt
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.audio_io import load_audio, save_wav, simulate_youtube_compression
from src.audio_router import (
    RealtimeAudioRouter,
    check_audio_device_format,
    get_wasapi_devices,
    resolve_device,
)
from src.realtime_engine import (
    CROSSOVER_STEPS_HZ,
    PRESETS,
    RESTORE_MODES,
    StreamingApolloProcessor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2: Real-time Apollo FP16 Audio Enhancer for Windows (WASAPI / VB-Cable)."
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List Windows WASAPI input/output audio devices and exit",
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="Input device index or name substring (default: auto-detect 'CABLE Output')",
    )
    parser.add_argument(
        "--output-device",
        default=None,
        help="Output device index or name substring (default: Windows default output / DAC)",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=48_000,
        help="Audio I/O sample rate in Hz (default: 48000; match VB-Cable & DAC)",
    )
    parser.add_argument(
        "--model",
        default="official",
        help="Apollo checkpoint: 'official' (JusperLee/Apollo, 256-dim, default), 'universal' (384-dim), or local path",
    )
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Required SHA-256 hex digest when loading a custom local --model checkpoint file",
    )
    parser.add_argument(
        "--mode",
        choices=RESTORE_MODES,
        default="additive",
        help="Restoration mode: 'additive' (DSEE-style non-destructive high-band, default), 'crossover' (high-band replace), or 'full'",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="quality",
        help="Latency/quality preset (default: quality)",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Use FP32 instead of FP16 (higher VRAM / slower, default is FP16)",
    )
    parser.add_argument(
        "--crossover-hz",
        type=float,
        default=12000.0,
        help="Crossover frequency in Hz for 'additive' / 'crossover' modes (default: 12000.0)",
    )
    parser.add_argument(
        "--wet-mix",
        type=float,
        default=1.0,
        help="Initial wet mix 0.0-1.0 (default: 1.0)",
    )
    parser.add_argument(
        "--simulate-file",
        type=Path,
        default=None,
        help="Offline verification: stream a local audio file through the exact Step 2 chunk engine",
    )
    parser.add_argument(
        "--sim-start",
        type=float,
        default=60.0,
        help="Start offset seconds for --simulate-file (default: 60.0)",
    )
    parser.add_argument(
        "--sim-duration",
        type=float,
        default=15.0,
        help="Duration seconds for --simulate-file (default: 15.0)",
    )
    parser.add_argument(
        "--sim-opus",
        action="store_true",
        help="Compress --simulate-file to Opus 128k before streaming",
    )
    parser.add_argument(
        "--sim-out-dir",
        type=Path,
        default=Path("outputs") / "step2_stream_verify",
        help="Output directory for --simulate-file WAVs",
    )
    return parser.parse_args()


def print_devices() -> None:
    inputs, outputs = get_wasapi_devices()
    print("=" * 78)
    print("Windows WASAPI Input Devices (Recording / Virtual Cable Output)")
    print("=" * 78)
    has_vbcable = False
    for d in inputs:
        tag = " [DEFAULT]" if d.is_default_input else ""
        if "CABLE" in d.name.upper() or "VB-AUDIO" in d.name.upper():
            tag += "  <-- VB-Cable detected!"
            has_vbcable = True
        print(f"  [{d.index:>2}] {d.name}  ({d.default_samplerate} Hz, {d.max_input_channels}ch){tag}")

    print("\n" + "=" * 78)
    print("Windows WASAPI Output Devices (Speakers / External DAC / Headphones)")
    print("=" * 78)
    for d in outputs:
        tag = " [DEFAULT]" if d.is_default_output else ""
        print(f"  [{d.index:>2}] {d.name}  ({d.default_samplerate} Hz, {d.max_output_channels}ch){tag}")

    if not has_vbcable:
        print("\n[Note] VB-Cable was not detected yet.")
        print("       Install VB-Cable (free) from https://vb-audio.com/Cable/ , then route your")
        print("       browser (YouTube) to 'CABLE Input' in Windows Volume Mixer.")


def run_file_simulation(args: argparse.Namespace) -> None:
    preset = PRESETS[args.preset]
    audio, sr = load_audio(
        args.simulate_file,
        target_sr=args.sr,
        start_sec=args.sim_start,
        duration_sec=args.sim_duration,
    )
    if args.sim_opus:
        audio, sr = simulate_youtube_compression(audio, sr, codec="opus", bitrate="128k")

    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    else:
        audio = audio[:2]

    orig_len = audio.shape[1]
    duration_sec = orig_len / sr

    actual_fp16 = (not args.fp32) and torch.cuda.is_available()

    print("=" * 78)
    print(f"Step 2 Streaming Verification (File Simulation)")
    print(f"  File   : {args.simulate_file} ({duration_sec:.2f} s @ {sr} Hz, 2ch)")
    print(f"  Model  : {args.model} | Mode: {args.mode} (Crossover: {int(args.crossover_hz)} Hz)")
    print(f"  Preset : {preset.name} -> hop={preset.hop_sec}s, overlap={preset.overlap_sec}s, "
          f"pad_L={preset.pad_left_sec}s, pad_R={preset.pad_right_sec}s (win={preset.total_window_sec:.2f}s)")
    print(f"  Precision: {'FP16' if actual_fp16 else 'FP32'}")
    print("=" * 78)

    processor = StreamingApolloProcessor(
        io_sr=sr,
        channels=2,
        preset=preset,
        use_fp16=actual_fp16,
        restore_mode=args.mode,
        crossover_hz=args.crossover_hz,
        checkpoint=args.model,
        expected_sha256=args.expected_sha256,
    )
    try:
        load_sec = processor.load()
        print(
            f"Model loaded ({processor.model_meta.get('feature_dim', '?')}-dim) & warmed up "
            f"in {load_sec:.2f} s (VRAM: {processor.stats.peak_vram_mb:.1f} MB)"
        )

        interleaved = np.ascontiguousarray(audio.T, dtype=np.float32)  # [T, 2]
        feed_block = 512  # simulate real 512-sample WASAPI callbacks (~10.7 ms)

        dry_chunks = []
        wet_chunks = []

        t_start = time.perf_counter()
        for pos in range(0, orig_len, feed_block):
            frame = interleaved[pos : pos + feed_block]
            for d_hop, w_hop in processor.push_and_process(frame):
                dry_chunks.append(d_hop)
                wet_chunks.append(w_hop)

        for d_hop, w_hop in processor.flush():
            dry_chunks.append(d_hop)
            wet_chunks.append(w_hop)
        total_wall = time.perf_counter() - t_start

        dry_stream = np.concatenate(dry_chunks, axis=0)[:orig_len]
        wet_stream = np.concatenate(wet_chunks, axis=0)[:orig_len]

        # Diagnostic 1: Dry stream exactness (should be bit-identical to original input!)
        dry_max_err = float(np.max(np.abs(dry_stream - interleaved)))

        # Diagnostic 2: Per-channel normalized Dry vs Wet cross-correlation lag (independent per-channel silence check!)
        seg_len = min(orig_len, sr * 5)
        max_lag = 128
        d_seg = dry_stream[:seg_len].astype(np.float64)
        w_seg = wet_stream[:seg_len].astype(np.float64)
        if seg_len <= max_lag * 2:
            lag_report = "N/A (too short)"
        else:
            ch_names = ("L", "R")
            ch_reports = []
            valid_lags = []
            for ch in range(d_seg.shape[1]):
                dc = d_seg[:, ch]
                wc = w_seg[:, ch]
                d_ch_rms = float(np.sqrt(np.mean(dc * dc)))
                w_ch_rms = float(np.sqrt(np.mean(wc * wc)))
                cname = ch_names[ch] if ch < len(ch_names) else f"ch{ch}"
                if d_ch_rms < 1e-6 or w_ch_rms < 1e-6:
                    ch_reports.append(f"{cname}=N/A(silence)")
                    continue
                corrs = []
                for lag in range(-max_lag, max_lag + 1):
                    if lag < 0:
                        a, b = dc[-lag:], wc[: seg_len + lag]
                    elif lag > 0:
                        a, b = dc[: seg_len - lag], wc[lag:]
                    else:
                        a, b = dc, wc
                    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                    c = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
                    corrs.append((lag, c))
                best_c_lag = max(corrs, key=lambda x: x[1])[0]
                valid_lags.append(best_c_lag)
                ch_reports.append(f"{cname}={best_c_lag}")
            if not valid_lags:
                lag_report = f"N/A ({', '.join(ch_reports)})"
            else:
                lag_report = f"{max(valid_lags, key=abs)} samples ({', '.join(ch_reports)})"

        # Diagnostic 3: Equal-length window seam continuity check around hop boundaries
        hop = processor.hop_samples
        diff_wet = np.abs(np.diff(wet_stream, axis=0))
        win_len = 8
        boundary_peaks = []
        interior_peaks = []
        for b in range(hop, orig_len - hop, hop):
            lo = max(0, b - win_len // 2)
            hi = min(len(diff_wet), lo + win_len)
            if hi > lo:
                boundary_peaks.append(float(np.max(diff_wet[lo:hi])))
            int_lo = b + 200
            int_hi = min(len(diff_wet), b + hop - 200)
            if int_hi - int_lo >= win_len:
                n_w = (int_hi - int_lo) // win_len
                reshaped = diff_wet[int_lo : int_lo + n_w * win_len].reshape(n_w, win_len, -1)
                win_maxes = np.max(reshaped, axis=(1, 2))
                interior_peaks.append(float(np.percentile(win_maxes, 95)))
        if boundary_peaks and interior_peaks:
            seam_ratio = max(boundary_peaks) / max(float(np.median(interior_peaks)), 1e-6)
            seam_report = f"{seam_ratio:.2f}x interior 8-sample p95 ({len(boundary_peaks)} boundaries, expected <= 1.2x)"
        else:
            seam_report = f"N/A ({len(boundary_peaks)} boundaries inspected)"

        out_dir = args.sim_out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        save_wav(out_dir / "01_stream_dry.wav", dry_stream.T, sr)
        save_wav(out_dir / "02_stream_wet_apollo.wav", wet_stream.T, sr)

        print("\n--- Streaming Diagnostics ---")
        print(f"  Chunks processed   : {processor.stats.chunks_processed}")
        print(f"  Avg chunk infer    : {processor.stats.avg_infer_ms:.1f} ms / {preset.hop_sec * 1000:.0f} ms hop")
        print(f"  Steady-state RTF   : {(processor.stats.avg_infer_ms / 1000.0) / preset.hop_sec:.4f} "
              f"({preset.hop_sec / max(processor.stats.avg_infer_ms / 1000.0, 1e-6):.2f}x real-time)")
        print(f"  Total wall time    : {total_wall:.2f} s for {duration_sec:.2f} s audio")
        print(f"  Peak VRAM          : {processor.stats.peak_vram_mb:.1f} MB")
        print(f"  Dry bit-exact err  : {dry_max_err:.2e}  (expected ~0.0)")
        print(f"  Dry<->Wet sync lag : {lag_report}  (expected 0)")
        print(f"  Seam click ratio   : {seam_report}")
        print(f"  Saved WAVs         : {out_dir.resolve()}")
    finally:
        processor.unload()


def run_live(args: argparse.Namespace) -> None:
    preset = PRESETS[args.preset]
    in_dev = resolve_device(args.input_device, is_input=True, allow_fallback_input=False)
    out_dev = resolve_device(args.output_device, is_input=False)
    check_audio_device_format(in_dev, out_dev, args.sr, channels=2)

    actual_cuda = torch.cuda.is_available()
    actual_fp16 = (not args.fp32) and actual_cuda
    device_label = torch.cuda.get_device_name(0) if actual_cuda else "CPU (CUDA unavailable)"

    print("=" * 78)
    print("YRAAE - YouTube Real-Time AI Audio Enhancer (CLI Mode)")
    print("=" * 78)
    print(f"  Input  (Capture) : [{in_dev.index}] {in_dev.name} ({in_dev.default_samplerate} Hz)")
    print(f"  Output (DAC)     : [{out_dev.index}] {out_dev.name} ({out_dev.default_samplerate} Hz)")
    print(f"  Model            : {args.model} | Mode: {args.mode} ({int(args.crossover_hz)} Hz)")
    print(f"  Stream SR        : {args.sr} Hz (Stereo)")
    print(f"  Preset           : {preset.name} ({preset.description})")
    print(f"  Precision        : {'FP16' if actual_fp16 else 'FP32'} | Device: {device_label}")
    print("=" * 78)

    print("Loading Apollo model & warming up kernels...")
    processor = StreamingApolloProcessor(
        io_sr=args.sr,
        channels=2,
        preset=preset,
        use_fp16=actual_fp16,
        restore_mode=args.mode,
        crossover_hz=args.crossover_hz,
        checkpoint=args.model,
        expected_sha256=args.expected_sha256,
    )
    router = None
    try:
        load_sec = processor.load()
        fdim = processor.model_meta.get("feature_dim", "?")
        print(f"Ready in {load_sec:.2f} s! (Apollo {fdim}-dim, VRAM: {processor.stats.peak_vram_mb:.1f} MB)\n")

        print("Controls:")
        print("  [Space] or [B] : Instant ON / OFF (Time-aligned Bypass A/B Compare)")
        print("  [+] / [-]      : Wet Mix +10% / -10%")
        print("  [M]            : Cycle Mode: Additive (DSEE非破壊) -> Crossover (高域置換) -> Full (全帯域)")
        print("  [[] / []]      : Shift Crossover Freq (6k / 8k / 10k / 12k / 14k / 16k / 18k Hz)")
        print("  [Q]            : Quit\n")

        router = RealtimeAudioRouter(
            processor=processor,
            input_device=in_dev,
            output_device=out_dev,
            wet_mix=args.wet_mix,
            bypass=False,
        )
        router.start()

        while True:
            if router.worker_error is not None:
                raise router.worker_error
            if router.callback_error is not None:
                raise router.callback_error
            if router.stream_unexpected_stop:
                raise RuntimeError("Audio stream stopped unexpectedly (e.g., audio device disconnected).")

            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in (" ", "b", "B"):
                    router.bypass = not router.bypass
                elif ch in ("+", "="):
                    router.wet_mix = min(1.0, round(router.wet_mix + 0.1, 2))
                elif ch in ("-", "_"):
                    router.wet_mix = max(0.0, round(router.wet_mix - 0.1, 2))
                elif ch in ("m", "M", "c", "C"):
                    cur_idx = RESTORE_MODES.index(processor.restore_mode)
                    processor.restore_mode = RESTORE_MODES[(cur_idx + 1) % len(RESTORE_MODES)]
                elif ch == "[":
                    lower = [f for f in CROSSOVER_STEPS_HZ if f < processor.crossover_hz - 1.0]
                    if lower:
                        processor.crossover_hz = lower[-1]
                elif ch == "]":
                    higher = [f for f in CROSSOVER_STEPS_HZ if f > processor.crossover_hz + 1.0]
                    if higher:
                        processor.crossover_hz = higher[0]
                elif ch in ("q", "Q"):
                    raise KeyboardInterrupt

            mode = "BYPASS (原音)" if router.bypass else f"AI ON ({int(round(router.wet_mix * 100)):3d}%)"
            if processor.restore_mode == "additive":
                rmode = f"Add {int(processor.crossover_hz/1000):2d}k"
            elif processor.restore_mode == "crossover":
                rmode = f"Xov {int(processor.crossover_hz/1000):2d}k"
            else:
                rmode = "Full   "
            st = processor.stats
            state = "IDLE(無音)" if st.is_silent else f"{st.avg_infer_ms:4.0f}ms (RTF {st.last_rtf:.2f})"
            total_xr = (
                router.out_ring.underrun_count
                + router.host_input_overflows
                + router.host_output_underflows
            )
            line = (
                f"\r[{mode:<13}] [{rmode}] "
                f"In:{router.input_peak_db:5.1f}dB Out:{router.output_peak_db:5.1f}dB | "
                f"PROC:{state:<18} | "
                f"Buf:{router.buffered_output_sec:4.2f}s | "
                f"Xr:{total_xr}"
            )
            sys.stdout.write(line + "   ")
            sys.stdout.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping real-time engine...")
    finally:
        stopped = True
        if router is not None:
            stopped = router.stop()
        if stopped:
            processor.unload()
            print("Stopped cleanly.")
        else:
            print("[WARN] Worker thread did not stop within timeout; skipped unsafe unload.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    args = parse_args()
    if args.list_devices:
        print_devices()
        return
    if args.simulate_file is not None:
        run_file_simulation(args)
        return
    run_live(args)


if __name__ == "__main__":
    main()
