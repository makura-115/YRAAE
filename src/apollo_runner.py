"""Apollo (JusperLee/Apollo) inference runner with chunked overlap-add & benchmarking."""

from __future__ import annotations

import gc
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from src.audio_io import resample_audio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APOLLO_REPO_DIR = PROJECT_ROOT / "third_party" / "Apollo"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights" / "apollo"

APOLLO_SAMPLE_RATE = 44_100
OFFICIAL_REPO_ID = "JusperLee/Apollo"
OFFICIAL_FILENAME = "pytorch_model.bin"
UNIVERSAL_REPO_ID = "Sucial/MSST-WebUI"
UNIVERSAL_REPO_FILENAME = "All_Models/single_stem_models/apollo_model_uni.ckpt"
UNIVERSAL_LOCAL_FILENAME = "apollo_model_uni.ckpt"


@dataclass
class RunMetrics:
    model_name: str
    device: str
    native_sr: int
    audio_duration_sec: float
    chunk_seconds: float
    overlap_seconds: float
    pad_seconds: float
    load_time_sec: float
    infer_time_sec: float
    rtf: float
    speed_x: float
    peak_vram_mb: float
    extra: dict


def _ensure_apollo_on_path() -> None:
    repo_str = str(APOLLO_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


@contextmanager
def _safe_fp16_istft():
    """Keep cuFFT happy when Apollo runs under FP16 autocast (win=882 is not a power of 2)."""
    orig_complex = torch.complex
    orig_istft = torch.istft

    def _complex_fp32(real, imag, *args, **kwargs):
        if real.dtype in (torch.float16, torch.bfloat16):
            real = real.float()
            imag = imag.float()
        return orig_complex(real, imag, *args, **kwargs)

    def _istft_fp32(spec, *args, **kwargs):
        if spec.is_complex() and spec.dtype != torch.complex64:
            spec = spec.to(torch.complex64)
        return orig_istft(spec, *args, **kwargs)

    torch.complex = _complex_fp32
    torch.istft = _istft_fp32
    try:
        yield
    finally:
        torch.complex = orig_complex
        torch.istft = orig_istft


def download_apollo_weights(
    checkpoint: str = OFFICIAL_REPO_ID,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Path:
    """Resolve local checkpoint or download official/universal Apollo weights."""
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)

    ref = str(checkpoint).strip()
    if ref.lower() in ("official", OFFICIAL_REPO_ID.lower()):
        cached_file = weights_dir / OFFICIAL_FILENAME
        if cached_file.is_file():
            return cached_file
        local_path = hf_hub_download(
            repo_id=OFFICIAL_REPO_ID,
            filename=OFFICIAL_FILENAME,
            local_dir=str(weights_dir),
        )
        return Path(local_path)

    if ref.lower() in ("universal", "uni", "apollo_model_uni", "apollo_model_uni.ckpt"):
        cached_file = weights_dir / UNIVERSAL_LOCAL_FILENAME
        if cached_file.is_file():
            return cached_file
        downloaded = Path(
            hf_hub_download(
                repo_id=UNIVERSAL_REPO_ID,
                filename=UNIVERSAL_REPO_FILENAME,
                local_dir=str(weights_dir),
            )
        )
        if downloaded != cached_file and downloaded.is_file():
            downloaded.replace(cached_file)
        return cached_file

    candidate = Path(ref)
    if candidate.is_file():
        return candidate

    raise FileNotFoundError(
        f"Apollo checkpoint not found: {checkpoint}. "
        "Use 'official', 'universal', or a local .bin/.ckpt path."
    )


def load_apollo_model(
    checkpoint: str,
    device: torch.device,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> tuple[torch.nn.Module, dict]:
    """Load official (256-dim) or community/universal (384-dim) Apollo checkpoint."""
    _ensure_apollo_on_path()
    import look2hear.models  # noqa: PLC0415

    ckpt_path = download_apollo_weights(checkpoint, weights_dir)
    conf = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    if isinstance(conf, dict) and "state_dict" in conf:
        state_dict = conf["state_dict"]
        model_name = conf.get("model_name", "Apollo")
    else:
        state_dict = conf
        model_name = "Apollo"

    # Auto-detect feature_dim (256 for official, 384 for apollo_model_uni.ckpt) and layer count
    feature_dim = 256
    if "BN.0.1.weight" in state_dict:
        feature_dim = int(state_dict["BN.0.1.weight"].shape[0])

    layer_indices = set()
    for key in state_dict.keys():
        if key.startswith("net."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
    layer = max(layer_indices) + 1 if layer_indices else 6

    model_class = look2hear.models.get(model_name)
    model = model_class(
        sr=APOLLO_SAMPLE_RATE,
        win=20,
        feature_dim=feature_dim,
        layer=layer,
    )
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    meta = {
        "checkpoint_path": str(ckpt_path),
        "model_name": model_name,
        "feature_dim": feature_dim,
        "layer": layer,
    }
    return model, meta


class ApolloRunner:
    """Wrapper around JusperLee/Apollo for Step 1 offline benchmarking."""

    def __init__(
        self,
        checkpoint: str = OFFICIAL_REPO_ID,
        device: str = "auto",
        weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    ) -> None:
        self.checkpoint = checkpoint
        self.weights_dir = Path(weights_dir)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = None
        self.load_time_sec: float = 0.0

    def load(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        self.model, self.model_meta = load_apollo_model(
            self.checkpoint, self.device, self.weights_dir
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.load_time_sec = time.perf_counter() - t0
        return self.load_time_sec

    def unload(self) -> None:
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def process(
        self,
        audio: np.ndarray,
        sr: int,
        chunk_seconds: float = 2.0,
        overlap_seconds: float = 0.5,
        chunk_pad_seconds: float = 0.5,
        chunk_batch_size: int = 1,
        use_fp16: bool = False,
        warmup: bool = True,
    ) -> tuple[np.ndarray, int, RunMetrics]:
        """Enhance [channels, samples] audio and return (enhanced_44k, 44100, metrics)."""
        if self.model is None:
            self.load()

        _ensure_apollo_on_path()
        from inference import resolve_chunking, run_model  # noqa: PLC0415

        audio_44k = resample_audio(audio, sr, APOLLO_SAMPLE_RATE)
        duration_sec = audio_44k.shape[-1] / APOLLO_SAMPLE_RATE

        # Apollo expects [batch=1, channels, samples]
        tensor_in = torch.from_numpy(np.ascontiguousarray(audio_44k)).unsqueeze(0)

        chunk_samples, overlap_samples, chunk_pad_samples = resolve_chunking(
            chunk_seconds if chunk_seconds > 0 else None,
            overlap_seconds,
            chunk_pad_seconds,
        )

        # Warmup pass so CUDA kernel compilation does not skew measured RTF
        if warmup and self.device.type == "cuda":
            warm_len = min(tensor_in.shape[-1], int(round(max(chunk_seconds, 0.5) * APOLLO_SAMPLE_RATE)))
            warm_in = tensor_in[..., :warm_len].to(self.device)
            with torch.inference_mode():
                if use_fp16:
                    with _safe_fp16_istft(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        _ = self.model(warm_in)
                else:
                    _ = self.model(warm_in)
            del warm_in
            torch.cuda.synchronize(self.device)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            if use_fp16 and self.device.type == "cuda":
                with _safe_fp16_istft(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out_tensor = run_model(
                        self.model,
                        tensor_in,
                        self.device,
                        chunk_samples=chunk_samples,
                        overlap_samples=overlap_samples,
                        chunk_batch_size=chunk_batch_size,
                        chunk_pad_samples=chunk_pad_samples,
                    )
            else:
                out_tensor = run_model(
                    self.model,
                    tensor_in,
                    self.device,
                    chunk_samples=chunk_samples,
                    overlap_samples=overlap_samples,
                    chunk_batch_size=chunk_batch_size,
                    chunk_pad_samples=chunk_pad_samples,
                )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        infer_time = time.perf_counter() - t0

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )

        out_np = out_tensor.squeeze(0).float().cpu().numpy()
        out_np = np.ascontiguousarray(out_np, dtype=np.float32)

        rtf = infer_time / max(duration_sec, 1e-6)
        metrics = RunMetrics(
            model_name="apollo",
            device=str(self.device),
            native_sr=APOLLO_SAMPLE_RATE,
            audio_duration_sec=round(duration_sec, 3),
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            pad_seconds=chunk_pad_seconds,
            load_time_sec=round(self.load_time_sec, 3),
            infer_time_sec=round(infer_time, 3),
            rtf=round(rtf, 4),
            speed_x=round(1.0 / max(rtf, 1e-9), 2),
            peak_vram_mb=round(peak_vram_mb, 1),
            extra={
                "checkpoint": str(self.checkpoint),
                "fp16": use_fp16,
                "chunk_batch_size": chunk_batch_size,
            },
        )
        return out_np, APOLLO_SAMPLE_RATE, metrics
