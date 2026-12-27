"""Apollo (JusperLee/Apollo) inference runner with integrity verification & benchmarking."""

from __future__ import annotations

import gc
import hashlib
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from src.audio_io import resample_audio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APOLLO_REPO_DIR = PROJECT_ROOT / "third_party" / "Apollo"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights" / "apollo"

APOLLO_SAMPLE_RATE = 44_100
APOLLO_UPSTREAM_COMMIT = "e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6"

OFFICIAL_REPO_ID = "JusperLee/Apollo"
OFFICIAL_FILENAME = "pytorch_model.bin"
OFFICIAL_REVISION = "c68bd80fdd9c0d93d2f4a833cb154624f660a561"
OFFICIAL_SHA256 = "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76"

UNIVERSAL_REPO_ID = "Sucial/MSST-WebUI"
UNIVERSAL_REPO_FILENAME = "All_Models/single_stem_models/apollo_model_uni.ckpt"
UNIVERSAL_LOCAL_FILENAME = "apollo_model_uni.ckpt"
UNIVERSAL_REVISION = "90b617b15bd0dc0b784f3d361faca1b51173fe44"
UNIVERSAL_SHA256 = "11433256eca90143d32f1108d156ac756fd0201fbc69e5f736def4062fb52186"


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


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(file_path: Path, expected_sha256: str, label: str) -> None:
    actual = compute_sha256(file_path)
    expected = expected_sha256.lower()
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 verification failed for {label} ({file_path}).\n"
            f"  Expected: {expected}\n"
            f"  Actual  : {actual}\n"
            "Refusing to load an unverified or corrupted checkpoint."
        )


def verify_upstream_apollo_repo(repo_dir: Path = APOLLO_REPO_DIR) -> None:
    """Verify third_party/Apollo matches the pinned upstream commit with no untrusted edits."""
    if not (repo_dir / "look2hear" / "models" / "apollo.py").is_file():
        raise FileNotFoundError(
            f"Upstream Apollo repository not found at {repo_dir}. Please run setup.bat first."
        )
    if not (repo_dir / ".git").exists():
        raise RuntimeError(
            f"Upstream Apollo directory ({repo_dir}) has no .git metadata to verify commit integrity."
        )

    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip().lower()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to verify upstream Apollo git commit: {exc}") from exc

    if head != APOLLO_UPSTREAM_COMMIT:
        raise RuntimeError(
            f"Upstream Apollo commit mismatch in {repo_dir}.\n"
            f"  Expected: {APOLLO_UPSTREAM_COMMIT}\n"
            f"  Actual  : {head}\n"
            "Run setup.bat or reset third_party/Apollo to the pinned commit."
        )

    try:
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=all"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to verify upstream Apollo working tree: {exc}") from exc

    if status:
        raise RuntimeError(
            f"Upstream Apollo directory ({repo_dir}) contains modified or untracked files:\n"
            f"{status}\n"
            "Refusing to import unverified third-party code."
        )


def _ensure_apollo_on_path() -> None:
    verify_upstream_apollo_repo(APOLLO_REPO_DIR)
    repo_str = str(APOLLO_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _minimal_apollo_safe_globals() -> list:
    """Return the minimal allowlist required to load Apollo checkpoints with weights_only=True."""
    from omegaconf import DictConfig, ListConfig  # noqa: PLC0415
    from omegaconf.base import ContainerMetadata, Metadata  # noqa: PLC0415
    from omegaconf.nodes import AnyNode, ValueNode  # noqa: PLC0415
    from torch.torch_version import TorchVersion  # noqa: PLC0415

    return [
        TorchVersion,
        DictConfig,
        ListConfig,
        ContainerMetadata,
        Metadata,
        AnyNode,
        ValueNode,
        Any,
        defaultdict,
        dict,
        list,
        int,
        float,
        str,
        bool,
        tuple,
    ]


class ApolloFP16Adapter:
    """Instance-scoped FP16 runner for Apollo without mutating global torch.complex / torch.istft.

    Keeps STFT, band-split, complex assembly, and iSTFT (win=882, non-power-of-2) in FP32
    while accelerating the heavy BN + 6-layer RoFormer/TCN backbone in CUDA FP16 autocast.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._hann_cache: dict[tuple[str, Optional[int]], torch.Tensor] = {}

    def _get_hann(self, device: torch.device, win_len: int) -> torch.Tensor:
        key = (device.type, device.index)
        w = self._hann_cache.get(key)
        if w is None or w.shape[0] != win_len:
            w = torch.hann_window(win_len, device=device, dtype=torch.float32)
            self._hann_cache[key] = w
        return w

    def __call__(self, x: torch.Tensor, use_fp16: bool = False) -> torch.Tensor:
        if not (use_fp16 and x.device.type == "cuda"):
            return self.model(x)

        m = self.model
        b_size, nch, nsample = x.shape

        # 1. STFT + band split in FP32 (cuFFT requires FP32 for non-power-of-2 win=882)
        subband_spec_norm, subband_power = m.spec_band_split(x.float())

        # 2. Heavy neural backbone (BN + RoFormer/TCN + output heads) in CUDA FP16 autocast
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            subband_feature = []
            for i in range(m.nband):
                concat_spec = torch.cat(
                    [
                        subband_spec_norm[i].real,
                        subband_spec_norm[i].imag,
                        torch.log(subband_power[:, i].unsqueeze(1)),
                    ],
                    dim=1,
                )
                subband_feature.append(m.BN[i](concat_spec))
            subband_feature = torch.stack(subband_feature, dim=1)
            feature = m.net(subband_feature)
            est_ri = [
                m.output[i](feature[:, i]).view(b_size * nch, 2, m.band_width[i], -1).float()
                for i in range(m.nband)
            ]

        # 3. Complex assembly + iSTFT cleanly in FP32
        est_spec = torch.cat([torch.complex(ri[:, 0], ri[:, 1]) for ri in est_ri], dim=1)
        win = self._get_hann(x.device, m.win)
        output = torch.istft(
            est_spec,
            n_fft=m.win,
            hop_length=m.stride,
            window=win,
            length=nsample,
        ).view(b_size, nch, -1)
        return output


@contextmanager
def _safe_fp16_istft():
    """No-op compatibility context manager (global torch.* monkey-patching has been removed)."""
    yield


MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024  # 512 MiB sanity cap against resource exhaustion


def download_apollo_weights(
    checkpoint: str = "official",
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    expected_sha256: Optional[str] = None,
    allow_unverified_local: bool = False,
) -> Path:
    """Resolve and SHA-256 verify official/universal Apollo weights (or local checkpoint)."""
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)

    ref = str(checkpoint).strip()
    if ref.lower() in ("official", OFFICIAL_REPO_ID.lower()):
        cached_file = weights_dir / OFFICIAL_FILENAME
        if cached_file.is_file():
            verify_file_sha256(cached_file, OFFICIAL_SHA256, "Apollo official")
            return cached_file
        local_path = Path(
            hf_hub_download(
                repo_id=OFFICIAL_REPO_ID,
                filename=OFFICIAL_FILENAME,
                revision=OFFICIAL_REVISION,
                local_dir=str(weights_dir),
            )
        )
        verify_file_sha256(local_path, OFFICIAL_SHA256, "Apollo official")
        return local_path

    if ref.lower() in ("universal", "uni", "apollo_model_uni", "apollo_model_uni.ckpt"):
        cached_file = weights_dir / UNIVERSAL_LOCAL_FILENAME
        if cached_file.is_file():
            verify_file_sha256(cached_file, UNIVERSAL_SHA256, "Apollo universal")
            return cached_file
        downloaded = Path(
            hf_hub_download(
                repo_id=UNIVERSAL_REPO_ID,
                filename=UNIVERSAL_REPO_FILENAME,
                revision=UNIVERSAL_REVISION,
                local_dir=str(weights_dir),
            )
        )
        verify_file_sha256(downloaded, UNIVERSAL_SHA256, "Apollo universal")
        if downloaded != cached_file and downloaded.is_file():
            downloaded.replace(cached_file)
        return cached_file

    candidate = Path(ref)
    if candidate.is_file():
        size = candidate.stat().st_size
        if size <= 0 or size > MAX_CHECKPOINT_BYTES:
            raise RuntimeError(
                f"Local checkpoint '{candidate}' size ({size} bytes) is outside allowed limit (<= 512 MiB)."
            )
        if expected_sha256:
            verify_file_sha256(candidate, expected_sha256, f"local checkpoint {candidate.name}")
        elif not allow_unverified_local:
            raise RuntimeError(
                f"Refusing to load unverified local checkpoint '{candidate}' without expected_sha256. "
                "Pass --expected-sha256 <hex> (or use 'official' / 'universal')."
            )
        return candidate

    raise FileNotFoundError(
        f"Apollo checkpoint not found: {checkpoint}. "
        "Use 'official', 'universal', or an existing local .bin/.ckpt path."
    )


def load_apollo_model(
    checkpoint: str,
    device: torch.device,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    expected_sha256: Optional[str] = None,
    allow_unverified_local: bool = False,
) -> tuple[torch.nn.Module, dict]:
    """Load verified official (256-dim) or universal (384-dim) Apollo checkpoint with weights_only=True."""
    _ensure_apollo_on_path()
    import look2hear.models  # noqa: PLC0415

    ckpt_path = download_apollo_weights(
        checkpoint,
        weights_dir,
        expected_sha256=expected_sha256,
        allow_unverified_local=allow_unverified_local,
    )

    safe_globals = _minimal_apollo_safe_globals()
    with torch.serialization.safe_globals(safe_globals):
        conf = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    if isinstance(conf, dict) and "state_dict" in conf:
        state_dict = conf["state_dict"]
        model_name = conf.get("model_name", "Apollo")
    elif isinstance(conf, dict):
        state_dict = conf
        model_name = "Apollo"
    else:
        raise ValueError(f"Unsupported checkpoint container type: {type(conf).__name__}")

    if model_name != "Apollo":
        raise ValueError(f"Unexpected model_name '{model_name}' in checkpoint (expected 'Apollo').")

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint state_dict is empty or invalid.")

    allowed_dtypes = (torch.float32, torch.float16, torch.bfloat16, torch.int64)
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"Checkpoint parameter '{k}' is not a Tensor ({type(v).__name__}).")
        if v.dtype not in allowed_dtypes:
            raise ValueError(f"Unsupported dtype {v.dtype} for parameter '{k}'.")
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise ValueError(f"Checkpoint parameter '{k}' contains NaN or Inf values.")

    if "BN.0.1.weight" not in state_dict or state_dict["BN.0.1.weight"].ndim != 3:
        raise ValueError("Checkpoint is missing expected Apollo 'BN.0.1.weight' tensor.")

    feature_dim = int(state_dict["BN.0.1.weight"].shape[0])
    if feature_dim not in (256, 384):
        raise ValueError(f"Unexpected Apollo feature_dim={feature_dim} (expected 256 or 384).")

    layer_indices = set()
    for key in state_dict.keys():
        if key.startswith("net."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
    layer = max(layer_indices) + 1 if layer_indices else 6
    if not (1 <= layer <= 24):
        raise ValueError(f"Unexpected Apollo layer count: {layer}")

    model_class = look2hear.models.get(model_name)
    model = model_class(
        sr=APOLLO_SAMPLE_RATE,
        win=20,
        feature_dim=feature_dim,
        layer=layer,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    meta = {
        "checkpoint_path": str(ckpt_path),
        "model_name": model_name,
        "feature_dim": feature_dim,
        "layer": layer,
        "upstream_commit": APOLLO_UPSTREAM_COMMIT,
    }
    return model, meta


class ApolloRunner:
    """Wrapper around JusperLee/Apollo for offline benchmarking."""

    def __init__(
        self,
        checkpoint: str = "official",
        device: str = "auto",
        weights_dir: Path = DEFAULT_WEIGHTS_DIR,
        *,
        expected_sha256: Optional[str] = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.weights_dir = Path(weights_dir)
        self.expected_sha256 = expected_sha256
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = None
        self.adapter: Optional[ApolloFP16Adapter] = None
        self.model_meta: dict = {}
        self.load_time_sec: float = 0.0

    def load(self, expected_sha256: Optional[str] = None) -> float:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        self.model, self.model_meta = load_apollo_model(
            self.checkpoint,
            self.device,
            self.weights_dir,
            expected_sha256=expected_sha256 if expected_sha256 is not None else self.expected_sha256,
        )
        self.adapter = ApolloFP16Adapter(self.model)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.load_time_sec = time.perf_counter() - t0
        return self.load_time_sec

    def unload(self) -> None:
        self.adapter = None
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

        tensor_in = torch.from_numpy(np.ascontiguousarray(audio_44k)).unsqueeze(0)

        chunk_samples, overlap_samples, chunk_pad_samples = resolve_chunking(
            chunk_seconds if chunk_seconds > 0 else None,
            overlap_seconds,
            chunk_pad_seconds,
        )

        call_fn = (
            (lambda inp: self.adapter(inp, use_fp16=True))
            if (use_fp16 and self.device.type == "cuda" and self.adapter is not None)
            else self.model
        )

        if warmup and self.device.type == "cuda":
            warm_len = min(tensor_in.shape[-1], int(round(max(chunk_seconds, 0.5) * APOLLO_SAMPLE_RATE)))
            warm_in = tensor_in[..., :warm_len].to(self.device)
            with torch.inference_mode():
                _ = call_fn(warm_in)
            del warm_in
            torch.cuda.synchronize(self.device)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_tensor = run_model(
                call_fn,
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
