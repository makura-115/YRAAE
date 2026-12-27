"""Download and verify pretrained Apollo weights from Hugging Face (free, public)."""

from __future__ import annotations

import argparse

import torch

from src.apollo_runner import (
    download_apollo_weights,
    load_apollo_model,
    verify_upstream_apollo_repo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Apollo pretrained weights.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("official", "universal"),
        default=["official"],
        help="Which Apollo checkpoints to download & SHA-256 verify (default: official)",
    )
    parser.add_argument(
        "--verify-load",
        action="store_true",
        help="Also verify upstream Apollo repo, CUDA availability, and safe weights_only=True load",
    )
    args = parser.parse_args()

    for name in args.models:
        print(f"Downloading & SHA-256 verifying Apollo ({name}) checkpoint...")
        p = download_apollo_weights(name)
        print(f"  -> Verified: {p} ({p.stat().st_size / 1e6:.1f} MB)")

    if args.verify_load:
        print("Verifying upstream Apollo repository integrity...")
        verify_upstream_apollo_repo()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Running model load smoke test on {dev}...")
        model, meta = load_apollo_model(args.models[0], dev)
        x = torch.zeros((1, 2, 44100), dtype=torch.float32, device=dev)
        with torch.inference_mode():
            y = model(x)
        if not bool(torch.isfinite(y).all()):
            raise RuntimeError("Smoke test output contained NaN or Inf.")
        print(f"  -> Load & finite output OK ({meta['feature_dim']}-dim on {dev})")

    print("All requested weights are verified and ready.")


if __name__ == "__main__":
    main()
