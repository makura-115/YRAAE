"""Download pretrained Apollo weights from Hugging Face (free, public)."""

from __future__ import annotations

import argparse

from src.apollo_runner import download_apollo_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Apollo pretrained weights.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("official", "universal"),
        default=["official"],
        help="Which Apollo checkpoints to download (default: official)",
    )
    args = parser.parse_args()

    for name in args.models:
        print(f"Downloading Apollo ({name}) checkpoint...")
        p = download_apollo_weights(name)
        print(f"  -> Saved: {p} ({p.stat().st_size / 1e6:.1f} MB)")

    print("All requested weights are ready.")


if __name__ == "__main__":
    main()
