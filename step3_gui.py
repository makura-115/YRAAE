"""Step 3 entry point: YRAAE (YouTube Real-Time AI Audio Enhancer) PySide6 GUI."""

from __future__ import annotations

import argparse

from src.gui_app import run_gui_app


def main() -> None:
    parser = argparse.ArgumentParser(description="YRAAE - YouTube Real-Time AI Audio Enhancer (PySide6 GUI)")
    parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Open the GUI window without immediately loading the GPU model",
    )
    args = parser.parse_args()
    raise SystemExit(run_gui_app(auto_start=not args.no_autostart))


if __name__ == "__main__":
    main()
