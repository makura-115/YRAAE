"""Step 3 entry point: YRAAE (YouTube Real-Time AI Audio Enhancer) PySide6 GUI."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

ERROR_ALREADY_EXISTS = 183
MUTEX_NAME = "Local\\YRAAE_SingleInstance_Mutex"
WINDOW_TITLE = "YRAAE // REALTIME AUDIO CONSOLE"


def get_log_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "YRAAE" / "logs" / "yraae.log"
    return Path(__file__).resolve().parent / "logs" / "yraae.log"


def setup_logging() -> Path:
    log_path = get_log_path()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            str(log_path),
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(threadName)s: %(message)s")
        handler.setFormatter(formatter)
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)
    except Exception:  # noqa: BLE001
        pass
    return log_path


def _show_message_box(title: str, text: str, flags: int = 0x10) -> None:
    """Show a native Windows MessageBox even if PySide6 failed to import."""
    try:
        ctypes.windll.user32.MessageBoxW(0, str(text), str(title), int(flags))
    except Exception:  # noqa: BLE001
        pass


def _bring_existing_window_to_front() -> None:
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, WINDOW_TITLE)
        if hwnd:
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001
        pass


def _acquire_single_instance_mutex() -> tuple[Optional[int], bool]:
    """Acquire a Windows named mutex. Returns (handle, already_running)."""
    if sys.platform != "win32":
        return None, False
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.SetLastError(0)
        handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
        last_err = kernel32.GetLastError()
        if not handle:
            return None, False
        if last_err == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return None, True
        return int(handle), False
    except Exception:  # noqa: BLE001
        return None, False


def _release_mutex(handle: Optional[int]) -> None:
    if handle and sys.platform == "win32":
        try:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:  # noqa: BLE001
            pass


def _install_crash_hooks(log_path: Path) -> None:
    def _on_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.critical("Unhandled exception:\n%s", tb_text)
        # If running headless under pythonw.exe, show a dialog instead of dying silently
        if sys.stderr is None or not hasattr(sys.stderr, "isatty") or not sys.stderr.isatty():
            _show_message_box(
                "YRAAE Startup / Runtime Error",
                f"YRAAE で予期しないエラーが発生しました:\n\n{exc_type.__name__}: {exc_value}\n\n"
                f"診断ログ:\n{log_path}",
                0x10,
            )
        else:
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _on_thread_exception(args: threading.ExceptHookArgs) -> None:
        tb_text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
        logging.error("Unhandled thread exception (%s):\n%s", getattr(args.thread, "name", "?"), tb_text)

    sys.excepthook = _on_exception
    threading.excepthook = _on_thread_exception


def main() -> None:
    log_path = setup_logging()
    _install_crash_hooks(log_path)

    parser = argparse.ArgumentParser(description="YRAAE - YouTube Real-Time AI Audio Enhancer (PySide6 GUI)")
    parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Open the GUI window without immediately loading the GPU model",
    )
    args = parser.parse_args()

    mutex_handle, already_running = _acquire_single_instance_mutex()
    if already_running:
        logging.info("Another YRAAE instance is already running; focusing existing window.")
        _bring_existing_window_to_front()
        _show_message_box(
            "YRAAE",
            "YRAAE はすでに起動しています。\n多重起動によるオーディオデバイスの競合を防ぐため終了します。",
            0x40,
        )
        raise SystemExit(0)

    try:
        logging.info("Starting YRAAE GUI (auto_start=%s)", not args.no_autostart)
        from src.gui_app import run_gui_app

        exit_code = run_gui_app(auto_start=not args.no_autostart)
        logging.info("YRAAE GUI exited cleanly (code=%s)", exit_code)
        raise SystemExit(exit_code)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        logging.exception("Fatal error during YRAAE startup/execution")
        _show_message_box(
            "YRAAE Fatal Error",
            f"YRAAE の起動に失敗しました:\n\n{type(exc).__name__}: {exc}\n\n"
            f"診断ログ:\n{log_path}",
            0x10,
        )
        raise SystemExit(1)
    finally:
        _release_mutex(mutex_handle)


if __name__ == "__main__":
    main()
