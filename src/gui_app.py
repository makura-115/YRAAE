"""Terminal/Console-inspired PySide6 Desktop GUI for Real-Time Apollo Audio Enhancer."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.audio_router import (
    AudioDeviceInfo,
    RealtimeAudioRouter,
    check_audio_device_format,
    get_wasapi_devices,
    is_self_loop_route,
    is_virtual_cable_input,
)
from src.dsp_effects import DSPFinishChain, DSPParams
from src.media_controller import MediaState, WindowsMediaController, format_media_source_label
from src.realtime_engine import PRESETS, RESTORE_MODES, StreamingApolloProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "model": "official",
    "preset": "quality",
    "restore_mode": "additive",
    "crossover_hz": 12000.0,
    "wet_mix": 1.0,
    "dsp_enabled": True,
    "exciter": 0.15,
    "eq_low_db": 0.0,
    "eq_mid_db": 0.0,
    "eq_air_db": 0.0,
    "stereo_width": 1.00,
    "output_volume": 1.00,
    "muted": False,
    "input_device_name": "",
    "output_device_name": "",
    "allow_non_cable_autostart": False,
    "sr": 48000,
}

# Phosphor-terminal / hardware-console dark palette
BG_MAIN = "#090C11"
BG_PANEL = "#0F141D"
BG_WIDGET = "#141B27"
BORDER_SUBTLE = "#233044"
BORDER_BRIGHT = "#364B68"
TEXT_PRIMARY = "#E2EAF4"
TEXT_MUTED = "#7D8FA8"
ACCENT_GREEN = "#39FF88"
ACCENT_CYAN = "#38BDF8"
ACCENT_AMBER = "#FFB020"
ACCENT_RED = "#FF5C72"

TERMINAL_QSS = f"""
QMainWindow, QWidget {{
    background-color: {BG_MAIN};
    color: {TEXT_PRIMARY};
    font-family: "Cascadia Mono", "Consolas", "BIZ UDGothic", "Yu Gothic UI", monospace;
    font-size: 12px;
}}
QFrame#Panel {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 2px;
}}
QFrame#TelemetryBar {{
    background-color: #06080C;
    border: 1px solid {BORDER_BRIGHT};
    border-radius: 2px;
}}
QLabel#SectionTitle {{
    color: {ACCENT_CYAN};
    font-weight: bold;
    font-size: 12px;
    background: transparent;
}}
QLabel#ValueReadout {{
    color: {ACCENT_GREEN};
    font-weight: bold;
    background: transparent;
}}
QLabel#MutedLabel {{
    color: {TEXT_MUTED};
    background: transparent;
}}
QPushButton {{
    background-color: {BG_WIDGET};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_BRIGHT};
    border-radius: 2px;
    padding: 6px 10px;
    font-weight: bold;
}}
QPushButton:hover {{
    border-color: {ACCENT_CYAN};
    background-color: #1A2434;
}}
QPushButton:pressed {{
    background-color: #0D121A;
}}
QPushButton:disabled {{
    color: #465366;
    border-color: #1B2433;
    background-color: #0B0F16;
}}
QPushButton#MainBypassOn {{
    background-color: #0C2618;
    color: {ACCENT_GREEN};
    border: 2px solid {ACCENT_GREEN};
    font-size: 14px;
    padding: 10px 14px;
}}
QPushButton#MainBypassOn:hover {{
    background-color: #113522;
}}
QPushButton#MainBypassOff {{
    background-color: #2B1F09;
    color: {ACCENT_AMBER};
    border: 2px solid {ACCENT_AMBER};
    font-size: 14px;
    padding: 10px 14px;
}}
QPushButton#MainBypassOff:hover {{
    background-color: #3A2A0C;
}}
QPushButton[active="true"] {{
    background-color: #102A3A;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}
QPushButton#DspToggleOn {{
    background-color: #0E252F;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}
QPushButton#DspToggleOff {{
    background-color: {BG_WIDGET};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER_SUBTLE};
}}
QPushButton#StartBtn {{
    background-color: #0D2619;
    color: {ACCENT_GREEN};
    border: 1px solid {ACCENT_GREEN};
}}
QPushButton#StopBtn {{
    background-color: #2A1217;
    color: {ACCENT_RED};
    border: 1px solid {ACCENT_RED};
}}
QComboBox {{
    background-color: {BG_WIDGET};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_BRIGHT};
    border-radius: 2px;
    padding: 4px 8px;
}}
QComboBox:hover {{
    border-color: {ACCENT_CYAN};
}}
QComboBox QAbstractItemView {{
    background-color: {BG_PANEL};
    color: {TEXT_PRIMARY};
    selection-background-color: #1B334B;
    selection-color: {ACCENT_CYAN};
    border: 1px solid {BORDER_BRIGHT};
}}
QSlider::groove:horizontal {{
    border: 1px solid {BORDER_SUBTLE};
    height: 8px;
    background: #070A0F;
    border-radius: 1px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
    height: 8px;
    border-radius: 1px;
}}
QSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 1px solid {ACCENT_CYAN};
    width: 10px;
    margin: -4px 0;
    border-radius: 1px;
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT_GREEN};
    border-color: {ACCENT_GREEN};
}}
QSlider:disabled::sub-page:horizontal {{
    background: #253042;
    border-color: #253042;
}}
QSlider#SeekSlider::groove:horizontal {{
    border: 1px solid {BORDER_BRIGHT};
    height: 10px;
    background: #06090E;
    border-radius: 1px;
}}
QSlider#SeekSlider::sub-page:horizontal {{
    background: {ACCENT_GREEN};
    border: 1px solid {ACCENT_GREEN};
    height: 10px;
    border-radius: 1px;
}}
QSlider#SeekSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 1px solid {ACCENT_GREEN};
    width: 10px;
    margin: -4px 0;
    border-radius: 1px;
}}
QPushButton#PlayBtn {{
    background-color: #0D2619;
    color: {ACCENT_GREEN};
    border: 1px solid {ACCENT_GREEN};
    padding: 4px 10px;
}}
QPushButton#PlayBtn:hover {{
    background-color: #133824;
}}
QPushButton#TransportBtn {{
    background-color: {BG_WIDGET};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_BRIGHT};
    padding: 4px 8px;
}}
QPushButton#TransportBtn:hover {{
    border-color: {ACCENT_CYAN};
    color: {ACCENT_CYAN};
}}
QPushButton#MuteBtnOff {{
    background-color: {BG_WIDGET};
    color: {ACCENT_CYAN};
    border: 1px solid {BORDER_BRIGHT};
    padding: 3px 8px;
}}
QPushButton#MuteBtnOff:hover {{
    border-color: {ACCENT_CYAN};
}}
QPushButton#MuteBtnOn {{
    background-color: #2A1217;
    color: {ACCENT_RED};
    border: 1px solid {ACCENT_RED};
    padding: 3px 8px;
}}
"""


def _safe_float(val, default: float, lo: float, hi: float) -> float:
    try:
        if isinstance(val, bool):
            return default
        f = float(val)
        if not math.isfinite(f):
            return default
        return float(min(max(f, lo), hi))
    except (TypeError, ValueError):
        return default


def _safe_bool(val, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    return default


def _safe_str(val, default: str) -> str:
    return val if isinstance(val, str) else default


def _validate_config_strict(raw: object) -> Tuple[dict, bool]:
    """Validate config dict, returning (clamped_cfg, had_invalid_field)."""
    cfg = dict(DEFAULT_CONFIG)
    if not isinstance(raw, dict):
        return cfg, True

    bad = False

    def _chk_str(key: str, default: str, allowed: Optional[Tuple[str, ...]] = None) -> str:
        nonlocal bad
        if key not in raw:
            return default
        v = raw[key]
        if not isinstance(v, str) or (allowed is not None and v not in allowed):
            bad = True
            return default
        return v

    def _chk_bool(key: str, default: bool) -> bool:
        nonlocal bad
        if key not in raw:
            return default
        v = raw[key]
        if not isinstance(v, bool):
            bad = True
            return default
        return v

    def _chk_float(key: str, default: float, lo: float, hi: float) -> float:
        nonlocal bad
        if key not in raw:
            return default
        v = raw[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            bad = True
            return default
        f = float(v)
        if not math.isfinite(f) or f < lo or f > hi:
            bad = True
            return float(min(max(f, lo), hi)) if math.isfinite(f) else default
        return f

    cfg["model"] = _chk_str("model", DEFAULT_CONFIG["model"], ("official", "universal"))
    cfg["preset"] = _chk_str("preset", DEFAULT_CONFIG["preset"], tuple(PRESETS.keys()))
    cfg["restore_mode"] = _chk_str("restore_mode", DEFAULT_CONFIG["restore_mode"], RESTORE_MODES)
    cfg["crossover_hz"] = _chk_float("crossover_hz", DEFAULT_CONFIG["crossover_hz"], 6000.0, 18000.0)
    cfg["wet_mix"] = _chk_float("wet_mix", DEFAULT_CONFIG["wet_mix"], 0.0, 1.0)
    cfg["dsp_enabled"] = _chk_bool("dsp_enabled", DEFAULT_CONFIG["dsp_enabled"])
    cfg["exciter"] = _chk_float("exciter", DEFAULT_CONFIG["exciter"], 0.0, 1.0)
    cfg["eq_low_db"] = _chk_float("eq_low_db", DEFAULT_CONFIG["eq_low_db"], -6.0, 6.0)
    cfg["eq_mid_db"] = _chk_float("eq_mid_db", DEFAULT_CONFIG["eq_mid_db"], -6.0, 6.0)
    cfg["eq_air_db"] = _chk_float("eq_air_db", DEFAULT_CONFIG["eq_air_db"], -6.0, 6.0)
    cfg["stereo_width"] = _chk_float("stereo_width", DEFAULT_CONFIG["stereo_width"], 0.80, 1.40)
    cfg["output_volume"] = _chk_float("output_volume", DEFAULT_CONFIG["output_volume"], 0.0, 1.0)
    cfg["muted"] = _chk_bool("muted", DEFAULT_CONFIG["muted"])
    cfg["input_device_name"] = _chk_str("input_device_name", "")
    cfg["output_device_name"] = _chk_str("output_device_name", "")
    cfg["allow_non_cable_autostart"] = _chk_bool("allow_non_cable_autostart", False)

    if "sr" in raw:
        sr_raw = raw["sr"]
        if isinstance(sr_raw, bool) or not isinstance(sr_raw, int) or sr_raw not in (44100, 48000, 96000):
            bad = True
            cfg["sr"] = DEFAULT_CONFIG["sr"]
        else:
            cfg["sr"] = sr_raw

    return cfg, bad


def validate_config(raw: object) -> dict:
    """Validate and clamp loaded config values against schema defaults."""
    cfg, _ = _validate_config_strict(raw)
    return cfg


def load_config_with_status() -> Tuple[dict, bool]:
    """Load config.json once, returning (validated_cfg, was_corrupt)."""
    if CONFIG_PATH.is_file():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("config.json root must be a JSON object")
            cfg, had_invalid = _validate_config_strict(loaded)
            if had_invalid:
                logger.warning("config.json contained invalid field types; holding auto-start with safe volume.")
                vol_raw = loaded.get("output_volume")
                vol_valid = (
                    isinstance(vol_raw, (int, float))
                    and not isinstance(vol_raw, bool)
                    and math.isfinite(float(vol_raw))
                    and 0.0 <= float(vol_raw) <= 1.0
                )
                if not vol_valid:
                    cfg["output_volume"] = 0.50
                return cfg, True
            return cfg, False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse config.json (%s); holding auto-start with safe defaults.", exc)
            safe_cfg = dict(DEFAULT_CONFIG)
            safe_cfg["output_volume"] = 0.50
            return safe_cfg, True
    return dict(DEFAULT_CONFIG), False


def load_config() -> dict:
    cfg, _ = load_config_with_status()
    return cfg


_DEFAULT_LOAD_CONFIG = load_config


def save_config(cfg: dict) -> Optional[str]:
    """Atomically save config.json in the same directory. Returns error string on failure, else None."""
    tmp_path = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.tmp.{os.getpid()}")
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(validate_config(cfg), indent=2, ensure_ascii=False)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(str(tmp_path), str(CONFIG_PATH))
        return None
    except Exception as exc:  # noqa: BLE001
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:  # noqa: BLE001
            pass
        return f"{type(exc).__name__}: {exc}"


class EngineStartWorker(QThread):
    """Loads Apollo weights & starts WASAPI router off the UI thread with cancel & rollback."""

    started_ok = Signal(int, object, object, float)  # (generation, processor, router, load_sec)
    failed = Signal(int, str)                        # (generation, error_msg)

    def __init__(
        self,
        generation: int,
        cancel_event: threading.Event,
        in_dev: AudioDeviceInfo,
        out_dev: AudioDeviceInfo,
        sr: int,
        model_key: str,
        preset_key: str,
        get_live_settings: Callable[[], dict],
        dsp_chain: DSPFinishChain,
    ) -> None:
        super().__init__()
        self.generation = int(generation)
        self.cancel_event = cancel_event
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.sr = sr
        self.model_key = model_key
        self.preset_key = preset_key
        self.get_live_settings = get_live_settings
        self.dsp_chain = dsp_chain
        self._handoff_lock = threading.Lock()
        self._pending_handoff: Optional[Tuple[int, StreamingApolloProcessor, RealtimeAudioRouter]] = None
        self._retained_unstopped: Optional[Tuple[int, Optional[StreamingApolloProcessor], RealtimeAudioRouter]] = None

    def claim_handoff(self) -> Optional[Tuple[int, StreamingApolloProcessor, RealtimeAudioRouter]]:
        """Atomically claim launched (gen, processor, router) exactly once (GUI slot or closeEvent)."""
        with self._handoff_lock:
            item = self._pending_handoff
            self._pending_handoff = None
            return item

    def claim_unstopped(self) -> Optional[Tuple[int, Optional[StreamingApolloProcessor], RealtimeAudioRouter]]:
        """Atomically claim a router whose rollback stop timed out so GUI retains ownership."""
        with self._handoff_lock:
            item = self._retained_unstopped
            self._retained_unstopped = None
            return item

    def run(self) -> None:
        processor: Optional[StreamingApolloProcessor] = None
        router: Optional[RealtimeAudioRouter] = None
        handed_off = False
        err_msg: Optional[str] = None
        load_sec = 0.0
        try:
            if self.cancel_event.is_set():
                return

            check_audio_device_format(self.in_dev, self.out_dev, self.sr, channels=2)
            if self.cancel_event.is_set():
                return

            snap = self.get_live_settings()
            processor = StreamingApolloProcessor(
                io_sr=self.sr,
                channels=2,
                preset=PRESETS[self.preset_key],
                use_fp16=True,
                restore_mode=snap["restore_mode"],
                crossover_hz=snap["crossover_hz"],
                checkpoint=self.model_key,
            )
            load_sec = processor.load()

            if self.cancel_event.is_set():
                return

            # Re-read live UI settings right before stream creation so changes during load apply at sample 0
            snap = self.get_live_settings()
            processor.restore_mode = snap["restore_mode"]
            processor.crossover_hz = snap["crossover_hz"]

            router = RealtimeAudioRouter(
                processor=processor,
                input_device=self.in_dev,
                output_device=self.out_dev,
                wet_mix=snap["wet_mix"],
                bypass=snap["bypass"],
                output_volume=snap["output_volume"],
                muted=snap["muted"],
                dsp_chain=self.dsp_chain,
            )
            if self.cancel_event.is_set():
                return

            router.start()

            if self.cancel_event.is_set():
                return

            with self._handoff_lock:
                if not self.cancel_event.is_set():
                    self._pending_handoff = (self.generation, processor, router)
                    handed_off = True
        except Exception as exc:  # noqa: BLE001
            logger.exception("Engine startup failed (model=%s, preset=%s)", self.model_key, self.preset_key)
            if not self.cancel_event.is_set():
                err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            if not handed_off:
                stopped = True
                if router is not None:
                    stopped = router.stop()
                    if not stopped:
                        logger.warning("Startup rollback stop() timed out; retaining router ownership for GUI.")
                        with self._handoff_lock:
                            self._retained_unstopped = (self.generation, processor, router)
                if processor is not None and stopped:
                    try:
                        processor.unload()
                    except Exception:  # noqa: BLE001
                        logger.exception("Failed to unload processor during startup rollback")

        # Emit signals ONLY AFTER all rollback/cleanup is complete so UI never re-enables START prematurely
        if handed_off and processor is not None and router is not None:
            self.started_ok.emit(self.generation, processor, router, load_sec)
        elif err_msg is not None and not self.cancel_event.is_set():
            self.failed.emit(self.generation, err_msg)


class EngineStopWorker(QThread):
    """Stops router and unloads model off the UI thread; stores result atomically for claim."""

    stopped = Signal(bool, object, object, str)  # (success, router_if_alive, processor_if_kept, err_msg)

    def __init__(
        self,
        router: Optional[RealtimeAudioRouter],
        processor: Optional[StreamingApolloProcessor],
    ) -> None:
        super().__init__()
        self._router = router
        self._processor = processor
        self._result_lock = threading.Lock()
        self._pending_result: Optional[Tuple[bool, object, object, str]] = None

    def claim_result(self) -> Optional[Tuple[bool, object, object, str]]:
        """Atomically claim the stop outcome (consumed by stopped slot, finished slot, or closeEvent)."""
        with self._result_lock:
            res = self._pending_result
            self._pending_result = None
            return res

    def _publish_result(self, success: bool, router, processor, err_msg: str) -> None:
        with self._result_lock:
            self._pending_result = (success, router, processor, err_msg)
        self.stopped.emit(success, router, processor, err_msg)

    def run(self) -> None:
        err_msg = ""
        try:
            if self._router is not None:
                ok = self._router.stop()
                if not ok:
                    self._publish_result(False, self._router, self._processor, "worker stop timed out")
                    return
                self._router = None
            if self._processor is not None:
                self._processor.unload()
                self._processor = None
            self._publish_result(True, None, None, "")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Exception during EngineStopWorker shutdown")
            err_msg = f"{type(exc).__name__}: {exc}"
            router_alive = self._router is not None and getattr(self._router, "is_worker_alive", False)
            self._publish_result(not router_alive, self._router if router_alive else None, None, err_msg)


class DualSpectrumWidget(QWidget):
    """Real-time Dual-Trace FFT Spectrum Analyzer (DRY amber vs WET cyan/green + XOVER cursor)."""

    def __init__(self, sr: int = 48_000, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.sr = sr
        self.n_fft = 2048
        self.window = np.hanning(self.n_fft).astype(np.float32)
        self.freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sr)
        self.n_bins = 128
        self._bin_edges = np.linspace(0.0, self.sr / 2.0, self.n_bins + 1)

        self.dry_db = np.full(self.n_bins, -96.0, dtype=np.float32)
        self.wet_db = np.full(self.n_bins, -96.0, dtype=np.float32)
        self.crossover_hz = 12000.0
        self.show_crossover = True
        self.bypass = False

        self.setMinimumHeight(145)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _compute_binned_db(self, samples: np.ndarray) -> np.ndarray:
        if len(samples) < self.n_fft:
            return np.full(self.n_bins, -96.0, dtype=np.float32)
        seg_raw = samples[-self.n_fft :]
        if not np.isfinite(seg_raw).all():
            seg_raw = np.nan_to_num(seg_raw, nan=0.0, posinf=0.0, neginf=0.0)
        seg = seg_raw * self.window
        mag = np.abs(np.fft.rfft(seg)) / (self.n_fft * 0.25)
        db = 20.0 * np.log10(mag + 1e-6)
        binned = np.empty(self.n_bins, dtype=np.float32)
        f_idx = np.searchsorted(self.freqs, self._bin_edges)
        for i in range(self.n_bins):
            lo, hi = int(f_idx[i]), max(int(f_idx[i]) + 1, int(f_idx[i + 1]))
            binned[i] = float(np.max(db[lo:hi])) if lo < len(db) else -96.0
        return np.clip(binned, -96.0, 0.0)

    def update_samples(
        self,
        dry: np.ndarray,
        wet: np.ndarray,
        crossover_hz: float,
        show_crossover: bool,
        bypass: bool,
    ) -> None:
        new_dry = self._compute_binned_db(dry)
        new_wet = self._compute_binned_db(wet)
        # Fast attack, smooth terminal-phosphor decay
        self.dry_db = np.where(new_dry > self.dry_db, 0.55 * new_dry + 0.45 * self.dry_db, 0.22 * new_dry + 0.78 * self.dry_db)
        self.wet_db = np.where(new_wet > self.wet_db, 0.55 * new_wet + 0.45 * self.wet_db, 0.22 * new_wet + 0.78 * self.wet_db)
        self.crossover_hz = crossover_hz
        self.show_crossover = show_crossover
        self.bypass = bypass
        self.update()

    def clear_trace(self) -> None:
        self.dry_db.fill(-96.0)
        self.wet_db.fill(-96.0)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        w, h = self.width(), self.height()
        ml, mr, mt, mb = 36, 10, 12, 22
        pw = max(10, w - ml - mr)
        ph = max(10, h - mt - mb)

        # Background
        p.fillRect(0, 0, w, h, QColor("#06090E"))
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1))
        p.drawRect(ml, mt, pw, ph)

        min_db, max_db = -90.0, -6.0
        max_freq = self.sr / 2.0

        def fx(freq: float) -> float:
            return ml + (freq / max_freq) * pw

        def fy(db: float) -> float:
            norm = (float(np.clip(db, min_db, max_db)) - min_db) / (max_db - min_db)
            return mt + ph * (1.0 - norm)

        # Grid lines
        grid_pen = QPen(QColor("#152030"), 1, Qt.DotLine)
        label_pen = QPen(QColor(TEXT_MUTED))
        font = QFont("Consolas", 8)
        p.setFont(font)

        for db_mark in (-80, -60, -40, -20):
            y = fy(db_mark)
            p.setPen(grid_pen)
            p.drawLine(ml, int(y), ml + pw, int(y))
            p.setPen(label_pen)
            p.drawText(2, int(y) + 3, f"{db_mark:>3d}")

        for khz in (4, 8, 12, 16, 20, 24):
            freq = khz * 1000.0
            if freq > max_freq:
                continue
            x = fx(freq)
            p.setPen(grid_pen)
            p.drawLine(int(x), mt, int(x), mt + ph)
            p.setPen(label_pen)
            p.drawText(int(x) - 10, mt + ph + 14, f"{khz}k")

        # Build Dry and Wet polyline paths
        xs = np.linspace(ml, ml + pw, self.n_bins)
        dry_path = QPainterPath()
        wet_path = QPainterPath()
        diff_path = QPainterPath()

        for i in range(self.n_bins):
            x = float(xs[i])
            yd = fy(self.dry_db[i])
            yw = fy(self.wet_db[i])
            if i == 0:
                dry_path.moveTo(x, yd)
                wet_path.moveTo(x, yw)
            else:
                dry_path.lineTo(x, yd)
                wet_path.lineTo(x, yw)

        # Highlight AI-added energy (where WET > DRY) with subtle phosphor-cyan fill
        if not self.bypass:
            diff_path.moveTo(float(xs[0]), fy(max(self.wet_db[0], self.dry_db[0])))
            for i in range(1, self.n_bins):
                diff_path.lineTo(float(xs[i]), fy(max(self.wet_db[i], self.dry_db[i])))
            for i in range(self.n_bins - 1, -1, -1):
                diff_path.lineTo(float(xs[i]), fy(self.dry_db[i]))
            diff_path.closeSubpath()
            p.fillPath(diff_path, QBrush(QColor(57, 255, 136, 55)))

        # Draw DRY trace (amber)
        p.setPen(QPen(QColor(ACCENT_AMBER), 1.3, Qt.SolidLine if self.bypass else Qt.DashLine))
        p.drawPath(dry_path)

        # Draw WET trace (phosphor green/cyan)
        if not self.bypass:
            p.setPen(QPen(QColor(ACCENT_GREEN), 1.6))
            p.drawPath(wet_path)

        # Crossover vertical cursor
        if self.show_crossover and 0 < self.crossover_hz < max_freq:
            cx = fx(self.crossover_hz)
            p.setPen(QPen(QColor(ACCENT_CYAN), 1.2, Qt.DashLine))
            p.drawLine(int(cx), mt, int(cx), mt + ph)
            p.drawText(int(cx) + 4, mt + 12, f"XOVER {int(self.crossover_hz/1000)}k")

        # Legend (well spaced for HiDPI scaling)
        p.setPen(QPen(QColor(ACCENT_AMBER)))
        p.drawText(ml + 8, mt + 13, "-- DRY (Input)")
        p.setPen(QPen(QColor(ACCENT_GREEN if not self.bypass else TEXT_MUTED)))
        p.drawText(ml + 145, mt + 13, "-- MIX (Apollo+DSP, pre-vol)")
        p.end()


class SegmentedMeterWidget(QWidget):
    """Compact ASCII/LED-style segmented stereo level meter (L / R)."""

    def __init__(self, label: str, accent: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.label = label
        self.accent = QColor(accent)
        self.db_l = -99.0
        self.db_r = -99.0
        self.setFixedHeight(32)

    def set_levels(self, db_l: float, db_r: float) -> None:
        if not math.isfinite(db_l):
            db_l = -99.0
        if not math.isfinite(db_r):
            db_r = -99.0
        self.db_l = 0.6 * db_l + 0.4 * self.db_l if db_l > self.db_l else 0.25 * db_l + 0.75 * self.db_l
        self.db_r = 0.6 * db_r + 0.4 * self.db_r if db_r > self.db_r else 0.25 * db_r + 0.75 * self.db_r
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#070A0F"))
        p.setFont(QFont("Consolas", 9))

        label_w = 46
        val_w = 68
        bar_w = max(40, w - label_w - val_w - 8)
        n_segs = 22
        seg_w = max(2, int((bar_w - (n_segs - 1) * 2) / n_segs))

        for row, (ch_name, db_val) in enumerate((("L", self.db_l), ("R", self.db_r))):
            y = 4 + row * 14
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(4, y + 9, f"{self.label}{ch_name}")

            norm = float(np.clip((db_val + 60.0) / 60.0, 0.0, 1.0))
            lit = int(round(norm * n_segs))
            for s in range(n_segs):
                x = label_w + s * (seg_w + 2)
                if s < lit:
                    if s >= n_segs - 2:
                        col = QColor(ACCENT_RED)
                    elif s >= n_segs - 5:
                        col = QColor(ACCENT_AMBER)
                    else:
                        col = self.accent
                else:
                    col = QColor("#161F2D")
                p.fillRect(x, y, seg_w, 10, col)

            p.setPen(QColor(TEXT_PRIMARY if db_val > -80 else TEXT_MUTED))
            txt = f"{db_val:5.1f}dB" if db_val > -90 else "  -inf "
            p.drawText(w - val_w, y + 9, txt)
        p.end()


def _fmt_time(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class SeekSlider(QSlider):
    """Clickable horizontal seek slider that jumps immediately to clicked timestamp."""

    seek_requested = Signal(float)  # target seconds

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Horizontal, parent)
        self.setObjectName("SeekSlider")
        self.setRange(0, 1000)
        self.setValue(0)
        self.setCursor(Qt.PointingHandCursor)
        self.duration_sec: float = 0.0
        self.is_dragging: bool = False
        self._drag_cancelled: bool = False
        self.current_session_gen: int = 0
        self.drag_session_gen: int = 0
        self.drag_duration_sec: float = 0.0

    def cancel_drag(self) -> None:
        if self.is_dragging:
            self.is_dragging = False
            self._drag_cancelled = True

    def _x_to_ratio(self, x: float) -> float:
        w = max(1, self.width())
        return float(np.clip(x / w, 0.0, 1.0))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled() and event.button() == Qt.LeftButton and self.duration_sec > 0.0:
            self.is_dragging = True
            self._drag_cancelled = False
            self.drag_session_gen = self.current_session_gen
            self.drag_duration_sec = self.duration_sec
            ratio = self._x_to_ratio(event.position().x())
            self.setValue(int(round(ratio * self.maximum())))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled() and self.is_dragging and self.drag_duration_sec > 0.0:
            ratio = self._x_to_ratio(event.position().x())
            self.setValue(int(round(ratio * self.maximum())))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and (self.is_dragging or self._drag_cancelled):
            was_dragging = self.is_dragging
            self.is_dragging = False
            self._drag_cancelled = False
            if (
                was_dragging
                and self.isEnabled()
                and self.drag_duration_sec > 0.0
                and self.drag_session_gen == self.current_session_gen
            ):
                ratio = self._x_to_ratio(event.position().x())
                self.setValue(int(round(ratio * self.maximum())))
                self.seek_requested.emit(ratio * self.drag_duration_sec)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ApolloConsoleWindow(QMainWindow):
    """Main Terminal-Styled Audio Console Window."""

    def __init__(self, auto_start: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("YRAAE // REALTIME AUDIO CONSOLE")
        self.resize(980, 825)
        self.setMinimumSize(900, 765)

        if load_config is _DEFAULT_LOAD_CONFIG:
            self.cfg, self._config_corrupt = load_config_with_status()
        else:
            raw_loaded = load_config()
            self.cfg, self._config_corrupt = _validate_config_strict(raw_loaded)
        self._saved_input_name: str = str(self.cfg.get("input_device_name", ""))
        self._saved_output_name: str = str(self.cfg.get("output_device_name", ""))
        self._committed_model: str = str(self.cfg.get("model", "official"))
        self._committed_preset: str = str(self.cfg.get("preset", "quality"))
        self._last_stop_outcome: Optional[Tuple[bool, str]] = None
        self.inputs: List[AudioDeviceInfo] = []
        self.outputs: List[AudioDeviceInfo] = []

        self.dsp_chain = DSPFinishChain(
            sr=int(self.cfg["sr"]),
            channels=2,
            params=DSPParams(
                enabled=bool(self.cfg["dsp_enabled"]),
                exciter=float(self.cfg["exciter"]),
                eq_low_db=float(self.cfg["eq_low_db"]),
                eq_mid_db=float(self.cfg["eq_mid_db"]),
                eq_air_db=float(self.cfg["eq_air_db"]),
                stereo_width=float(self.cfg["stereo_width"]),
            ),
        )
        self.processor: Optional[StreamingApolloProcessor] = None
        self.router: Optional[RealtimeAudioRouter] = None
        self.start_worker: Optional[EngineStartWorker] = None
        self.stop_worker: Optional[EngineStopWorker] = None
        self._pending_restart: bool = False
        self._pending_error_msg: Optional[str] = None
        self._start_gen: int = 0
        self._start_cancel: Optional[threading.Event] = None
        self._closing: bool = False
        self._deferred_close_ready: bool = False
        self._close_stop_failed: bool = False
        self._restoring: bool = True
        self._config_dirty: bool = False
        self._live_lock = threading.Lock()
        self._live_settings: dict = {
            "restore_mode": str(self.cfg["restore_mode"]),
            "crossover_hz": float(self.cfg["crossover_hz"]),
            "wet_mix": float(self.cfg["wet_mix"]),
            "bypass": False,
            "output_volume": float(self.cfg["output_volume"]),
            "muted": bool(self.cfg["muted"]),
        }

        self.media_ctrl = WindowsMediaController(poll_interval_sec=0.4)
        self.media_ctrl.start()
        self._last_media_style_key: str = ""
        self._last_media_gen: int = 0
        self.bypass = False
        self.muted = bool(self.cfg["muted"])
        self.is_loading = False

        self._build_ui()
        self._bind_shortcuts()

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self._flush_config_save)

        try:
            self._refresh_devices()
            self._sync_ui_from_config()
        finally:
            self._restoring = False

        # 30 fps live telemetry, meter & spectrum timer
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start()

        self._auto_start_timer = QTimer(self)
        self._auto_start_timer.setSingleShot(True)
        self._auto_start_timer.setInterval(200)
        self._auto_start_timer.timeout.connect(self._try_auto_start)
        if auto_start:
            self._auto_start_timer.start()

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(12, 10, 12, 10)
        main_lay.setSpacing(10)

        # 1. Top CLI-style Telemetry Strip
        tele_frame = QFrame()
        tele_frame.setObjectName("TelemetryBar")
        tele_lay = QHBoxLayout(tele_frame)
        tele_lay.setContentsMargins(10, 7, 10, 7)

        self.lbl_status_dot = QLabel("○ STOPPED")
        self.lbl_status_dot.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: bold;")
        self.lbl_telemetry = QLabel(
            "YRAAE // READY  |  GPU: --ms (RTF --)  |  BUF: 0.00s  |  VRAM: --MB  |  XRUN: 0"
        )
        self.lbl_telemetry.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        tele_lay.addWidget(self.lbl_status_dot)
        tele_lay.addSpacing(12)
        tele_lay.addWidget(self.lbl_telemetry, 1)
        main_lay.addWidget(tele_frame)

        # 2. Live Dual-Trace Spectrum & Meters Panel
        vis_frame = QFrame()
        vis_frame.setObjectName("Panel")
        vis_lay = QVBoxLayout(vis_frame)
        vis_lay.setContentsMargins(10, 8, 10, 8)
        vis_lay.setSpacing(6)

        vis_title = QLabel("== [ 00 // LIVE SPECTRUM : DRY vs APOLLO+DSP (0-24 kHz) ] ==")
        vis_title.setObjectName("SectionTitle")
        vis_lay.addWidget(vis_title)

        self.spectrum = DualSpectrumWidget(sr=int(self.cfg["sr"]))
        vis_lay.addWidget(self.spectrum)

        meters_lay = QHBoxLayout()
        meters_lay.setSpacing(10)
        self.meter_in = SegmentedMeterWidget("IN ", ACCENT_AMBER)
        self.meter_out = SegmentedMeterWidget("OUT", ACCENT_GREEN)
        meters_lay.addWidget(self.meter_in, 1)
        meters_lay.addWidget(self.meter_out, 1)
        vis_lay.addLayout(meters_lay)
        main_lay.addWidget(vis_frame)

        # 2.5. YouTube / SMTC Media Transport & Seek Bar Panel
        media_frame = QFrame()
        media_frame.setObjectName("Panel")
        media_lay = QVBoxLayout(media_frame)
        media_lay.setContentsMargins(12, 8, 12, 8)
        media_lay.setSpacing(6)

        media_top = QHBoxLayout()
        media_top.setSpacing(10)
        self.lbl_media_hdr = QLabel("== [ MEDIA // SMTC ] ==")
        self.lbl_media_hdr.setObjectName("SectionTitle")
        self.lbl_media_track = QLabel("○ NO ACTIVE MEDIA  (YouTube等を再生すると自動連携)")
        self.lbl_media_track.setObjectName("MutedLabel")
        self.lbl_media_track.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        media_top.addWidget(self.lbl_media_hdr)
        media_top.addWidget(self.lbl_media_track, 1)
        media_lay.addLayout(media_top)

        # Volume control bar right above playback/seek bar
        vol_row = QHBoxLayout()
        vol_row.setSpacing(8)
        self.btn_mute = QPushButton("[ VOL ]")
        self.btn_mute.setObjectName("MuteBtnOff")
        self.btn_mute.setCursor(Qt.PointingHandCursor)
        self.btn_mute.setFixedWidth(74)
        self.btn_mute.setToolTip("ミュート切替 (↑ / ↓キーで音量調整)")
        self.btn_mute.clicked.connect(self.toggle_mute)

        self.sld_volume = QSlider(Qt.Horizontal)
        self.sld_volume.setRange(0, 100)
        self.sld_volume.setValue(100)
        self.sld_volume.setCursor(Qt.PointingHandCursor)
        self.sld_volume.valueChanged.connect(self._on_volume_changed)

        self.lbl_volume = QLabel("100% ( 0.0 dB)")
        self.lbl_volume.setObjectName("ValueReadout")
        self.lbl_volume.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_volume.setFixedWidth(108)

        vol_row.addWidget(self.btn_mute)
        vol_row.addWidget(self.sld_volume, 1)
        vol_row.addWidget(self.lbl_volume)
        media_lay.addLayout(vol_row)

        self.btn_prev = QPushButton("[|◀]")
        self.btn_prev.setObjectName("TransportBtn")
        self.btn_prev.setCursor(Qt.PointingHandCursor)
        self.btn_prev.setToolTip("前の曲")
        self.btn_prev.clicked.connect(lambda: self.media_ctrl.skip_previous(self._last_media_gen))

        self.btn_rew = QPushButton("[-5s]")
        self.btn_rew.setObjectName("TransportBtn")
        self.btn_rew.setCursor(Qt.PointingHandCursor)
        self.btn_rew.setToolTip("5秒戻す (←キー)")
        self.btn_rew.clicked.connect(lambda: self.media_ctrl.seek_relative(-5.0, self._last_media_gen))

        self.btn_play_pause = QPushButton("[ ▶ PLAY ]")
        self.btn_play_pause.setObjectName("PlayBtn")
        self.btn_play_pause.setCursor(Qt.PointingHandCursor)
        self.btn_play_pause.setFixedWidth(104)
        self.btn_play_pause.setToolTip("再生 / 一時停止 (K / Pキー)")
        self.btn_play_pause.clicked.connect(lambda: self.media_ctrl.toggle_play_pause(self._last_media_gen))

        self.btn_fwd = QPushButton("[+5s]")
        self.btn_fwd.setObjectName("TransportBtn")
        self.btn_fwd.setCursor(Qt.PointingHandCursor)
        self.btn_fwd.setToolTip("5秒進める (→キー)")
        self.btn_fwd.clicked.connect(lambda: self.media_ctrl.seek_relative(5.0, self._last_media_gen))

        self.btn_next = QPushButton("[▶|]")
        self.btn_next.setObjectName("TransportBtn")
        self.btn_next.setCursor(Qt.PointingHandCursor)
        self.btn_next.setToolTip("次の曲")
        self.btn_next.clicked.connect(lambda: self.media_ctrl.skip_next(self._last_media_gen))

        seek_row = QHBoxLayout()
        seek_row.setSpacing(6)
        for b in (self.btn_prev, self.btn_rew, self.btn_play_pause, self.btn_fwd, self.btn_next):
            seek_row.addWidget(b)
        seek_row.addSpacing(8)

        self.lbl_media_pos = QLabel("00:00")
        self.lbl_media_pos.setObjectName("ValueReadout")
        self.lbl_media_pos.setFixedWidth(48)

        self.sld_seek = SeekSlider()
        self.sld_seek.seek_requested.connect(self._on_seek_requested)
        self.sld_seek.valueChanged.connect(self._on_seek_slider_moved)

        self.lbl_media_dur = QLabel("00:00")
        self.lbl_media_dur.setObjectName("MutedLabel")
        self.lbl_media_dur.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_media_dur.setFixedWidth(48)

        seek_row.addWidget(self.lbl_media_pos)
        seek_row.addWidget(self.sld_seek, 1)
        seek_row.addWidget(self.lbl_media_dur)
        media_lay.addLayout(seek_row)
        main_lay.addWidget(media_frame)

        # 3. Two-Column Rack (Left: Apollo Core, Right: DSP Finish)
        rack_lay = QHBoxLayout()
        rack_lay.setSpacing(10)

        # --- Left Rack: Apollo Core ---
        core_frame = QFrame()
        core_frame.setObjectName("Panel")
        core_lay = QVBoxLayout(core_frame)
        core_lay.setContentsMargins(12, 10, 12, 10)
        core_lay.setSpacing(10)

        lbl_core = QLabel("== [ 01 // APOLLO AI CORE ] ==")
        lbl_core.setObjectName("SectionTitle")
        core_lay.addWidget(lbl_core)

        self.btn_bypass = QPushButton("[ ● AI ENHANCER : ON   (SPACE) ]")
        self.btn_bypass.setObjectName("MainBypassOn")
        self.btn_bypass.setCursor(Qt.PointingHandCursor)
        self.btn_bypass.clicked.connect(self.toggle_bypass)
        core_lay.addWidget(self.btn_bypass)

        # Mode buttons
        mode_lbl = QLabel("RESTORATION MODE  (Mキーで切替)")
        mode_lbl.setObjectName("MutedLabel")
        core_lay.addWidget(mode_lbl)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.mode_buttons = {}
        for key, label in (
            ("additive", "[ ADDITIVE ]"),
            ("crossover", "[ CROSSOVER ]"),
            ("full", "[ FULLBAND ]"),
        ):
            btn = QPushButton(label)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self.set_restore_mode(k))
            mode_row.addWidget(btn)
            self.mode_buttons[key] = btn
        core_lay.addLayout(mode_row)

        # Wet Mix slider
        self.sld_wet, self.lbl_wet = self._make_slider_row(
            core_lay, "WET MIX (補完の強さ)", 0, 100, 100, lambda v: f"{v:3d}%"
        )
        self.sld_wet.valueChanged.connect(self._on_wet_changed)

        # Crossover slider (6..18 kHz)
        self.sld_xover, self.lbl_xover = self._make_slider_row(
            core_lay, "CROSSOVER FREQ ([ / ])", 6, 18, 12, lambda v: f"{v:2d} kHz"
        )
        self.sld_xover.valueChanged.connect(self._on_xover_changed)

        hint = QLabel("TIP: のっぺり感が出る曲は WET 65-85% + EXCITER 15-30% がおすすめ")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        core_lay.addWidget(hint)
        core_lay.addStretch(1)

        # --- Right Rack: DSP Finish ---
        dsp_frame = QFrame()
        dsp_frame.setObjectName("Panel")
        dsp_lay = QVBoxLayout(dsp_frame)
        dsp_lay.setContentsMargins(12, 10, 12, 10)
        dsp_lay.setSpacing(8)

        dsp_hdr = QHBoxLayout()
        lbl_dsp = QLabel("== [ 02 // DSP FINISH ] ==")
        lbl_dsp.setObjectName("SectionTitle")
        self.btn_dsp_toggle = QPushButton("[ ● DSP : ON (D) ]")
        self.btn_dsp_toggle.setObjectName("DspToggleOn")
        self.btn_dsp_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_dsp_toggle.clicked.connect(self.toggle_dsp)
        self.btn_dsp_reset = QPushButton("[ FLAT ]")
        self.btn_dsp_reset.setCursor(Qt.PointingHandCursor)
        self.btn_dsp_reset.clicked.connect(self.reset_dsp_flat)
        dsp_hdr.addWidget(lbl_dsp)
        dsp_hdr.addStretch(1)
        dsp_hdr.addWidget(self.btn_dsp_toggle)
        dsp_hdr.addWidget(self.btn_dsp_reset)
        dsp_lay.addLayout(dsp_hdr)

        self.sld_exciter, self.lbl_exciter = self._make_slider_row(
            dsp_lay, "EXCITER  (倍音 / キレ)", 0, 100, 15, lambda v: f"{v:3d}%"
        )
        self.sld_eq_low, self.lbl_eq_low = self._make_slider_row(
            dsp_lay, "EQ LOW    80 Hz (低域)", -60, 60, 0, lambda v: f"{v/10:+4.1f} dB"
        )
        self.sld_eq_mid, self.lbl_eq_mid = self._make_slider_row(
            dsp_lay, "EQ VOCAL 3.5 kHz (艶)", -60, 60, 0, lambda v: f"{v/10:+4.1f} dB"
        )
        self.sld_eq_air, self.lbl_eq_air = self._make_slider_row(
            dsp_lay, "EQ AIR   14 kHz (空気)", -60, 60, 0, lambda v: f"{v/10:+4.1f} dB"
        )
        self.sld_width, self.lbl_width = self._make_slider_row(
            dsp_lay, "WIDTH   (ステレオ広がり)", 80, 140, 100, lambda v: f"{v:3d}%"
        )

        for sld in (self.sld_exciter, self.sld_eq_low, self.sld_eq_mid, self.sld_eq_air, self.sld_width):
            sld.valueChanged.connect(self._on_dsp_slider_changed)
        dsp_lay.addStretch(1)

        rack_lay.addWidget(core_frame, 1)
        rack_lay.addWidget(dsp_frame, 1)
        main_lay.addLayout(rack_lay)

        # 4. Bottom Rack: Routing & Engine Control
        eng_frame = QFrame()
        eng_frame.setObjectName("Panel")
        eng_lay = QVBoxLayout(eng_frame)
        eng_lay.setContentsMargins(12, 8, 12, 10)
        eng_lay.setSpacing(8)

        lbl_eng = QLabel("== [ 03 // ROUTING & ENGINE (変更後は START/RESTART で反映) ] ==")
        lbl_eng.setObjectName("SectionTitle")
        eng_lay.addWidget(lbl_eng)

        dev_row = QHBoxLayout()
        dev_row.setSpacing(8)
        dev_row.addWidget(QLabel("IN :"))
        self.cmb_in = QComboBox()
        self.cmb_in.currentIndexChanged.connect(self._on_route_selection_changed)
        dev_row.addWidget(self.cmb_in, 1)
        dev_row.addWidget(QLabel("OUT:"))
        self.cmb_out = QComboBox()
        self.cmb_out.currentIndexChanged.connect(self._on_route_selection_changed)
        dev_row.addWidget(self.cmb_out, 1)
        self.btn_refresh = QPushButton("[ ↻ ]")
        self.btn_refresh.setToolTip("オーディオデバイス一覧を再スキャン")
        self.btn_refresh.clicked.connect(self._refresh_devices)
        dev_row.addWidget(self.btn_refresh)
        eng_lay.addLayout(dev_row)

        ctl_row = QHBoxLayout()
        ctl_row.setSpacing(8)
        ctl_row.addWidget(QLabel("MODEL:"))
        self.cmb_model = QComboBox()
        self.cmb_model.addItem("Official Apollo (256-dim / 推奨)", "official")
        self.cmb_model.addItem("Universal Apollo (384-dim)", "universal")
        self.cmb_model.currentIndexChanged.connect(self._on_route_selection_changed)
        ctl_row.addWidget(self.cmb_model, 1)

        ctl_row.addWidget(QLabel("PRESET:"))
        self.cmb_preset = QComboBox()
        for key, preset in PRESETS.items():
            est = preset.algorithmic_latency_sec + preset.prebuffer_sec
            self.cmb_preset.addItem(f"{key} (~{est:.1f}s)", key)
        self.cmb_preset.currentIndexChanged.connect(self._on_route_selection_changed)
        ctl_row.addWidget(self.cmb_preset, 1)

        self.btn_start = QPushButton("[ ▶ START / APPLY ]")
        self.btn_start.setObjectName("StartBtn")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self.start_engine)

        self.btn_stop = QPushButton("[ ■ STOP ]")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.clicked.connect(self.stop_engine_async)
        self.btn_stop.setEnabled(False)

        ctl_row.addWidget(self.btn_start)
        ctl_row.addWidget(self.btn_stop)
        eng_lay.addLayout(ctl_row)

        main_lay.addWidget(eng_frame)

    def _make_slider_row(
        self,
        parent_layout: QVBoxLayout,
        title: str,
        min_v: int,
        max_v: int,
        default_v: int,
        fmt_fn,
    ) -> Tuple[QSlider, QLabel]:
        row_box = QVBoxLayout()
        row_box.setSpacing(2)
        hdr = QHBoxLayout()
        lbl_t = QLabel(title)
        lbl_t.setObjectName("MutedLabel")
        lbl_v = QLabel(fmt_fn(default_v))
        lbl_v.setObjectName("ValueReadout")
        lbl_v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hdr.addWidget(lbl_t)
        hdr.addStretch(1)
        hdr.addWidget(lbl_v)
        row_box.addLayout(hdr)

        sld = QSlider(Qt.Horizontal)
        sld.setRange(min_v, max_v)
        sld.setValue(default_v)
        sld.setProperty("fmt_fn", fmt_fn)
        row_box.addWidget(sld)
        parent_layout.addLayout(row_box)
        return sld, lbl_v

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Space), self, self.toggle_bypass)
        QShortcut(QKeySequence("B"), self, self.toggle_bypass)
        QShortcut(QKeySequence("D"), self, self.toggle_dsp)
        QShortcut(QKeySequence("M"), self, self._cycle_mode)
        QShortcut(QKeySequence("["), self, lambda: self.sld_xover.setValue(max(6, self.sld_xover.value() - 1)))
        QShortcut(QKeySequence("]"), self, lambda: self.sld_xover.setValue(min(18, self.sld_xover.value() + 1)))
        QShortcut(QKeySequence("+"), self, lambda: self.sld_wet.setValue(min(100, self.sld_wet.value() + 5)))
        QShortcut(QKeySequence("="), self, lambda: self.sld_wet.setValue(min(100, self.sld_wet.value() + 5)))
        QShortcut(QKeySequence("-"), self, lambda: self.sld_wet.setValue(max(0, self.sld_wet.value() - 5)))
        QShortcut(QKeySequence("K"), self, lambda: self.media_ctrl.toggle_play_pause(self._last_media_gen))
        QShortcut(QKeySequence("P"), self, lambda: self.media_ctrl.toggle_play_pause(self._last_media_gen))
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self.media_ctrl.seek_relative(-5.0, self._last_media_gen))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self.media_ctrl.seek_relative(5.0, self._last_media_gen))
        QShortcut(QKeySequence(Qt.Key_Up), self, lambda: self.sld_volume.setValue(min(100, self.sld_volume.value() + 5)))
        QShortcut(QKeySequence(Qt.Key_Down), self, lambda: self.sld_volume.setValue(max(0, self.sld_volume.value() - 5)))

    # ------------------------------------------------------------------ Devices & Config
    def _refresh_devices(self) -> None:
        self.inputs, self.outputs = get_wasapi_devices()

        cur_in = self.cmb_in.currentData()
        cur_out = self.cmb_out.currentData()
        target_in_name = cur_in.name if isinstance(cur_in, AudioDeviceInfo) else self._saved_input_name
        target_out_name = cur_out.name if isinstance(cur_out, AudioDeviceInfo) else self._saved_output_name

        with QSignalBlocker(self.cmb_in):
            self.cmb_in.clear()
            selected_in = -1
            if target_in_name:
                exact = [i for i, d in enumerate(self.inputs) if d.name == target_in_name]
                if len(exact) == 1:
                    selected_in = exact[0]
            else:
                vb_indices = [i for i, d in enumerate(self.inputs) if is_virtual_cable_input(d)]
                if len(vb_indices) == 1:
                    selected_in = vb_indices[0]

            if selected_in < 0:
                placeholder = (
                    f"[MISSING] {target_in_name} (未接続 - 入力を選択)"
                    if target_in_name
                    else "[SELECT INPUT] VB-Cable未検出 - 入力を選択してください"
                )
                self.cmb_in.addItem(placeholder, None)
                offset = 1
            else:
                offset = 0

            for d in self.inputs:
                self.cmb_in.addItem(f"[{d.index}] {d.name} ({d.default_samplerate}Hz)", d)

            self.cmb_in.setCurrentIndex(selected_in + offset if selected_in >= 0 else 0)

        with QSignalBlocker(self.cmb_out):
            self.cmb_out.clear()
            selected_out = -1
            if target_out_name:
                exact = [i for i, d in enumerate(self.outputs) if d.name == target_out_name]
                if len(exact) == 1:
                    selected_out = exact[0]
            else:
                defaults = [i for i, d in enumerate(self.outputs) if d.is_default_output]
                if len(defaults) == 1:
                    selected_out = defaults[0]

            if selected_out < 0:
                placeholder = (
                    f"[MISSING] {target_out_name} (未接続 - 出力を選択)"
                    if target_out_name
                    else "[SELECT OUTPUT] 出力デバイスを選択してください"
                )
                self.cmb_out.addItem(placeholder, None)
                offset = 1
            else:
                offset = 0

            for d in self.outputs:
                self.cmb_out.addItem(f"[{d.index}] {d.name} ({d.default_samplerate}Hz)", d)

            self.cmb_out.setCurrentIndex(selected_out + offset if selected_out >= 0 else 0)

    def _sync_ui_from_config(self) -> None:
        widgets = (
            self.sld_wet,
            self.sld_xover,
            self.sld_exciter,
            self.sld_eq_low,
            self.sld_eq_mid,
            self.sld_eq_air,
            self.sld_width,
            self.sld_volume,
            self.cmb_model,
            self.cmb_preset,
        )
        blockers = [QSignalBlocker(w) for w in widgets]
        try:
            wet_pct = int(round(float(self.cfg["wet_mix"]) * 100))
            xover_khz = int(round(float(self.cfg["crossover_hz"]) / 1000.0))
            exc_pct = int(round(float(self.cfg["exciter"]) * 100))
            eq_low_t = int(round(float(self.cfg["eq_low_db"]) * 10))
            eq_mid_t = int(round(float(self.cfg["eq_mid_db"]) * 10))
            eq_air_t = int(round(float(self.cfg["eq_air_db"]) * 10))
            wid_pct = int(round(float(self.cfg["stereo_width"]) * 100))
            vol_pct = int(round(float(self.cfg["output_volume"]) * 100))

            self.sld_wet.setValue(wet_pct)
            self.sld_xover.setValue(xover_khz)
            self.sld_exciter.setValue(exc_pct)
            self.sld_eq_low.setValue(eq_low_t)
            self.sld_eq_mid.setValue(eq_mid_t)
            self.sld_eq_air.setValue(eq_air_t)
            self.sld_width.setValue(wid_pct)
            self.sld_volume.setValue(vol_pct)

            idx_m = self.cmb_model.findData(self.cfg["model"])
            if idx_m >= 0:
                self.cmb_model.setCurrentIndex(idx_m)
            idx_p = self.cmb_preset.findData(self.cfg["preset"])
            if idx_p >= 0:
                self.cmb_preset.setCurrentIndex(idx_p)
        finally:
            del blockers

        # Sync all visual labels, mode buttons, and DSP state in one pass (no config writes!)
        self.lbl_wet.setText(f"{self.sld_wet.value():3d}%")
        self.lbl_xover.setText(f"{self.sld_xover.value():2d} kHz")
        self.lbl_exciter.setText(f"{self.sld_exciter.value():3d}%")
        self.lbl_eq_low.setText(f"{self.sld_eq_low.value()/10:+4.1f} dB")
        self.lbl_eq_mid.setText(f"{self.sld_eq_mid.value()/10:+4.1f} dB")
        self.lbl_eq_air.setText(f"{self.sld_eq_air.value()/10:+4.1f} dB")
        self.lbl_width.setText(f"{self.sld_width.value():3d}%")

        self.muted = bool(self.cfg.get("muted", False))
        self._update_volume_label()
        self._apply_restore_mode_ui(str(self.cfg["restore_mode"]))
        self.dsp_chain.update(
            enabled=bool(self.cfg["dsp_enabled"]),
            exciter=self.sld_exciter.value() / 100.0,
            eq_low_db=self.sld_eq_low.value() / 10.0,
            eq_mid_db=self.sld_eq_mid.value() / 10.0,
            eq_air_db=self.sld_eq_air.value() / 10.0,
            stereo_width=self.sld_width.value() / 100.0,
        )
        self._update_dsp_toggle_style()
        self._update_bypass_style()
        self._sync_live_snapshot()

    def _sync_live_snapshot(self) -> None:
        with self._live_lock:
            self._live_settings = {
                "restore_mode": str(self.cfg.get("restore_mode", "additive")),
                "crossover_hz": float(self.sld_xover.value() * 1000),
                "wet_mix": self.sld_wet.value() / 100.0,
                "bypass": bool(self.bypass),
                "output_volume": self.sld_volume.value() / 100.0,
                "muted": bool(self.muted),
            }

    def _get_live_settings(self) -> dict:
        with self._live_lock:
            return dict(self._live_settings)

    def _collect_config_dict(
        self,
        committed_engine: Optional[Tuple[str, str, str, str]] = None,
    ) -> dict:
        """Collect config snapshot. Unapplied dropdown edits are NEVER persisted; only launched engine settings commit."""
        if committed_engine is not None:
            in_name, out_name, model_key, preset_key = committed_engine
            if in_name != self._saved_input_name:
                # Never inherit an old non-cable autostart permission onto a different input device
                self.cfg["allow_non_cable_autostart"] = False
            self._saved_input_name = in_name
            self._saved_output_name = out_name
            self._committed_model = model_key
            self._committed_preset = preset_key

        self.cfg.update(
            {
                "model": self._committed_model,
                "preset": self._committed_preset,
                "restore_mode": self.cfg.get("restore_mode", "additive"),
                "crossover_hz": float(self.sld_xover.value() * 1000),
                "wet_mix": self.sld_wet.value() / 100.0,
                "dsp_enabled": self.dsp_chain.params.enabled,
                "exciter": self.sld_exciter.value() / 100.0,
                "eq_low_db": self.sld_eq_low.value() / 10.0,
                "eq_mid_db": self.sld_eq_mid.value() / 10.0,
                "eq_air_db": self.sld_eq_air.value() / 10.0,
                "stereo_width": self.sld_width.value() / 100.0,
                "output_volume": self.sld_volume.value() / 100.0,
                "muted": bool(self.muted),
                # Preserve committed device route (never leak unapplied Mic selections on volume save or mid-load!)
                "input_device_name": self._saved_input_name,
                "output_device_name": self._saved_output_name,
                "allow_non_cable_autostart": bool(self.cfg.get("allow_non_cable_autostart", False)),
            }
        )
        return dict(self.cfg)

    def _schedule_config_save(self) -> None:
        if self._restoring:
            return
        self._collect_config_dict()
        self._config_dirty = True
        self._save_timer.start()

    def _flush_config_save(self) -> None:
        if self._restoring or not self._config_dirty:
            return
        self._save_timer.stop()
        snapshot = self._collect_config_dict()
        self._config_dirty = False
        err = save_config(snapshot)
        if isinstance(err, str) and err:
            self.lbl_telemetry.setText(f"WARN: 設定の保存に失敗しました ({err})")

    def _collect_and_save_config(
        self,
        committed_engine: Optional[Tuple[str, str, str, str]] = None,
    ) -> None:
        if self._restoring:
            return
        self._collect_config_dict(committed_engine=committed_engine)
        self._config_dirty = True
        self._flush_config_save()

    # ------------------------------------------------------------------ Interactive Handlers
    def toggle_bypass(self) -> None:
        self.bypass = not self.bypass
        self._sync_live_snapshot()
        if self.router is not None:
            self.router.bypass = self.bypass
        self._update_bypass_style()

    def _update_bypass_style(self) -> None:
        if self.bypass:
            self.btn_bypass.setObjectName("MainBypassOff")
            self.btn_bypass.setText("[ ○ BYPASS : DRY ORIGINAL   (SPACE) ]")
        else:
            self.btn_bypass.setObjectName("MainBypassOn")
            self.btn_bypass.setText("[ ● AI ENHANCER : ON        (SPACE) ]")
        self.btn_bypass.style().unpolish(self.btn_bypass)
        self.btn_bypass.style().polish(self.btn_bypass)

    def _cycle_mode(self) -> None:
        cur = self.cfg.get("restore_mode", "additive")
        nxt = RESTORE_MODES[(RESTORE_MODES.index(cur) + 1) % len(RESTORE_MODES)]
        self.set_restore_mode(nxt)

    def _apply_restore_mode_ui(self, mode: str) -> None:
        if mode not in RESTORE_MODES:
            mode = "additive"
        self.cfg["restore_mode"] = mode
        for key, btn in self.mode_buttons.items():
            btn.setProperty("active", key == mode)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.sld_xover.setEnabled(mode != "full")

    def set_restore_mode(self, mode: str) -> None:
        self._apply_restore_mode_ui(mode)
        self._sync_live_snapshot()
        if self.processor is not None:
            self.processor.restore_mode = self.cfg["restore_mode"]
        self._schedule_config_save()

    def _on_wet_changed(self, value: int) -> None:
        self.lbl_wet.setText(f"{value:3d}%")
        self._sync_live_snapshot()
        if self.router is not None:
            self.router.wet_mix = value / 100.0
        self._schedule_config_save()

    def _on_xover_changed(self, khz: int) -> None:
        self.lbl_xover.setText(f"{khz:2d} kHz")
        self._sync_live_snapshot()
        if self.processor is not None:
            self.processor.crossover_hz = float(khz * 1000)
        self._schedule_config_save()

    def toggle_mute(self) -> None:
        self.muted = not self.muted
        self._sync_live_snapshot()
        if self.router is not None:
            self.router.muted = self.muted
        self._update_volume_label()
        self._schedule_config_save()

    def _on_volume_changed(self, value: int) -> None:
        if self.muted and value > 0:
            self.muted = False
            if self.router is not None:
                self.router.muted = False
        self._sync_live_snapshot()
        if self.router is not None:
            self.router.output_volume = value / 100.0
        self._update_volume_label()
        self._schedule_config_save()

    def _update_volume_label(self) -> None:
        val = self.sld_volume.value()
        if self.muted or val == 0:
            self.btn_mute.setObjectName("MuteBtnOn")
            self.btn_mute.setText("[MUTE]")
            self.lbl_volume.setText(f"{val:3d}% ( -inf )")
        else:
            self.btn_mute.setObjectName("MuteBtnOff")
            self.btn_mute.setText("[ VOL ]")
            gain = (val / 100.0) ** 2
            db = 20.0 * float(np.log10(gain))
            self.lbl_volume.setText(f"{val:3d}% ({db:+5.1f}dB)")
        self.btn_mute.style().unpolish(self.btn_mute)
        self.btn_mute.style().polish(self.btn_mute)

    def toggle_dsp(self) -> None:
        self.dsp_chain.update(enabled=not self.dsp_chain.params.enabled)
        self._update_dsp_toggle_style()
        self._schedule_config_save()

    def _update_dsp_toggle_style(self) -> None:
        on = self.dsp_chain.params.enabled
        self.btn_dsp_toggle.setObjectName("DspToggleOn" if on else "DspToggleOff")
        self.btn_dsp_toggle.setText("[ ● DSP : ON (D) ]" if on else "[ ○ DSP : OFF (D) ]")
        self.btn_dsp_toggle.style().unpolish(self.btn_dsp_toggle)
        self.btn_dsp_toggle.style().polish(self.btn_dsp_toggle)

    def reset_dsp_flat(self) -> None:
        self.sld_exciter.setValue(0)
        self.sld_eq_low.setValue(0)
        self.sld_eq_mid.setValue(0)
        self.sld_eq_air.setValue(0)
        self.sld_width.setValue(100)

    def _on_dsp_slider_changed(self) -> None:
        exc = self.sld_exciter.value()
        low = self.sld_eq_low.value()
        mid = self.sld_eq_mid.value()
        air = self.sld_eq_air.value()
        wid = self.sld_width.value()

        self.lbl_exciter.setText(f"{exc:3d}%")
        self.lbl_eq_low.setText(f"{low/10:+4.1f} dB")
        self.lbl_eq_mid.setText(f"{mid/10:+4.1f} dB")
        self.lbl_eq_air.setText(f"{air/10:+4.1f} dB")
        self.lbl_width.setText(f"{wid:3d}%")

        self.dsp_chain.update(
            exciter=exc / 100.0,
            eq_low_db=low / 10.0,
            eq_mid_db=mid / 10.0,
            eq_air_db=air / 10.0,
            stereo_width=wid / 100.0,
        )
        self._schedule_config_save()

    # ------------------------------------------------------------------ Engine Lifecycle
    def _on_route_selection_changed(self, *_args) -> None:
        """Cancel pending auto-start if the user manually changes route/model/preset before APPLY."""
        if not self._restoring and hasattr(self, "_auto_start_timer") and self._auto_start_timer.isActive():
            self._auto_start_timer.stop()

    def _try_auto_start(self) -> None:
        if self._closing or self.is_loading:
            return
        if self._config_corrupt:
            self.lbl_telemetry.setText(
                "YRAAE // STANDBY: config.json に不正値が含まれていたため自動起動を保留しました（確認後に START）"
            )
            return
        in_dev = self.cmb_in.currentData()
        out_dev = self.cmb_out.currentData()
        if not isinstance(in_dev, AudioDeviceInfo) or not isinstance(out_dev, AudioDeviceInfo):
            self.lbl_telemetry.setText(
                "YRAAE // STANDBY: 入出力デバイスが未確定のため自動起動を保留しました（デバイス選択後に START）"
            )
            return
        if is_self_loop_route(in_dev, out_dev):
            self.lbl_telemetry.setText(
                "YRAAE // BLOCKED: 仮想ケーブルの自己ループ経路を検出しました（出力に物理DACを選択してください）"
            )
            return
        # Never auto-start a device that was switched in the UI away from the committed saved input
        if self._saved_input_name and in_dev.name != self._saved_input_name:
            self.lbl_telemetry.setText(
                "YRAAE // STANDBY: 入力デバイスが未適用のため自動起動を保留しました（START / APPLY で開始）"
            )
            return
        # Never auto-capture a microphone or non-VB-Cable input without explicit saved permission for that exact device
        if not is_virtual_cable_input(in_dev):
            if not (bool(self.cfg.get("allow_non_cable_autostart", False)) and self._saved_input_name == in_dev.name):
                self.lbl_telemetry.setText(
                    "YRAAE // STANDBY: VB-Cable以外の入力が選択されているため自動起動を保留しました（確認後に START）"
                )
                return
        self.start_engine()

    def start_engine(self) -> None:
        if self.is_loading or self._closing:
            return
        if self.start_worker is not None and self.start_worker.isRunning():
            return
        if self.stop_worker is not None and self.stop_worker.isRunning():
            self._pending_restart = True
            self.lbl_telemetry.setText("Stopping previous engine before restarting...")
            return
        in_dev = self.cmb_in.currentData()
        out_dev = self.cmb_out.currentData()
        if not isinstance(in_dev, AudioDeviceInfo) or not isinstance(out_dev, AudioDeviceInfo):
            QMessageBox.warning(
                self,
                "Audio Device Error",
                "有効な入力・出力デバイスを選択してから START を押してください。",
            )
            return
        if is_self_loop_route(in_dev, out_dev):
            QMessageBox.warning(
                self,
                "Audio Routing Error",
                "仮想ケーブルの出力と入力がループしています。\n出力デバイスには物理DAC／スピーカーを選択してください。",
            )
            return

        if self.router is not None or self.processor is not None:
            self._pending_restart = True
            self.stop_engine_async()
            return

        self._launch_start_worker(in_dev, out_dev)

    def _launch_start_worker(self, in_dev: AudioDeviceInfo, out_dev: AudioDeviceInfo) -> None:
        self._sync_live_snapshot()

        self._start_gen += 1
        gen = self._start_gen
        cancel_ev = threading.Event()
        self._start_cancel = cancel_ev

        self.is_loading = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.lbl_status_dot.setText("◐ LOADING")
        self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
        self.lbl_telemetry.setText("Loading Apollo model & verifying audio devices...")

        worker = EngineStartWorker(
            generation=gen,
            cancel_event=cancel_ev,
            in_dev=in_dev,
            out_dev=out_dev,
            sr=int(self.cfg["sr"]),
            model_key=str(self.cmb_model.currentData() or "official"),
            preset_key=str(self.cmb_preset.currentData() or "quality"),
            get_live_settings=self._get_live_settings,
            dsp_chain=self.dsp_chain,
        )
        worker.started_ok.connect(self._on_engine_started)
        worker.failed.connect(self._on_engine_failed)
        worker.finished.connect(self._on_start_worker_finished)
        self.start_worker = worker
        worker.start()

    def _reclaim_start_worker_resources(self, worker: EngineStartWorker) -> None:
        """Reclaim any unclaimed launched router OR unstopped rollback router from start_worker."""
        unclaimed = worker.claim_handoff()
        if unclaimed is not None:
            _, proc, rtr = unclaimed
            self.processor = proc
            self.router = rtr
        unstopped = worker.claim_unstopped()
        if unstopped is not None:
            _, proc, rtr = unstopped
            self.processor = proc
            self.router = rtr
            self._close_stop_failed = self._closing
            self.btn_start.setEnabled(not self._closing)
            self.btn_stop.setEnabled(True)
            self.lbl_status_dot.setText("◐ STOPPING")
            self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
            self.lbl_telemetry.setText(
                "WARN: 起動キャンセル時のワーカー停止がタイムアウトしました。数秒後に STOP を再試行してください。"
            )

    def _on_start_worker_finished(self) -> None:
        worker = self.start_worker
        if worker is not None and not worker.isRunning():
            if self._closing:
                self._reclaim_start_worker_resources(worker)
                self.start_worker = None
                self._continue_deferred_close()
                return
            # Even when not closing, reclaim any router whose rollback stop timed out
            unstopped = worker.claim_unstopped()
            if unstopped is not None:
                _, proc, rtr = unstopped
                self.is_loading = False
                self.processor = proc
                self.router = rtr
                self.btn_start.setEnabled(True)
                self.btn_stop.setEnabled(True)
                self.lbl_status_dot.setText("◐ STOPPING")
                self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
                self.lbl_telemetry.setText(
                    "WARN: 起動ロールバックのワーカー停止がタイムアウトしました。数秒後に STOP を再試行してください。"
                )
            self.start_worker = None

    def stop_engine_async(self, error_msg: Optional[str] = None) -> None:
        """Non-blocking stop invoked by Stop button, restart, runtime error, or closeEvent."""
        if self.stop_worker is not None and self.stop_worker.isRunning():
            if error_msg:
                self._pending_error_msg = error_msg
            return
        if self.router is None and self.processor is None:
            if error_msg:
                self._on_engine_failed(self._start_gen, error_msg)
            return

        self._pending_error_msg = error_msg
        self._last_stop_outcome = None
        router = self.router
        processor = self.processor
        self.router = None
        self.processor = None

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.lbl_status_dot.setText("◐ STOPPING")
        self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
        self.lbl_telemetry.setText("Stopping audio streams & releasing GPU memory...")
        self.spectrum.clear_trace()
        self.meter_in.set_levels(-99.0, -99.0)
        self.meter_out.set_levels(-99.0, -99.0)

        worker = EngineStopWorker(router, processor)
        worker.stopped.connect(self._on_engine_stopped)
        worker.finished.connect(self._on_stop_worker_finished)
        self.stop_worker = worker
        worker.start()

    def _apply_stop_result(self, res: Optional[Tuple[bool, object, object, str]]) -> None:
        """Record stop outcome once (safe to call from stopped slot, finished slot, or closeEvent)."""
        if res is None:
            return
        success, router, processor, stop_err = res
        self._last_stop_outcome = (success, stop_err)
        if not success:
            self.router = router
            self.processor = processor
            self._pending_restart = False
            self._close_stop_failed = self._closing
            self.btn_start.setEnabled(not self._closing)
            self.btn_stop.setEnabled(True)
            self.lbl_status_dot.setText("◐ STOPPING")
            self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
            detail = f" ({stop_err})" if stop_err else ""
            self.lbl_telemetry.setText(
                f"WARN: 推論ワーカーの停止完了を待機中です{detail}。数秒後に再試行してください。"
            )
            logger.warning("Engine stop did not complete cleanly: %s", stop_err or "timeout")
        else:
            self._close_stop_failed = False

    def _on_engine_stopped(self, success: bool, router, processor, stop_err: str) -> None:
        worker = self.stop_worker
        claimed = worker.claim_result() if worker is not None else (success, router, processor, stop_err)
        self._apply_stop_result(claimed)

    def _on_stop_worker_finished(self) -> None:
        """Single authoritative completion point after EngineStopWorker.run() has returned."""
        worker = self.stop_worker
        if worker is not None:
            self._apply_stop_result(worker.claim_result())
            if not worker.isRunning():
                self.stop_worker = None

        outcome = self._last_stop_outcome
        self._last_stop_outcome = None
        if outcome is None:
            if self._closing:
                self._continue_deferred_close()
            return

        success, stop_err = outcome
        if not success:
            # Ownership already restored to self.router/self.processor; ALWAYS ensure STOP retry stays enabled
            # even if closeEvent ran in the post-emit gap before QThread.run returned!
            self._close_stop_failed = self._closing
            self.btn_start.setEnabled(not self._closing)
            self.btn_stop.setEnabled(True)
            self.lbl_status_dot.setText("◐ STOPPING")
            self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
            detail = f" ({stop_err})" if stop_err else ""
            self.lbl_telemetry.setText(
                f"WARN: 推論ワーカーの停止完了を待機中です{detail}。数秒後に再試行してください。"
            )
            return

        err_msg = self._pending_error_msg or (f"Stop warning: {stop_err}" if stop_err else None)
        self._pending_error_msg = None
        want_restart = self._pending_restart
        self._pending_restart = False

        if self._closing:
            self._continue_deferred_close()
            return

        if err_msg:
            self._on_engine_failed(self._start_gen, err_msg)
            return

        if want_restart:
            self.start_engine()
            return

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status_dot.setText("○ STOPPED")
        self.lbl_status_dot.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: bold;")
        self.lbl_telemetry.setText(
            "YRAAE // STOPPED  |  PROC: --ms (RTF --)  |  BUF: 0.00s  |  VRAM: --MB  |  XRUN: 0"
        )

    def _on_engine_started(self, gen: int, processor, router, load_sec: float) -> None:
        worker = self.start_worker
        claimed = worker.claim_handoff() if worker is not None else (gen, processor, router)
        if claimed is None:
            # Already reclaimed by closeEvent
            return
        _, processor, router = claimed

        if self._closing or gen != self._start_gen:
            # Stale or canceled startup: immediately clean up owned resources
            stopped = router.stop()
            if stopped:
                try:
                    processor.unload()
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to unload stale processor")
            else:
                self.router = router
                self.processor = processor
                self._close_stop_failed = self._closing
            return

        self.is_loading = False
        self.processor = processor
        self.router = router
        # Commit ONLY the exact route/model/preset that actually started (never unapplied combobox edits!)
        self._collect_and_save_config(
            committed_engine=(
                router.input_device.name,
                router.output_device.name,
                str(processor.checkpoint),
                str(processor.preset.name),
            )
        )

        # Re-apply latest live UI controls in case user changed them right as startup finished
        snap = self._get_live_settings()
        self.processor.restore_mode = snap["restore_mode"]
        self.processor.crossover_hz = snap["crossover_hz"]
        self.router.bypass = snap["bypass"]
        self.router.wet_mix = snap["wet_mix"]
        self.router.output_volume = snap["output_volume"]
        self.router.muted = snap["muted"]

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.lbl_status_dot.setText("● LIVE")
        self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_GREEN}; font-weight: bold;")

    def _on_engine_failed(self, gen: int, err_msg: str) -> None:
        if self._closing or gen != self._start_gen:
            return
        logger.error("Engine error (gen=%s): %s", gen, err_msg)
        self.is_loading = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status_dot.setText("✕ ERROR")
        self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_RED}; font-weight: bold;")
        self.lbl_telemetry.setText(f"ERROR: {err_msg}")

    def stop_engine(self) -> bool:
        """Stop active router & unload model safely. Returns False if worker is still alive."""
        if self.router is not None:
            stopped = self.router.stop()
            if not stopped:
                self.lbl_status_dot.setText("◐ STOPPING")
                self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
                return False
            self.router = None
        if self.processor is not None:
            self.processor.unload()
            self.processor = None
        self.btn_stop.setEnabled(False)
        if not self.is_loading and not self._closing:
            self.lbl_status_dot.setText("○ STOPPED")
            self.lbl_status_dot.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: bold;")
            self.lbl_telemetry.setText(
                "YRAAE // STOPPED  |  PROC: --ms (RTF --)  |  BUF: 0.00s  |  VRAM: --MB  |  XRUN: 0"
            )
        self.spectrum.clear_trace()
        self.meter_in.set_levels(-99.0, -99.0)
        self.meter_out.set_levels(-99.0, -99.0)
        return True

    # ------------------------------------------------------------------ Media Transport Handlers
    def _on_seek_slider_moved(self, val: int) -> None:
        if self.sld_seek.is_dragging and self.sld_seek.drag_duration_sec > 0.0:
            preview_sec = (val / max(1, self.sld_seek.maximum())) * self.sld_seek.drag_duration_sec
            self.lbl_media_pos.setText(_fmt_time(preview_sec))

    def _on_seek_requested(self, target_sec: float) -> None:
        if self.media_ctrl.seek_seconds(target_sec, expected_gen=self.sld_seek.drag_session_gen):
            self.lbl_media_pos.setText(_fmt_time(target_sec))

    def _set_media_track_style(self, key: str, css: str) -> None:
        if self._last_media_style_key != key:
            self._last_media_style_key = key
            self.lbl_media_track.setStyleSheet(css)

    def _update_media_bar(self, st: MediaState) -> None:
        self._last_media_gen = st.session_gen
        self.sld_seek.current_session_gen = st.session_gen
        if self.sld_seek.is_dragging and st.session_gen != self.sld_seek.drag_session_gen:
            # Session switched while user was dragging seek slider: cancel drag so release won't seek new app
            self.sld_seek.cancel_drag()

        if not st.connected:
            self.lbl_media_hdr.setText("== [ MEDIA // SMTC ] ==")
            self.lbl_media_track.setText("○ NO ACTIVE MEDIA  (YouTube等を再生すると自動連携)")
            self.lbl_media_track.setToolTip(f"SMTC: {st.error}" if st.error else "")
            self._set_media_track_style("disconnected", f"color: {TEXT_MUTED}; background: transparent;")
            self.btn_play_pause.setText("[ ▶ PLAY ]")
            self.sld_seek.duration_sec = 0.0
            if not self.sld_seek.is_dragging:
                self.sld_seek.setValue(0)
                self.lbl_media_pos.setText("00:00")
            self.lbl_media_dur.setText("00:00")
            for b in (self.btn_prev, self.btn_rew, self.btn_play_pause, self.btn_fwd, self.btn_next):
                b.setEnabled(False)
            self.sld_seek.setEnabled(False)
            return

        src_tag = format_media_source_label(st.app_id)
        self.lbl_media_hdr.setText(f"== [ MEDIA // {src_tag} ] ==")

        icon = "▶" if st.is_playing else "❚❚"
        col = ACCENT_GREEN if st.is_playing else ACCENT_AMBER
        label = st.title if st.title else "(Untitled Media)"
        if st.artist:
            label = f"{label}  —  {st.artist}"
        if abs(st.playback_rate - 1.0) >= 0.02:
            label = f"{label}  [{st.playback_rate:.2g}x]"
        self.lbl_media_track.setText(f"{icon} {label}")
        self.lbl_media_track.setToolTip(f"SMTC warning: {st.error}" if st.error else "再生元アプリの表示位置（AI処理遅延あり）")
        self._set_media_track_style(
            "playing" if st.is_playing else "paused",
            f"color: {col}; font-weight: bold; background: transparent;",
        )
        self.btn_play_pause.setText("[ ❚❚ PAUSE ]" if st.is_playing else "[ ▶ PLAY ]")

        self.btn_play_pause.setEnabled(bool(st.can_play_pause))
        self.btn_prev.setEnabled(bool(st.can_prev))
        self.btn_next.setEnabled(bool(st.can_next))
        has_dur = st.duration_sec > 0.0
        can_seek_now = bool(st.can_seek) and has_dur
        self.btn_rew.setEnabled(can_seek_now)
        self.btn_fwd.setEnabled(can_seek_now)
        self.sld_seek.setEnabled(can_seek_now)
        self.sld_seek.duration_sec = st.duration_sec

        pos = st.interpolated_position()
        self.lbl_media_dur.setText(_fmt_time(st.duration_sec))
        if not self.sld_seek.is_dragging:
            self.lbl_media_pos.setText(_fmt_time(pos))
            if has_dur:
                slider_val = int(round((pos / st.duration_sec) * self.sld_seek.maximum()))
                self.sld_seek.blockSignals(True)
                self.sld_seek.setValue(int(np.clip(slider_val, 0, self.sld_seek.maximum())))
                self.sld_seek.blockSignals(False)

    # ------------------------------------------------------------------ 30fps Live Telemetry
    def _on_ui_tick(self) -> None:
        self._update_media_bar(self.media_ctrl.get_state())

        if self.router is None or self.processor is None:
            return

        if self.router.worker_error is not None:
            err = f"Worker: {type(self.router.worker_error).__name__}: {self.router.worker_error}"
            logger.error(err)
            self.stop_engine_async(error_msg=err)
            return

        if self.router.callback_error is not None:
            err = f"Audio Callback: {type(self.router.callback_error).__name__}: {self.router.callback_error}"
            logger.error(err)
            self.stop_engine_async(error_msg=err)
            return

        if self.router.stream_unexpected_stop:
            logger.error("Audio stream stopped unexpectedly")
            self.stop_engine_async(error_msg="オーディオストリームが予期せず停止しました（DAC切断等）")
            return

        st = self.processor.stats
        mode_tag = "BYPASS" if self.router.bypass else f"AI ON {int(round(self.router.wet_mix * 100)):3d}%"
        rm = self.processor.restore_mode
        if rm == "additive":
            rm_tag = f"ADD {int(self.processor.crossover_hz/1000):2d}k"
        elif rm == "crossover":
            rm_tag = f"XOV {int(self.processor.crossover_hz/1000):2d}k"
        else:
            rm_tag = "FULL   "

        dsp_tag = "DSP:ON " if self.dsp_chain.params.enabled else "DSP:OFF"
        dev_tag = "CUDA" if self.processor.device.type == "cuda" else "CPU "
        proc_txt = "IDLE(無音)" if st.is_silent else f"{st.avg_infer_ms:4.0f}ms (RTF {st.last_rtf:.2f})"
        total_xrun = (
            self.router.out_ring.underrun_count
            + self.router.host_input_overflows
            + self.router.host_output_underflows
            + self.router.in_ring.overflow_count
            + self.router.drift_trims
        )
        self.lbl_telemetry.setText(
            f"[{mode_tag:<10}] [{rm_tag}] [{dsp_tag}] [{dev_tag}] "
            f"PROC:{proc_txt:<18} | BUF:{self.router.buffered_output_sec:4.2f}s | "
            f"VRAM:{st.peak_vram_mb:4.0f}MB | XRUN:{total_xrun}"
        )

        in_lr, out_lr, dry_buf, mix_buf = self.router.get_ui_telemetry_snapshot()
        self.meter_in.set_levels(*in_lr)
        self.meter_out.set_levels(*out_lr)

        self.spectrum.update_samples(
            dry=dry_buf,
            wet=mix_buf,
            crossover_hz=self.processor.crossover_hz,
            show_crossover=(rm != "full"),
            bypass=self.router.bypass,
        )

    def _continue_deferred_close(self) -> None:
        if not self._closing:
            return
        start_busy = self.start_worker is not None and self.start_worker.isRunning()
        stop_busy = self.stop_worker is not None and self.stop_worker.isRunning()
        if start_busy or stop_busy:
            return
        if self._close_stop_failed:
            # Keep window open so user sees the stuck-worker warning instead of leaking live threads
            return
        if self.router is not None or self.processor is not None:
            self.stop_engine_async()
            return
        self._deferred_close_ready = True
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        self._pending_restart = False
        self._auto_start_timer.stop()
        self.ui_timer.stop()
        self._flush_config_save()

        # Reclaim any launched router or timed-out rollback router from start_worker
        if self.start_worker is not None:
            self._reclaim_start_worker_resources(self.start_worker)

        # Claim any queued stop result (e.g. stop timeout posted before Qt delivered stopped slot!)
        if self.stop_worker is not None:
            self._apply_stop_result(self.stop_worker.claim_result())

        start_busy = self.start_worker is not None and self.start_worker.isRunning()
        stop_busy = self.stop_worker is not None and self.stop_worker.isRunning()
        if start_busy or stop_busy:
            if self._start_cancel is not None:
                self._start_cancel.set()
            self._start_gen += 1
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.lbl_status_dot.setText("◐ CLOSING")
            self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
            self.lbl_telemetry.setText("Waiting for background worker to finish cleanly before exit...")
            event.ignore()
            return

        if self._close_stop_failed:
            # If the stuck worker has since exited, reclaim & finish shutdown cleanly;
            # otherwise keep window visible with STOP retry enabled.
            if self.router is not None and not self.router.is_worker_alive:
                self._close_stop_failed = False
                self.stop_engine()
                if not self.media_ctrl.stop():
                    logger.warning("SMTC worker thread did not exit within close timeout; keeping reference.")
                self._deferred_close_ready = True
                super().closeEvent(event)
                return
            self.btn_stop.setEnabled(True)
            self.lbl_status_dot.setText("◐ STOPPING")
            self.lbl_status_dot.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: bold;")
            event.ignore()
            return

        # Unified async shutdown for any active router/processor (never accept close while GPU worker is alive!)
        if self.router is not None or self.processor is not None:
            self._close_stop_failed = False
            self.stop_engine_async()
            event.ignore()
            return

        if not self.media_ctrl.stop():
            logger.warning("SMTC worker thread did not exit within close timeout; keeping reference.")

        super().closeEvent(event)


def run_gui_app(auto_start: bool = True) -> int:
    # Bind explicit AppUserModelID so Windows Taskbar uses our custom icon & supports pinning
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YRAAE.RealtimeAudioConsole.1")
    except Exception:  # noqa: BLE001
        pass

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(TERMINAL_QSS)

    icon_path = PROJECT_ROOT / "assets" / "yraae.ico"
    if not icon_path.is_file():
        icon_path = PROJECT_ROOT / "assets" / "apollo_sr.ico"
    if icon_path.is_file():
        app_icon = QIcon(str(icon_path))
        app.setWindowIcon(app_icon)
    else:
        app_icon = None

    win = ApolloConsoleWindow(auto_start=auto_start)
    if app_icon is not None:
        win.setWindowIcon(app_icon)
    win.show()
    return app.exec()
