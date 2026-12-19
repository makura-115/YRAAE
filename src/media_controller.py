"""Windows 11 SMTC (WinRT) media controller for YouTube playback bar & seek control."""

from __future__ import annotations

import asyncio
import datetime as dt
import threading
import time
from dataclasses import dataclass
from typing import Optional

try:
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as MediaManager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
    )

    WINRT_AVAILABLE = True
except Exception:  # noqa: BLE001
    WINRT_AVAILABLE = False

BROWSER_HINTS = ("chrome", "msedge", "edge", "firefox", "brave", "vivaldi", "opera", "arc", "waterfox")


def _timespan_to_seconds(val) -> float:
    """Convert WinRT TimeSpan (datetime.timedelta or .duration in 100ns ticks) to seconds."""
    if val is None:
        return 0.0
    if isinstance(val, dt.timedelta):
        return max(0.0, val.total_seconds())
    if hasattr(val, "duration"):
        return max(0.0, float(val.duration) / 10_000_000.0)
    try:
        return max(0.0, float(val) / 10_000_000.0)
    except Exception:  # noqa: BLE001
        return 0.0


@dataclass
class MediaState:
    connected: bool = False
    app_id: str = ""
    title: str = ""
    artist: str = ""
    is_playing: bool = False
    position_sec: float = 0.0
    duration_sec: float = 0.0
    can_seek: bool = False
    can_play_pause: bool = False
    can_prev: bool = False
    can_next: bool = False
    anchor_mono: float = 0.0
    error: str = ""

    def interpolated_position(self) -> float:
        if not self.connected:
            return 0.0
        pos = self.position_sec
        if self.is_playing and self.anchor_mono > 0.0:
            pos += max(0.0, time.monotonic() - self.anchor_mono)
        if self.duration_sec > 0.0:
            return min(pos, self.duration_sec)
        return max(0.0, pos)


class WindowsMediaController:
    """Background-threaded WinRT SMTC bridge for reading & controlling YouTube playback."""

    def __init__(self, poll_interval_sec: float = 0.4) -> None:
        self.poll_interval_sec = float(poll_interval_sec)
        self._lock = threading.Lock()
        self._state = MediaState()
        self._stop_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._manager = None

        # Track anchor to interpolate smoothly between sparse browser timeline updates
        self._last_raw_pos: float = -1.0
        self._last_title: str = ""
        self._last_playing: bool = False
        self._last_anchor_mono: float = 0.0
        self._pending_seek_until: float = 0.0

    def start(self) -> None:
        if not WINRT_AVAILABLE or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_thread, name="SMTCWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(lambda: None)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> MediaState:
        with self._lock:
            return MediaState(**self._state.__dict__)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._poll_loop())
        finally:
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass
            self._loop = None

    def _pick_session(self):
        if self._manager is None:
            return None
        sessions = list(self._manager.get_sessions())
        if not sessions:
            return None

        def _is_browser(sess) -> bool:
            aid = (sess.source_app_user_model_id or "").lower()
            return any(h in aid for h in BROWSER_HINTS)

        def _is_playing(sess) -> bool:
            try:
                return sess.get_playback_info().playback_status == PlaybackStatus.PLAYING
            except Exception:  # noqa: BLE001
                return False

        # Priority: 1. Playing browser (YouTube), 2. Any browser, 3. Current system session, 4. First session
        for s in sessions:
            if _is_browser(s) and _is_playing(s):
                return s
        for s in sessions:
            if _is_browser(s):
                return s
        cur = self._manager.get_current_session()
        if cur is not None:
            return cur
        return sessions[0]

    async def _poll_loop(self) -> None:
        try:
            self._manager = await MediaManager.request_async()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._state = MediaState(connected=False, error=str(exc))
            return

        while not self._stop_event.is_set():
            try:
                await self._refresh_once()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._state.error = str(exc)
            await asyncio.sleep(self.poll_interval_sec)

    async def _refresh_once(self) -> None:
        sess = self._pick_session()
        if sess is None:
            with self._lock:
                self._state = MediaState(connected=False)
            return

        app_id = sess.source_app_user_model_id or ""
        info = await sess.try_get_media_properties_async()
        pb = sess.get_playback_info()
        tl = sess.get_timeline_properties()

        title = (getattr(info, "title", "") or "").strip() if info else ""
        artist = (getattr(info, "artist", "") or "").strip() if info else ""
        is_playing = bool(pb and pb.playback_status == PlaybackStatus.PLAYING)

        raw_pos = _timespan_to_seconds(tl.position) if tl else 0.0
        end_sec = _timespan_to_seconds(tl.end_time) if tl else 0.0

        now_mono = time.monotonic()

        # If timeline provides a valid UTC last_updated_time, use it to compute accurate live position;
        # otherwise fall back to tracking position transitions cleanly.
        computed_pos = raw_pos
        anchor = now_mono
        used_utc = False
        if tl is not None and getattr(tl, "last_updated_time", None) is not None:
            lut = tl.last_updated_time
            if isinstance(lut, dt.datetime) and lut.year >= 2000:
                if lut.tzinfo is None:
                    lut = lut.replace(tzinfo=dt.timezone.utc)
                now_utc = dt.datetime.now(dt.timezone.utc)
                delta = (now_utc - lut).total_seconds()
                if -2.0 <= delta <= 36000.0:
                    if is_playing:
                        computed_pos = max(0.0, raw_pos + max(0.0, delta))
                    else:
                        computed_pos = max(0.0, raw_pos)
                    used_utc = True

        if not used_utc:
            if (
                abs(raw_pos - self._last_raw_pos) > 0.01
                or title != self._last_title
                or is_playing != self._last_playing
            ):
                self._last_raw_pos = raw_pos
                self._last_title = title
                self._last_playing = is_playing
                self._last_anchor_mono = now_mono
            computed_pos = self._last_raw_pos
            anchor = self._last_anchor_mono

        if end_sec > 0.0:
            computed_pos = min(computed_pos, end_sec)

        controls = pb.controls if pb else None
        can_seek = bool(getattr(controls, "is_playback_position_enabled", False)) if controls else False
        can_pp = bool(getattr(controls, "is_play_pause_toggle_enabled", True)) if controls else True
        can_prev = bool(getattr(controls, "is_previous_enabled", False)) if controls else False
        can_next = bool(getattr(controls, "is_next_enabled", False)) if controls else False

        # Avoid overwriting optimistic seek position for ~0.8s while browser catches up
        if now_mono < self._pending_seek_until:
            with self._lock:
                computed_pos = self._state.interpolated_position()
                anchor = now_mono

        with self._lock:
            self._state = MediaState(
                connected=True,
                app_id=app_id,
                title=title,
                artist=artist,
                is_playing=is_playing,
                position_sec=computed_pos,
                duration_sec=end_sec,
                can_seek=can_seek,
                can_play_pause=can_pp,
                can_prev=can_prev,
                can_next=can_next,
                anchor_mono=anchor,
                error="",
            )

    def _dispatch(self, coro) -> None:
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, self._loop)

    def toggle_play_pause(self) -> None:
        async def _act():
            sess = self._pick_session()
            if sess is not None:
                await sess.try_toggle_play_pause_async()
                await asyncio.sleep(0.1)
                await self._refresh_once()

        self._dispatch(_act())

    def skip_previous(self) -> None:
        async def _act():
            sess = self._pick_session()
            if sess is not None:
                await sess.try_skip_previous_async()
                await asyncio.sleep(0.2)
                await self._refresh_once()

        self._dispatch(_act())

    def skip_next(self) -> None:
        async def _act():
            sess = self._pick_session()
            if sess is not None:
                await sess.try_skip_next_async()
                await asyncio.sleep(0.2)
                await self._refresh_once()

        self._dispatch(_act())

    def seek_seconds(self, target_sec: float) -> None:
        target_sec = max(0.0, float(target_sec))
        with self._lock:
            if self._state.duration_sec > 0:
                target_sec = min(target_sec, self._state.duration_sec)
            self._state.position_sec = target_sec
            self._state.anchor_mono = time.monotonic()
            self._pending_seek_until = time.monotonic() + 0.8

        ticks = int(round(target_sec * 10_000_000))

        async def _act():
            sess = self._pick_session()
            if sess is not None:
                await sess.try_change_playback_position_async(ticks)
                await asyncio.sleep(0.15)
                self._pending_seek_until = 0.0
                await self._refresh_once()

        self._dispatch(_act())

    def seek_relative(self, delta_sec: float) -> None:
        cur = self.get_state().interpolated_position()
        self.seek_seconds(cur + delta_sec)


if __name__ == "__main__":
    ctrl = WindowsMediaController(poll_interval_sec=0.3)
    ctrl.start()
    time.sleep(1.0)
    st = ctrl.get_state()
    print("SMTC State:", st)
    print("Interpolated pos:", round(st.interpolated_position(), 2), "/", round(st.duration_sec, 2))
    ctrl.stop()
