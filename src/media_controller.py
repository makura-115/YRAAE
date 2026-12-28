"""Windows 11 SMTC (WinRT) media controller for playback bar & seek control."""

from __future__ import annotations

import asyncio
import datetime as dt
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Coroutine, Optional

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


def format_media_source_label(app_id: str) -> str:
    """Convert a Windows AUMID / exe name into a concise uppercase console tag."""
    if not app_id:
        return "SMTC"
    low = app_id.lower()
    for hint, label in (
        ("chrome", "CHROME"),
        ("msedge", "EDGE"),
        ("edge", "EDGE"),
        ("firefox", "FIREFOX"),
        ("brave", "BRAVE"),
        ("vivaldi", "VIVALDI"),
        ("opera", "OPERA"),
        ("waterfox", "WATERFOX"),
        ("arc", "ARC"),
        ("spotify", "SPOTIFY"),
        ("applemusic", "APPLE MUSIC"),
        ("itunes", "ITUNES"),
        ("foobar", "FOOBAR2000"),
        ("vlc", "VLC"),
        ("musicbee", "MUSICBEE"),
        ("zune", "MEDIA PLAYER"),
    ):
        if hint in low:
            return label
    base = app_id.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
    base = base.split("!")[0].split("_")[0]
    if base.lower().endswith(".exe"):
        base = base[:-4]
    cleaned = "".join(ch for ch in base if ch.isalnum() or ch in (" ", "-", ".")).strip()
    return (cleaned[:14] or "SMTC").upper()


@dataclass
class MediaState:
    connected: bool = False
    session_gen: int = 0
    app_id: str = ""
    title: str = ""
    artist: str = ""
    is_playing: bool = False
    playback_rate: float = 1.0
    position_sec: float = 0.0
    duration_sec: float = 0.0
    min_seek_sec: float = 0.0
    max_seek_sec: float = 0.0
    can_seek: bool = False
    can_play_pause: bool = False
    can_prev: bool = False
    can_next: bool = False
    anchor_mono: float = 0.0
    error: str = ""

    def interpolated_position(self, now_mono: Optional[float] = None) -> float:
        if not self.connected:
            return 0.0
        pos = self.position_sec
        if self.is_playing and self.anchor_mono > 0.0:
            now = time.monotonic() if now_mono is None else float(now_mono)
            rate = self.playback_rate if (math.isfinite(self.playback_rate) and self.playback_rate > 0.0) else 1.0
            pos += max(0.0, now - self.anchor_mono) * rate
        if self.duration_sec > 0.0:
            return min(max(0.0, pos), self.duration_sec)
        return max(0.0, pos)


class WindowsMediaController:
    """Background-threaded WinRT SMTC bridge for reading & controlling media playback."""

    def __init__(self, poll_interval_sec: float = 0.4) -> None:
        self.poll_interval_sec = float(poll_interval_sec)
        self._lock = threading.Lock()
        self._loop_lock = threading.Lock()
        self._state = MediaState()
        self._stop_event = threading.Event()
        self._closing: bool = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake_event: Optional[asyncio.Event] = None
        self._thread: Optional[threading.Thread] = None
        self._manager = None

        # Session tracking (generation increments whenever the bound session object or app changes)
        self._active_session = None
        self._active_app_id: str = ""
        self._session_gen: int = 0

        # Refresh ordering guard (prevents out-of-order await completion from reviving stale state)
        self._refresh_seq: int = 0
        self._latest_applied_refresh_seq: int = 0

        # Anchor & optimistic seek serialization
        self._last_raw_pos: float = -1.0
        self._last_title: str = ""
        self._last_playing: bool = False
        self._last_rate: float = 1.0
        self._last_anchor_mono: float = 0.0
        self._pending_seek_until: float = 0.0
        self._seek_seq: int = 0
        self._last_command_error: str = ""

    @staticmethod
    def _sessions_equal(a, b) -> bool:
        if a is b:
            return True
        if a is None or b is None:
            return False
        try:
            return bool(a == b)
        except Exception:  # noqa: BLE001
            return False

    def start(self) -> None:
        if not WINRT_AVAILABLE:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._closing = False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_thread, name="SMTCWorker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop SMTC worker cleanly, canceling all pending tasks (including WinRT waits)."""
        with self._loop_lock:
            self._closing = True
            self._stop_event.set()
            loop = self._loop
            wake = self._wake_event
            if loop is not None and not loop.is_closed() and loop.is_running():
                if wake is not None:
                    try:
                        loop.call_soon_threadsafe(wake.set)
                    except RuntimeError:
                        pass
                try:
                    loop.call_soon_threadsafe(self._cancel_all_tasks_on_loop, loop)
                except RuntimeError:
                    pass

        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                # Keep thread reference while still alive so caller can retry stop safely
                return False
            self._thread = None
        return True

    def _cancel_all_tasks_on_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        for task in asyncio.all_tasks(loop):
            task.cancel()

    def get_state(self) -> MediaState:
        with self._lock:
            return MediaState(**self._state.__dict__)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        wake = asyncio.Event()
        with self._loop_lock:
            self._loop = loop
            self._wake_event = wake
        try:
            try:
                loop.run_until_complete(self._poll_loop(wake))
            except asyncio.CancelledError:
                pass
            # Cancel & drain any remaining tasks before closing the event loop
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        finally:
            self._active_session = None
            self._manager = None
            with self._loop_lock:
                self._wake_event = None
                self._loop = None
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    def _pick_session(self):
        if self._manager is None:
            return None
        sessions = list(self._manager.get_sessions())
        if not sessions:
            return None

        def _is_browser(sess) -> bool:
            aid = (getattr(sess, "source_app_user_model_id", "") or "").lower()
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

    async def _sleep_interruptible(self, seconds: float, wake: asyncio.Event) -> None:
        if self._stop_event.is_set():
            return
        try:
            await asyncio.wait_for(wake.wait(), timeout=max(0.01, seconds))
        except asyncio.TimeoutError:
            pass
        finally:
            wake.clear()

    async def _poll_loop(self, wake: asyncio.Event) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            if self._manager is None:
                try:
                    self._manager = await asyncio.wait_for(MediaManager.request_async(), timeout=4.0)
                    backoff = 1.0
                except asyncio.CancelledError:
                    break
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._state = MediaState(connected=False, session_gen=self._session_gen, error=str(exc))
                    await self._sleep_interruptible(backoff, wake)
                    backoff = min(backoff * 2.0, 15.0)
                    continue

            try:
                await asyncio.wait_for(self._refresh_once(), timeout=3.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._state.error = str(exc)
            await self._sleep_interruptible(self.poll_interval_sec, wake)

    async def _refresh_once(self) -> None:
        self._refresh_seq += 1
        my_seq = self._refresh_seq

        sess = self._pick_session()
        if sess is None:
            if self._active_session is not None or self._active_app_id:
                self._session_gen += 1
            self._active_session = None
            self._active_app_id = ""
            with self._lock:
                if my_seq >= self._latest_applied_refresh_seq:
                    self._latest_applied_refresh_seq = my_seq
                    self._pending_seek_until = 0.0
                    self._state = MediaState(connected=False, session_gen=self._session_gen)
            return

        app_id = getattr(sess, "source_app_user_model_id", "") or ""
        # Detect BOTH app change AND distinct session object within the same browser/app
        if (
            self._active_session is None
            or app_id != self._active_app_id
            or not self._sessions_equal(sess, self._active_session)
        ):
            self._session_gen += 1
            self._active_app_id = app_id
            with self._lock:
                self._pending_seek_until = 0.0
        self._active_session = sess
        cur_gen = self._session_gen

        info = await sess.try_get_media_properties_async()

        # Re-validate after await: discard stale refresh if a newer refresh or session change occurred
        if my_seq < self._latest_applied_refresh_seq or cur_gen != self._session_gen:
            return

        pb = sess.get_playback_info()
        tl = sess.get_timeline_properties()

        title = (getattr(info, "title", "") or "").strip() if info else ""
        artist = (getattr(info, "artist", "") or "").strip() if info else ""
        is_playing = bool(pb and pb.playback_status == PlaybackStatus.PLAYING)

        raw_rate = getattr(pb, "playback_rate", None) if pb else None
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(raw_rate):
            playback_rate = float(raw_rate) if (0.05 <= float(raw_rate) <= 16.0) else 1.0
        else:
            playback_rate = 1.0

        raw_pos = _timespan_to_seconds(getattr(tl, "position", None)) if tl else 0.0
        end_sec = _timespan_to_seconds(getattr(tl, "end_time", None)) if tl else 0.0
        min_seek = _timespan_to_seconds(getattr(tl, "min_seek_time", None)) if tl else 0.0
        max_seek = _timespan_to_seconds(getattr(tl, "max_seek_time", None)) if tl else 0.0
        if max_seek <= min_seek and end_sec > 0.0:
            min_seek = 0.0
            max_seek = end_sec

        now_mono = time.monotonic()

        # If timeline provides a valid UTC last_updated_time, compute live position scaled by playback_rate;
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
                        computed_pos = max(0.0, raw_pos + max(0.0, delta) * playback_rate)
                    else:
                        computed_pos = max(0.0, raw_pos)
                    used_utc = True

        if not used_utc:
            if (
                abs(raw_pos - self._last_raw_pos) > 0.01
                or title != self._last_title
                or is_playing != self._last_playing
                or abs(playback_rate - self._last_rate) > 1e-3
            ):
                self._last_raw_pos = raw_pos
                self._last_title = title
                self._last_playing = is_playing
                self._last_rate = playback_rate
                self._last_anchor_mono = now_mono
            computed_pos = self._last_raw_pos
            anchor = self._last_anchor_mono

        if end_sec > 0.0:
            computed_pos = min(max(0.0, computed_pos), end_sec)

        controls = getattr(pb, "controls", None) if pb else None
        can_seek = bool(getattr(controls, "is_playback_position_enabled", False)) if controls else False
        can_pp = bool(getattr(controls, "is_play_pause_toggle_enabled", False)) if controls else False
        can_prev = bool(getattr(controls, "is_previous_enabled", False)) if controls else False
        can_next = bool(getattr(controls, "is_next_enabled", False)) if controls else False

        with self._lock:
            if my_seq < self._latest_applied_refresh_seq or cur_gen != self._session_gen:
                return
            self._latest_applied_refresh_seq = my_seq

            # Avoid overwriting optimistic seek position briefly while browser catches up
            if now_mono < self._pending_seek_until and self._state.session_gen == cur_gen:
                computed_pos = self._state.interpolated_position(now_mono)
                anchor = now_mono

            self._state = MediaState(
                connected=True,
                session_gen=cur_gen,
                app_id=app_id,
                title=title,
                artist=artist,
                is_playing=is_playing,
                playback_rate=playback_rate,
                position_sec=computed_pos,
                duration_sec=end_sec,
                min_seek_sec=min_seek,
                max_seek_sec=max_seek,
                can_seek=can_seek,
                can_play_pause=can_pp,
                can_prev=can_prev,
                can_next=can_next,
                anchor_mono=anchor,
                error=self._last_command_error,
            )

    def _on_future_done(self, fut, expected_gen: Optional[int] = None) -> None:
        try:
            exc = fut.exception()
        except Exception:  # noqa: BLE001
            return
        if exc is not None and not isinstance(exc, asyncio.CancelledError):
            with self._lock:
                if expected_gen is not None and self._session_gen != expected_gen:
                    return
                self._last_command_error = f"{type(exc).__name__}: {exc}"
                self._state.error = self._last_command_error

    def _dispatch(
        self,
        coro_factory: Callable[[], Coroutine],
        expected_gen: Optional[int] = None,
    ) -> bool:
        """Schedule a command coroutine only while the worker loop is active (zero unawaited leaks)."""
        with self._loop_lock:
            loop = self._loop
            if self._closing or loop is None or loop.is_closed() or not loop.is_running():
                return False
            coro = coro_factory()
            try:
                async def _named_runner():
                    task = asyncio.current_task()
                    if task is not None:
                        task.set_name("smtc-cmd")
                    return await coro

                wrapper = _named_runner()
                try:
                    fut = asyncio.run_coroutine_threadsafe(wrapper, loop)
                except Exception:
                    wrapper.close()
                    coro.close()
                    return False
            except Exception:
                coro.close()
                return False
        fut.add_done_callback(lambda f, g=expected_gen: self._on_future_done(f, g))
        return True

    def _get_verified_session(self, expected_gen: int, capability_attr: str):
        """Return pinned session only if generation still matches and control capability is enabled."""
        sess = self._active_session
        if sess is None or self._session_gen != expected_gen:
            return None
        try:
            pb = sess.get_playback_info()
            controls = getattr(pb, "controls", None) if pb else None
            if controls is None or not bool(getattr(controls, capability_attr, False)):
                return None
        except Exception:  # noqa: BLE001
            return None
        return sess

    def toggle_play_pause(self, expected_gen: Optional[int] = None) -> bool:
        st = self.get_state()
        if not st.connected or not st.can_play_pause:
            return False
        gen = st.session_gen if expected_gen is None else int(expected_gen)
        if gen != st.session_gen:
            return False

        def _make():
            async def _act():
                sess = self._get_verified_session(gen, "is_play_pause_toggle_enabled")
                if sess is None:
                    return
                ok = await sess.try_toggle_play_pause_async()
                with self._lock:
                    if self._session_gen != gen:
                        return
                    self._last_command_error = "" if ok else "play/pause rejected"
                await asyncio.sleep(0.1)
                await self._refresh_once()

            return _act()

        return self._dispatch(_make, expected_gen=gen)

    def skip_previous(self, expected_gen: Optional[int] = None) -> bool:
        st = self.get_state()
        if not st.connected or not st.can_prev:
            return False
        gen = st.session_gen if expected_gen is None else int(expected_gen)
        if gen != st.session_gen:
            return False

        def _make():
            async def _act():
                sess = self._get_verified_session(gen, "is_previous_enabled")
                if sess is None:
                    return
                ok = await sess.try_skip_previous_async()
                with self._lock:
                    if self._session_gen != gen:
                        return
                    self._last_command_error = "" if ok else "skip previous rejected"
                await asyncio.sleep(0.2)
                await self._refresh_once()

            return _act()

        return self._dispatch(_make, expected_gen=gen)

    def skip_next(self, expected_gen: Optional[int] = None) -> bool:
        st = self.get_state()
        if not st.connected or not st.can_next:
            return False
        gen = st.session_gen if expected_gen is None else int(expected_gen)
        if gen != st.session_gen:
            return False

        def _make():
            async def _act():
                sess = self._get_verified_session(gen, "is_next_enabled")
                if sess is None:
                    return
                ok = await sess.try_skip_next_async()
                with self._lock:
                    if self._session_gen != gen:
                        return
                    self._last_command_error = "" if ok else "skip next rejected"
                await asyncio.sleep(0.2)
                await self._refresh_once()

            return _act()

        return self._dispatch(_make, expected_gen=gen)

    def seek_seconds(self, target_sec: float, expected_gen: Optional[int] = None) -> bool:
        if not math.isfinite(target_sec):
            return False
        target_sec = max(0.0, float(target_sec))

        with self._lock:
            st = self._state
            if not st.connected or not st.can_seek:
                return False
            gen = st.session_gen if expected_gen is None else int(expected_gen)
            if gen != st.session_gen:
                return False

            if st.max_seek_sec > st.min_seek_sec:
                target_sec = min(max(target_sec, st.min_seek_sec), st.max_seek_sec)
            elif st.duration_sec > 0.0:
                target_sec = min(target_sec, st.duration_sec)

            prev_pos = st.position_sec
            prev_anchor = st.anchor_mono
            self._seek_seq += 1
            seq = self._seek_seq

            now = time.monotonic()
            st.position_sec = target_sec
            st.anchor_mono = now
            self._pending_seek_until = now + 0.8

        ticks = int(round(target_sec * 10_000_000))

        def _rollback(err_msg: str) -> None:
            with self._lock:
                if seq == self._seek_seq and self._state.session_gen == gen:
                    self._pending_seek_until = 0.0
                    self._state.position_sec = prev_pos
                    self._state.anchor_mono = prev_anchor
                    if err_msg:
                        self._last_command_error = err_msg
                        self._state.error = err_msg

        def _make():
            async def _act():
                with self._lock:
                    if seq != self._seek_seq:
                        return
                sess = self._get_verified_session(gen, "is_playback_position_enabled")
                if sess is None:
                    _rollback("seek unavailable")
                    return
                try:
                    ok = await sess.try_change_playback_position_async(ticks)
                except Exception as exc:  # noqa: BLE001
                    _rollback(f"{type(exc).__name__}: {exc}")
                    await self._refresh_once()
                    return

                if not ok:
                    _rollback("seek rejected")
                    await self._refresh_once()
                    return

                await asyncio.sleep(0.15)
                with self._lock:
                    if seq == self._seek_seq:
                        self._pending_seek_until = 0.0
                        self._last_command_error = ""
                await self._refresh_once()

            return _act()

        dispatched = self._dispatch(_make, expected_gen=gen)
        if not dispatched:
            _rollback("")
            return False
        return True

    def seek_relative(self, delta_sec: float, expected_gen: Optional[int] = None) -> bool:
        st = self.get_state()
        if not st.connected or not st.can_seek:
            return False
        cur = st.interpolated_position()
        return self.seek_seconds(cur + delta_sec, expected_gen=st.session_gen if expected_gen is None else expected_gen)


if __name__ == "__main__":
    ctrl = WindowsMediaController(poll_interval_sec=0.3)
    ctrl.start()
    time.sleep(1.0)
    st = ctrl.get_state()
    print("SMTC State:", st)
    print("Interpolated pos:", round(st.interpolated_position(), 2), "/", round(st.duration_sec, 2))
    ctrl.stop()
