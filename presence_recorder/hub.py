"""Several cameras recorded at the same time, one :class:`ActivityRecorderApp` per camera.

A hub owns one Telegram uploader and one command bot, shared by all its engines, and
offers the same facade a single engine does (``snapshot``, ``set_manual_mode``,
``record_clip``...). What concerns a single camera (record key, device, fallback) goes to
the *active* camera, the one the dashboard shows; switches such as mode, detector and
timers go to every camera.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from presence_recorder.app import ActivityRecorderApp, NullFrontend, StatusSnapshot
from presence_recorder.config import (
    MAX_CAMERAS,
    AppConfig,
    CameraSetup,
    camera_folder_name,
    camera_setup,
)
from presence_recorder.settings import CameraSlot, Settings, source_to_setting
from presence_recorder.telegram_bot import TelegramBot
from presence_recorder.telegram_uploader import TelegramUploader


class _SharedBot:
    """Stands in for the per-engine bot: the hub runs the only real one."""

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


SHARED_BOT = _SharedBot()


@dataclass(slots=True)
class CameraChannel:
    """A named camera and the engine thread recording from it."""

    name: str
    engine: ActivityRecorderApp
    thread: threading.Thread | None = None

    @property
    def display_name(self) -> str:
        return self.name or "camera"

    @property
    def output_dir(self) -> Path:
        """Where this camera's clips go now (follows a rename)."""
        return Path(self.engine.recorder.config.output_dir)


@dataclass(frozen=True, slots=True)
class CameraSummary:
    """One line per camera for the dashboard and the Telegram status."""

    name: str
    source: str
    recording: bool
    paused: bool
    activity_detected: bool
    camera_label: str
    camera_error: str | None
    processing_fps: float
    frame_shape: tuple[int, int] | None
    clip_seconds_remaining: float | None
    running: bool  # the engine thread is alive


class Notifications:
    """The clip notices of every camera, drained through one queue-like object."""

    def __init__(self, hub: "RecorderHub") -> None:
        self._hub = hub

    def get_nowait(self):
        for channel in self._hub.channels:
            try:
                return channel.engine.notifications.get_nowait()
            except queue.Empty:
                continue
        raise queue.Empty


class RecorderHub:
    """Facade over one engine per camera; see the module docstring."""

    def __init__(
        self,
        channels: list[CameraChannel],
        *,
        bot=None,
        owns_services: bool = True,
    ) -> None:
        if not channels:
            raise ValueError("A hub needs at least one camera.")
        self.channels = channels
        self._active = 0
        self._owns_services = owns_services
        self.uploader = channels[0].engine.uploader
        self.bot = bot if bot is not None else TelegramBot(self.config.telegram, self)
        self.notifications = Notifications(self)

    @classmethod
    def build(cls, setups: list[CameraSetup], frontend_for=None) -> "RecorderHub":
        """Create the engines of ``setups`` sharing one uploader and one bot."""
        uploader = TelegramUploader(setups[0].config.telegram)
        channels = []
        for position, setup in enumerate(setups):
            frontend = frontend_for(position, setup) if frontend_for else NullFrontend()
            engine = ActivityRecorderApp(
                setup.config, frontend, label=setup.name, uploader=uploader, bot=SHARED_BOT
            )
            channels.append(CameraChannel(setup.name, engine))
        return cls(channels)

    @classmethod
    def wrap(cls, engine: ActivityRecorderApp) -> "RecorderHub":
        """A one-camera hub around an engine that keeps its own uploader and bot."""
        return cls([CameraChannel(engine.label, engine)], owns_services=False)

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------
    @property
    def active(self) -> CameraChannel:
        return self.channels[self._active]

    @property
    def camera(self):
        return self.active.engine.camera

    @property
    def config(self) -> AppConfig:
        return self.active.engine.config

    @property
    def recordings_dir(self) -> Path:
        """Folder holding every camera's clips (named cameras get a sub-folder each)."""
        first = self.channels[0]
        return first.output_dir.parent if first.name else first.output_dir

    def index_of(self, key) -> int | None:
        """Position of a camera given by index or by (case-insensitive) name."""
        if isinstance(key, bool):
            return None
        if isinstance(key, int):
            return key if 0 <= key < len(self.channels) else None
        wanted = str(key).strip().lower()
        if wanted.isdigit():
            index = int(wanted)
            return index if index < len(self.channels) else None
        return next(
            (i for i, channel in enumerate(self.channels) if channel.name.lower() == wanted),
            None,
        )

    def set_active(self, key) -> bool:
        index = self.index_of(key)
        if index is None:
            return False
        self._active = index
        return True

    def cycle_active(self) -> CameraChannel:
        """Show the next camera; with a single camera its device is switched instead."""
        self._active = (self._active + 1) % len(self.channels)
        return self.active

    def find(self, name: str) -> CameraChannel | None:
        """Camera called ``name``: exact match, else the only name starting with it."""
        needle = name.strip().lower()
        matches = [c for c in self.channels if c.name.lower() == needle]
        matches = matches or [c for c in self.channels if needle in c.name.lower()]
        return matches[0] if len(matches) == 1 else None

    def add_camera(self, name: str, source, fallback: bool = True) -> str | None:
        """Start recording from one more camera; returns an error message, or ``None``."""
        name = str(name or "").strip()
        source = str(source or "").strip()
        if len(self.channels) >= MAX_CAMERAS:
            return f"At most {MAX_CAMERAS} cameras can record at the same time."
        if not name:
            return "Give the camera a name."
        if not camera_folder_name(name):
            return "The camera name needs letters or digits."
        if self.index_of(name) is not None:
            return f"A camera named '{name}' already exists."
        if not source:
            return "Choose a device or enter a stream URL for the new camera."

        follow = self.active.engine
        setup = camera_setup(follow.current_config(), name, source, fallback)
        engine = ActivityRecorderApp(
            setup.config, NullFrontend(), label=name, uploader=self.uploader, bot=SHARED_BOT
        )
        engine.set_paused(follow.paused)
        engine.set_preview_enabled(follow.snapshot().preview_enabled)
        channel = CameraChannel(name, engine)
        self.channels.append(channel)
        if self.running:
            self._start_channel(channel)
        logging.info("Camera added: %s (%s).", name, source)
        return None

    def remove_camera(self, name: str) -> bool:
        """Stop a camera. The last one cannot be removed."""
        index = self.index_of(name)
        if index is None or len(self.channels) == 1:
            return False
        channel = self.channels.pop(index)
        channel.engine.request_stop()
        self._active = min(self._active, len(self.channels) - 1)
        if channel.thread is not None:
            # A camera that is reconnecting may take a moment: don't wait here.
            threading.Thread(
                target=channel.thread.join, name=f"whozbin-stop-{channel.display_name}", daemon=True
            ).start()
        logging.info("Camera removed: %s.", channel.display_name)
        return True

    def rename_camera(self, old_name: str, new_name: str) -> str | None:
        """Relabel a camera; its next clips go to the new folder."""
        new_name = str(new_name or "").strip()
        channel = self.find(old_name)
        if channel is None:
            return f"No camera called '{old_name}'."
        if new_name == channel.name:
            return None
        if not new_name:
            return "The camera needs a name."
        if not camera_folder_name(new_name):
            return "The camera name needs letters or digits."
        if any(c is not channel and c.name.lower() == new_name.lower() for c in self.channels):
            return f"A camera named '{new_name}' already exists."

        root = self.recordings_dir
        channel.name = new_name
        channel.engine.label = new_name
        channel.engine._tag = f"[{new_name}] "
        recording_config = replace(
            channel.engine._recording_config, output_dir=root / camera_folder_name(new_name)
        )
        channel.engine._recording_config = recording_config
        channel.engine.recorder.config = recording_config
        logging.info("Camera renamed: %s -> %s.", old_name, new_name)
        return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start every camera's loop and the command bot; returns at once."""
        for channel in self.channels:
            self._start_channel(channel)
        self.bot.start()

    def _start_channel(self, channel: CameraChannel) -> None:
        self.prepare_channel(channel)
        if not channel.thread.is_alive() and not channel.thread._started.is_set():
            channel.thread.start()

    def prepare_channel(self, channel: CameraChannel) -> threading.Thread:
        """Create the loop thread of a camera without starting it."""
        if channel.thread is None:
            channel.thread = threading.Thread(
                target=channel.engine.run, name=f"whozbin-{channel.display_name}", daemon=True
            )
        return channel.thread

    def run(self) -> None:
        """Start everything and block until one camera's loop ends, then stop the rest."""
        self.start()
        try:
            while not self.stopped_channels:
                time.sleep(0.2)
        except KeyboardInterrupt:
            logging.info("Interrupted by user.")
        finally:
            self.close()

    def request_stop(self) -> None:
        for channel in self.channels:
            channel.engine.request_stop()

    @property
    def running(self) -> bool:
        """True while at least one camera loop is alive."""
        return any(self.is_alive(channel) for channel in self.channels)

    def is_alive(self, channel: CameraChannel) -> bool:
        return channel.thread is not None and channel.thread.is_alive()

    @property
    def stopped_channels(self) -> list[CameraChannel]:
        return [c for c in self.channels if c.thread is not None and not self.is_alive(c)]

    @property
    def primary_thread(self) -> threading.Thread | None:
        return self.channels[0].thread

    def close(self, timeout: float = 30.0) -> None:
        """Stop every camera, wait for the loops, then shut the shared services down."""
        self.request_stop()
        for channel in self.channels:
            if channel.thread is not None:
                channel.thread.join(timeout)
        if self._owns_services:
            self.bot.stop()
            self.uploader.close()
            logging.shutdown()

    # ------------------------------------------------------------------
    # Read-only view of the active camera and of all of them
    # ------------------------------------------------------------------
    def snapshot(self) -> StatusSnapshot:
        return self.active.engine.snapshot()

    @property
    def display_frame(self):
        return self.active.engine.display_frame

    @property
    def detector_backend(self) -> str:
        return self.active.engine.detector_backend

    @property
    def manual_mode(self) -> bool:
        return self.active.engine.manual_mode

    @property
    def paused(self) -> bool:
        return self.active.engine.paused

    def summaries(self) -> list[CameraSummary]:
        result = []
        for channel in self.channels:
            s = channel.engine.snapshot()
            source = channel.engine.camera.source
            result.append(
                CameraSummary(
                    name=channel.display_name,
                    source="" if source is None else str(source),
                    recording=s.recording,
                    paused=s.paused,
                    activity_detected=s.activity_started_at is not None
                    and not s.manual_mode
                    and not s.recording,
                    camera_label=s.camera_label,
                    camera_error=s.camera_error,
                    processing_fps=s.processing_fps,
                    frame_shape=s.frame_shape,
                    clip_seconds_remaining=s.clip_seconds_remaining,
                    running=self.is_alive(channel) or channel.thread is None,
                )
            )
        return result

    # ------------------------------------------------------------------
    # Commands: the same names a single engine has
    # ------------------------------------------------------------------
    def _to_active(self, method: str, *args) -> None:
        self.active.engine.submit(lambda e: getattr(e, method)(*args))

    def _to_all(self, method: str, *args) -> None:
        for channel in list(self.channels):
            channel.engine.submit(lambda e, m=method, a=args: getattr(e, m)(*a))

    def submit(self, command: Callable[["RecorderHub"], object]) -> None:
        """Run ``command(hub)`` now; hub commands only queue work on the cameras."""
        try:
            command(self)
        except Exception:  # noqa: BLE001 - like the engine's command queue
            logging.exception("Command %r failed.", getattr(command, "__name__", command))

    def call(self, command: Callable[["RecorderHub"], object], timeout: float = 5.0):
        """Run ``command(hub)`` on a camera's loop thread and wait for the result."""
        channel = next(
            (c for c in self.channels if self.is_alive(c)), self.active
        )
        return channel.engine.call(lambda _engine: command(self), timeout=timeout)

    # Camera-wide switches
    def set_manual_mode(self, enabled: bool) -> None:
        self._to_all("set_manual_mode", bool(enabled))

    def set_paused(self, paused: bool) -> None:
        self._to_all("set_paused", bool(paused))

    def set_detector_backend(self, backend: str) -> None:
        self._to_all("set_detector_backend", backend)

    def set_preview_enabled(self, enabled: bool) -> None:
        self._to_all("set_preview_enabled", bool(enabled))

    def set_camera_resolution(self, width: int, height: int) -> None:
        self._to_all("set_camera_resolution", int(width), int(height))

    def set_trigger_seconds(self, seconds: float) -> None:
        self._to_all("set_trigger_seconds", seconds)

    def set_stop_seconds(self, seconds: float) -> None:
        self._to_all("set_stop_seconds", seconds)

    def set_segment_seconds(self, seconds: float) -> None:
        self._to_all("set_segment_seconds", seconds)

    def set_telegram_uploads(self, enabled: bool) -> None:
        self.uploader.uploads_enabled = bool(enabled)
        logging.info("Telegram uploads %s.", "enabled" if enabled else "disabled")

    # The active camera only
    def toggle_recording(self) -> None:
        self._to_active("toggle_recording")

    def stop_recording(self) -> None:
        self._to_all("stop_recording")

    def set_camera_source(self, source, fallback: bool | None = None) -> None:
        self._to_active("set_camera_source", source, fallback)

    def reconnect_camera(self) -> None:
        self._to_active("reconnect_camera")

    # ------------------------------------------------------------------
    # On-demand clips and status (Telegram bot)
    # ------------------------------------------------------------------
    def record_clip(self, seconds, reply_to: int | None = None, camera: str | None = None) -> str:
        """Record ``seconds`` from ``camera`` (by name), or from every camera when unnamed."""
        if camera is not None and self.find(camera) is None:
            return f"No camera called '{camera}'. Cameras: {self.camera_names() or 'none'}."
        targets = self.channels if camera is None else [self.find(camera)]

        caller = self.active.engine
        lines = []
        for channel in targets:
            engine = channel.engine
            if engine is caller or channel.thread is None or channel.thread._started.is_set() is False:
                # Already on this loop's thread, or no loop to wait for.
                answer = engine.record_clip(seconds, reply_to=reply_to)
            else:
                # A camera stuck opening its stream must not hold the reply hostage.
                answer = (
                    engine.call(lambda e: e.record_clip(seconds, reply_to=reply_to), timeout=1.0)
                    or "is not answering, try again."
                )
            lines.append(answer if len(self.channels) == 1 else f"{channel.display_name}: {answer}")
        return "\n".join(lines)

    def cancel_clip(self) -> None:
        self._to_all("cancel_clip")

    def camera_names(self) -> str:
        return ", ".join(channel.display_name for channel in self.channels)

    def status_text(self) -> str:
        now = time.monotonic()
        lines = []
        summaries = self.summaries()
        for channel, summary in zip(self.channels, summaries):
            if not summary.running:
                mark, state = "✕", "stopped; restart whozbin"
            elif summary.camera_error:
                mark, state = "⚠", f"camera unavailable ({summary.camera_error.splitlines()[0]})"
            elif summary.paused:
                mark, state = "⏸", "paused"
            elif summary.recording:
                left = (
                    f", {summary.clip_seconds_remaining:.0f}s left"
                    if summary.clip_seconds_remaining is not None
                    else ""
                )
                mark, state = "●", f"recording for {int(now - channel.engine.snapshot().recording_started_at)}s{left}"
            elif summary.activity_detected:
                mark, state = "◷", "activity detected, about to record"
            else:
                mark, state = "○", "idle, watching for activity"
            detail = (
                f" ({summary.camera_label}, {summary.frame_shape[1]}×{summary.frame_shape[0]} "
                f"@ {summary.processing_fps:.0f} fps)"
                if summary.frame_shape
                else ""
            )
            lines.append(f"{mark} {summary.name}: {state}{detail}")

        s = self.snapshot()
        clips = ", ".join(
            f"{summary.name} {summary.clip_seconds_remaining:.0f}s"
            for summary in summaries
            if summary.clip_seconds_remaining is not None
        )
        return (
            f"whozbin is watching {len(self.channels)} camera(s).\n"
            + "\n".join(lines)
            + "\n"
            f"Detector: {s.detector_backend} · mode: {'manual' if s.manual_mode else 'auto'} · "
            f"trigger {s.trigger_seconds:g}s / stop {s.stop_seconds:g}s\n"
            f"Telegram uploads: {'on' if s.telegram_uploads else 'off'}, "
            f"{s.telegram_pending} queued / {s.telegram_uploaded} sent / {s.telegram_failed} failed\n"
            f"On-demand clip: {clips or '-'}"
        )

    # ------------------------------------------------------------------
    # Settings round-trip
    # ------------------------------------------------------------------
    def current_settings(self) -> Settings:
        template = self.snapshot()
        return Settings(
            cameras=[
                CameraSlot(
                    name=channel.name,
                    source=source_to_setting(channel.engine.camera.source),
                    fallback=channel.engine.camera.config.fallback is not None,
                )
                for channel in self.channels
            ],
            camera_width=self.camera.config.width,
            camera_height=self.camera.config.height,
            detector_backend=template.detector_backend,
            manual_mode=template.manual_mode,
            trigger_seconds=template.trigger_seconds,
            stop_seconds=template.stop_seconds,
            segment_seconds=template.segment_seconds,
            telegram_uploads=self.uploader.uploads_enabled,
            preview_enabled=template.preview_enabled,
        )

    def apply_settings(self, settings: Settings) -> None:
        """Apply persisted settings live: first the camera list, then the shared switches."""
        names = [slot.name.strip() for slot in settings.cameras]
        folders = [camera_folder_name(name) for name in names]
        if len(settings.cameras) > MAX_CAMERAS or len(set(folders)) != len(folders):
            logging.error("Ignoring the camera list: too many cameras or duplicate names.")
            return

        for slot, name in zip(settings.cameras, names):
            channel = next((c for c in self.channels if c.name == name), None)
            if channel is None:
                if name:
                    error = self.add_camera(name, slot.source, slot.fallback)
                    if error:
                        logging.error("Could not add camera %s: %s", name, error)
                continue
            source = slot.source or None
            channel.engine.submit(
                lambda e, s=source, f=slot.fallback: e.set_camera_source(s, fallback=f)
            )
        for channel in list(self.channels):
            if channel.name not in names:
                self.remove_camera(channel.name)

        self.set_detector_backend(settings.detector_backend)
        self.set_manual_mode(settings.manual_mode)
        self.set_trigger_seconds(settings.trigger_seconds)
        self.set_stop_seconds(settings.stop_seconds)
        self.set_segment_seconds(settings.segment_seconds)
        self.set_telegram_uploads(settings.telegram_uploads)
        self.set_preview_enabled(settings.preview_enabled)
        self.set_camera_resolution(settings.camera_width, settings.camera_height)
