from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Protocol

import cv2

from presence_recorder.camera import CameraManager
from presence_recorder.config import DETECTOR_BACKENDS, MAX_CLIP_SECONDS, AppConfig
from presence_recorder.detectors.factory import create_detector
from presence_recorder.models import RecorderState
from presence_recorder.overlay import draw_overlay
from presence_recorder.recorder import VideoRecorder
from presence_recorder.settings import CameraSlot, Settings, setting_to_source
from presence_recorder.telegram_bot import TelegramBot
from presence_recorder.telegram_uploader import TelegramUploader

Command = Callable[["ActivityRecorderApp"], None]


class RecorderFrontend(Protocol):
    """What the recorder loop needs from a user interface."""

    def show(self, display_frame, app: "ActivityRecorderApp") -> None: ...

    def poll_key(self) -> Optional[str]: ...

    def close(self) -> None: ...


class OpenCVFrontend:
    """Classic OpenCV preview window (must run on the main thread on macOS)."""

    def __init__(self, window_name: str) -> None:
        self.window_name = window_name

    def show(self, display_frame, app: "ActivityRecorderApp") -> None:
        if display_frame is not None:
            cv2.imshow(self.window_name, display_frame)

    def poll_key(self) -> Optional[str]:
        key = cv2.waitKey(1) & 0xFF
        return chr(key) if key != 255 else None

    def close(self) -> None:
        cv2.destroyAllWindows()


class NullFrontend:
    """Headless frontend: no window, no keys."""

    def show(self, display_frame, app: "ActivityRecorderApp") -> None:
        return

    def poll_key(self) -> Optional[str]:
        return None

    def close(self) -> None:
        return


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    """Thread-safe, immutable view of the recorder for dashboards."""

    recording: bool
    paused: bool
    manual_mode: bool
    activity_detected: bool
    detection_count: int
    activity_started_at: Optional[float]
    inactivity_started_at: Optional[float]
    recording_started_at: Optional[float]
    segment_started_at: Optional[float]
    output_path: Optional[Path]
    manual_recording_active: bool
    camera_label: str
    camera_error: Optional[str]
    frame_shape: Optional[tuple[int, int]]
    detector_backend: str
    telegram_configured: bool
    telegram_uploads: bool
    telegram_pending: int
    telegram_uploaded: int
    telegram_failed: int
    processing_fps: float
    trigger_seconds: float
    stop_seconds: float
    segment_seconds: float
    preview_enabled: bool
    uptime_seconds: float
    frames_processed: int
    clip_seconds_remaining: float | None


class ActivityRecorderApp:
    """Recorder engine: camera -> detector -> recording state machine -> uploader.

    The loop is UI agnostic. A frontend renders frames and returns key presses; other
    interfaces (the TUI) run the loop in a thread and drive it through :meth:`submit`,
    reading :meth:`snapshot` and :attr:`display_frame`. All mutating methods are meant
    to be executed on the loop thread, i.e. through ``submit``.
    """

    def __init__(
        self,
        config: AppConfig,
        frontend: RecorderFrontend | None = None,
        *,
        label: str = "",
        uploader: TelegramUploader | None = None,
        bot=None,
    ) -> None:
        """One camera -> detector -> recorder loop.

        ``label`` names the camera in logs and Telegram messages. A multi-camera
        :class:`presence_recorder.hub.RecorderHub` passes the uploader and bot it owns, so
        that all its engines share one upload queue and one command bot.
        """
        self.config = config
        self.label = label
        self.state = RecorderState()
        self.camera = CameraManager(config.camera)
        self._detector_config = config.detector
        self.detector = create_detector(config.detector)
        self._recording_config = config.recording
        self.recorder = VideoRecorder(config.recording)
        self.uploader = uploader if uploader is not None else TelegramUploader(config.telegram)
        self.bot = bot if bot is not None else TelegramBot(config.telegram, self)
        self._owns_services = uploader is None
        self._tag = f"[{label}] " if label else ""
        self.frontend: RecorderFrontend = frontend or OpenCVFrontend(
            config.display.window_name
        )

        self._manual_mode = config.recording.manual_mode
        self._paused = False
        self._preview_enabled = config.camera.preview_enabled
        self._camera_error: Optional[str] = None
        self._reported_camera_error: Optional[str] = None
        self._display_frame = None
        self._last_frame = None
        self._frame_times: deque[float] = deque(maxlen=30)
        self._frames_processed = 0
        self._started_at: Optional[float] = None
        self._commands: queue.Queue[Command] = queue.Queue()
        # Messages for Telegram users, produced on the loop thread (e.g. "clip finished").
        self.notifications: queue.Queue[tuple[str, int | None]] = queue.Queue()
        self._clip_until: Optional[float] = None
        self._clip_started_at: Optional[float] = None
        self._clip_total = 0.0
        self._clip_segments = 0
        self._clip_reply_to: Optional[int] = None
        self._stop_requested = threading.Event()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Thread-safe API for dashboards
    # ------------------------------------------------------------------
    def submit(self, command: Command) -> None:
        """Schedule ``command(app)`` to run on the loop thread before the next frame."""
        self._commands.put(command)

    def request_stop(self) -> None:
        self._stop_requested.set()

    def call(self, command: Callable[[ActivityRecorderApp], object], timeout: float = 5.0):
        """Run ``command(app)`` on the loop thread and wait for its result.

        Returns ``None`` if the loop did not get to it within ``timeout``.
        """
        done = threading.Event()
        box: dict[str, object] = {}

        def wrapped(engine: ActivityRecorderApp) -> None:
            box["result"] = command(engine)
            done.set()

        self.submit(wrapped)
        return box.get("result") if done.wait(timeout) else None

    @property
    def clip_active(self) -> bool:
        return self._clip_until is not None

    @property
    def running(self) -> bool:
        return self._started_at is not None and not self._stop_requested.is_set()

    @property
    def display_frame(self):
        """Latest frame with overlay (or ``None`` when the preview is disabled)."""
        with self._lock:
            return None if self._display_frame is None else self._display_frame

    @property
    def detector_backend(self) -> str:
        return self._detector_config.backend

    @property
    def manual_mode(self) -> bool:
        return self._manual_mode

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def camera_error(self) -> Optional[str]:
        return self._camera_error

    def snapshot(self) -> StatusSnapshot:
        """Return a consistent copy of the current status."""
        with self._lock:
            frame_shape = (
                tuple(self._display_frame.shape[:2]) if self._display_frame is not None else None
            )
            return StatusSnapshot(
                recording=self.recorder.is_recording,
                paused=self._paused,
                manual_mode=self._manual_mode,
                activity_detected=self.state.activity_detected,
                detection_count=self.state.detection_count,
                activity_started_at=self.state.activity_started_at,
                inactivity_started_at=self.state.inactivity_started_at,
                recording_started_at=self.state.recording_started_at,
                segment_started_at=self.state.segment_started_at,
                output_path=self.state.output_path,
                manual_recording_active=self.state.manual_recording_active,
                camera_label=self.camera.describe(),
                camera_error=self._camera_error,
                frame_shape=frame_shape,
                detector_backend=self._detector_config.backend,
                telegram_configured=self.uploader.config.enabled,
                telegram_uploads=self.uploader.uploads_enabled,
                telegram_pending=self.uploader.pending,
                telegram_uploaded=len(self.uploader.uploaded),
                telegram_failed=len(self.uploader.failed),
                processing_fps=self._processing_fps(),
                trigger_seconds=self._recording_config.trigger_seconds,
                stop_seconds=self._recording_config.stop_seconds,
                segment_seconds=self._recording_config.segment_duration_seconds,
                preview_enabled=self._preview_enabled,
                uptime_seconds=0.0 if self._started_at is None else time.monotonic() - self._started_at,
                frames_processed=self._frames_processed,
                clip_seconds_remaining=(
                    None
                    if self._clip_until is None
                    else max(0.0, self._clip_until - time.monotonic())
                ),
            )

    def _processing_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        self._started_at = time.monotonic()
        self._stop_requested.clear()
        self.bot.start()
        logging.info("Using detector backend: %s", self.detector.backend_name)
        logging.info(
            "Manual recording mode. Press 'r' to toggle recording, 'q' to exit."
            if self._manual_mode
            else "Automatic recording mode. Press 'r' to force recording, 'q' to exit."
        )

        try:
            while not self._stop_requested.is_set():
                self._drain_commands()
                if not self._ensure_camera():
                    continue  # keep retrying (and obeying commands) while no camera is usable
                try:
                    frame = self.camera.read()
                except Exception as exc:
                    self._handle_camera_failure(exc)
                    continue

                self._camera_error = None
                self._reported_camera_error = None
                self._drain_commands()
                self._process_frame(frame)

                self.frontend.show(self._display_frame, self)
                self._handle_key(self.frontend.poll_key())
        except KeyboardInterrupt:
            logging.info("Interrupted by user.")
        except Exception:
            logging.exception("Fatal error in main loop.")
            raise
        finally:
            self.shutdown()

    def _process_frame(self, frame) -> None:
        now = time.monotonic()
        self._frame_times.append(now)
        self._frames_processed += 1

        detections = [] if self._paused else self.detector.detect(frame)
        self.state.activity_detected = bool(detections)
        self.state.detection_count = len(detections)

        should_stop_recording = False
        if self.recorder.is_recording:
            if self._paused:
                should_stop_recording = True
            elif self.recorder.should_rotate_segment(now):
                completed_path = self.recorder.rotate_segment(frame.shape, self.camera.get_fps())
                if completed_path:
                    self.uploader.enqueue(completed_path)
                self._clip_segments += 1
                self.state.segment_started_at = self.recorder.segment_start_time

        if self.clip_active and now >= self._clip_until:
            # An on-demand clip owns the recording: it ends exactly when its time is up.
            should_stop_recording = True

        if not self._paused and not self.clip_active:
            should_stop_recording = should_stop_recording or self._update_recording_state(
                now, bool(detections), frame
            )

        with self._lock:
            self._last_frame = frame
        if self._preview_enabled:
            display_frame = frame.copy()
            draw_overlay(
                display_frame, detections, self.state, self.recorder.is_recording, now,
                self._recording_config,
            )
        else:
            display_frame = None
        with self._lock:
            self._display_frame = display_frame

        if self.recorder.is_recording and not self._paused:
            self.recorder.write(frame)

        if should_stop_recording:
            self._stop_recording()

    def _handle_key(self, key: Optional[str]) -> None:
        if key is None:
            return
        if key == "q":
            logging.info("Exit requested by user.")
            self._stop_requested.set()
        elif key == "r":
            self.toggle_recording()
        elif key == "m":
            self.set_manual_mode(not self._manual_mode)
        elif key == " ":
            self.set_paused(not self._paused)

    def _ensure_camera(self) -> bool:
        if self.camera.is_open:
            return True
        try:
            self.camera.open()
        except Exception as exc:
            self._handle_camera_failure(exc)
            return False
        logging.info("%sCamera in use: %s", self._tag, self.camera.describe())
        return True

    def _handle_camera_failure(self, exc: Exception) -> None:
        message = str(exc).strip() or exc.__class__.__name__
        self._camera_error = message
        if message != self._reported_camera_error:
            # Only log once per distinct error: WARNING+ logs are mirrored to Telegram.
            logging.error("%sCamera unavailable: %s", self._tag, message)
            self._reported_camera_error = message
        self.camera.release()
        self._sleep_while_running(self.camera.config.reconnect_delay_seconds)

    def _sleep_while_running(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not self._stop_requested.is_set() and time.monotonic() < deadline:
            self._drain_commands()
            time.sleep(0.05)

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                command(self)
            except Exception:
                logging.exception("Command %r failed.", getattr(command, "__name__", command))

    def shutdown(self) -> None:
        self._drain_commands()
        if self.recorder.is_recording:
            self._stop_recording()

        self.camera.release()
        self.frontend.close()
        if self._owns_services:
            # A hub stops the shared uploader, bot and logging once all cameras are done.
            self.bot.stop()
            self.uploader.close()
            logging.shutdown()
        self._stop_requested.set()
        logging.info("%sShutdown complete.", self._tag)

    # ------------------------------------------------------------------
    # Commands (run on the loop thread)
    # ------------------------------------------------------------------
    def toggle_recording(self) -> None:
        """Start or stop a recording regardless of mode (auto rules still apply afterwards)."""
        self._toggle_manual_recording(None)

    def start_recording(self) -> Optional[Path]:
        if self.recorder.is_recording:
            return self.recorder.output_path
        if self._paused:
            logging.error("Cannot start recording while detection is paused.")
            return None
        self._toggle_manual_recording(None)
        return self.recorder.output_path

    def stop_recording(self) -> None:
        if self.recorder.is_recording:
            self._toggle_manual_recording(None)

    def set_manual_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._manual_mode:
            return
        self._manual_mode = enabled
        self._recording_config = replace(self._recording_config, manual_mode=enabled)
        self.recorder.config = self._recording_config
        self.state.activity_started_at = None
        self.state.inactivity_started_at = None
        if not enabled and self.state.manual_recording_active:
            # A recording started by hand is now ruled by the auto stop timer.
            self.state.manual_recording_active = False
            self.state.inactivity_started_at = None if self.state.activity_detected else time.monotonic()
        logging.info("Recording mode: %s", "MANUAL" if enabled else "AUTOMATIC")

    def set_paused(self, paused: bool) -> None:
        paused = bool(paused)
        if paused == self._paused:
            return
        self._paused = paused
        if paused:
            logging.info("Detection paused.")
        else:
            logging.info("Detection resumed.")
            if self._detector_config.backend == "motion":
                self.reset_detector()

    def set_detector_backend(self, backend: str) -> None:
        backend = (backend or "").strip().lower()
        if backend not in DETECTOR_BACKENDS:
            raise ValueError(f"Unsupported detector backend: {backend!r}")
        if backend == self._detector_config.backend:
            return
        self._detector_config = replace(self._detector_config, backend=backend)
        self.detector = create_detector(self._detector_config)
        self.state.activity_started_at = None
        logging.info("Detector backend switched to %s.", backend)

    def reset_detector(self) -> None:
        self.detector = create_detector(self._detector_config)
        self.state.activity_started_at = None

    def set_camera_source(self, source, fallback: Optional[bool] = None) -> None:
        """Switch camera. ``fallback`` toggles falling back when a named device is missing."""
        wanted = setting_to_source(source) if isinstance(source, str) else source
        wanted = self.config.camera.index if wanted is None else wanted
        if str(wanted) == str(self.camera.source):
            self.camera.set_source(wanted, fallback=self._fallback_for(wanted, fallback))
            return  # same camera; only the fallback policy may have changed
        self.camera.set_source(wanted, fallback=self._fallback_for(wanted, fallback))
        self._reopen_camera()

    def _fallback_for(self, source, enabled: Optional[bool]) -> Optional[int | str]:
        """Named devices may fall back to the default camera; indices and URLs may not."""
        current = self.camera.config.fallback
        if enabled is False:
            return None
        text = str(source)
        if text.isdigit() or "://" in text:
            return None
        return self.config.camera.index if enabled else current

    def reconnect_camera(self) -> None:
        self.camera.release()
        self._reopen_camera()

    def set_camera_resolution(self, width: int, height: int) -> None:
        width, height = int(width), int(height)
        if (width, height) == (self.camera.config.width, self.camera.config.height):
            return
        self.camera.set_resolution(width, height)
        self._reopen_camera()

    def _reopen_camera(self) -> None:
        if self.recorder.is_recording:
            self._stop_recording()
        self.state.activity_started_at = None
        self.reset_detector()
        try:
            self.camera.open()
        except Exception as exc:
            self._handle_camera_failure(exc)
            return
        self._camera_error = None
        self._reported_camera_error = None
        logging.info("%sCamera in use: %s", self._tag, self.camera.describe())

    def set_trigger_seconds(self, seconds: float) -> None:
        self._replace_recording_config(trigger_seconds=max(0.0, float(seconds)))

    def set_stop_seconds(self, seconds: float) -> None:
        self._replace_recording_config(stop_seconds=max(0.0, float(seconds)))

    def set_segment_seconds(self, seconds: float) -> None:
        self._replace_recording_config(segment_duration_seconds=max(1.0, float(seconds)))

    def _replace_recording_config(self, **changes) -> None:
        self._recording_config = replace(self._recording_config, **changes)
        self.recorder.config = self._recording_config

    def set_telegram_uploads(self, enabled: bool) -> None:
        self.uploader.uploads_enabled = bool(enabled)
        logging.info("Telegram uploads %s.", "enabled" if enabled else "disabled")

    def set_preview_enabled(self, enabled: bool) -> None:
        self._preview_enabled = bool(enabled)

    # ------------------------------------------------------------------
    # On-demand clips (Telegram bot)
    # ------------------------------------------------------------------
    def record_clip(self, seconds, reply_to: int | None = None) -> str:
        """Record for ``seconds`` (1..MAX_CLIP_SECONDS) whatever the detector sees.

        Returns a short message for the user who asked. Call from other threads via
        :meth:`call`.
        """
        if self._paused:
            return "Recording is paused on the Mac: resume it first (p in the dashboard)."
        if self._camera_error:
            return f"No camera signal on the Mac: {self._camera_error.splitlines()[0]}"

        try:
            duration = int(float(str(seconds).strip()))
        except ValueError:
            return "Usage: /clip [seconds], e.g. /clip 20 (1 to 60 seconds)."
        duration = max(1, min(MAX_CLIP_SECONDS, duration))

        already_recording = self.recorder.is_recording
        if not already_recording and self.start_recording() is None:
            return "No camera frame available yet, try again in a moment."

        now = time.monotonic()
        self._clip_started_at = now
        self._clip_until = now + duration
        self._clip_total = float(duration)
        self._clip_segments = 0
        self._clip_reply_to = reply_to
        self.state.clip_until = self._clip_until
        prefix = "Already recording: it will now stop" if already_recording else "Recording"
        logging.info("On-demand clip of %ss requested.", duration)
        return f"{prefix} after {duration}s. Clips are sent as they are completed."

    def cancel_clip(self) -> None:
        """Drop the clip deadline; the automatic rules take over again."""
        self._clip_until = None
        self.state.clip_until = None

    def status_text(self) -> str:
        """Short human readable status for chat replies."""
        s = self.snapshot()
        if s.camera_error:
            state = f"camera unavailable ({self._camera_error.splitlines()[0]})"
        elif s.paused:
            state = "paused"
        elif s.recording:
            left = f", {s.clip_seconds_remaining:.0f}s left" if s.clip_seconds_remaining is not None else ""
            state = f"recording for {int(time.monotonic() - s.recording_started_at)}s{left}"
        elif s.activity_started_at is not None and not s.manual_mode:
            state = "activity detected, about to record"
        else:
            state = "idle, watching for activity"
        clip = f"{s.clip_seconds_remaining:.0f}s" if s.clip_seconds_remaining is not None else "-"
        return (
            f"whozbin is {state}.\n"
            f"Camera: {s.camera_label} · {s.frame_shape[1]}×{s.frame_shape[0]} @ {s.processing_fps:.0f} fps\n"
            f"Detector: {s.detector_backend} · mode: {'manual' if s.manual_mode else 'auto'} · "
            f"trigger {s.trigger_seconds:g}s / stop {s.stop_seconds:g}s\n"
            f"Telegram uploads: {'on' if s.telegram_uploads else 'off'}, "
            f"{s.telegram_pending} queued / {s.telegram_uploaded} sent / {s.telegram_failed} failed\n"
            f"On-demand clip: {clip}"
        )

    def _finish_clip(self, completed_path) -> None:
        if not self.clip_active:
            return
        segments = self._clip_segments + (1 if completed_path is not None else 0)
        how = "sent to Telegram" if self.uploader.enabled else "kept on the Mac"
        self._clip_until = None
        self._clip_started_at = None
        self.state.clip_until = None
        self.notifications.put(
            (f"{self._tag}Clip finished: {segments} segment(s) {how}.", self._clip_reply_to)
        )

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Settings round-trip
    # ------------------------------------------------------------------
    def current_config(self) -> AppConfig:
        """The config as it is now, with every live change applied."""
        return replace(
            self.config,
            camera=self.camera.config,
            recording=self._recording_config,
            detector=self._detector_config,
            telegram=replace(
                self.config.telegram, uploads_enabled=self.uploader.uploads_enabled
            ),
        )

    def current_settings(self) -> Settings:
        source = self.camera.source
        return Settings(
            cameras=[
                CameraSlot(
                    name=self.label,
                    source="" if source is None else str(source),
                    fallback=self.camera.config.fallback is not None,
                )
            ],
            camera_width=self.camera.config.width,
            camera_height=self.camera.config.height,
            detector_backend=self._detector_config.backend,
            manual_mode=self._manual_mode,
            trigger_seconds=self._recording_config.trigger_seconds,
            stop_seconds=self._recording_config.stop_seconds,
            segment_seconds=self._recording_config.segment_duration_seconds,
            telegram_uploads=self.uploader.uploads_enabled,
            preview_enabled=self._preview_enabled,
        )

    def apply_settings(self, settings: Settings) -> None:
        """Apply persisted settings live (camera, detector, timers, uploads, preview)."""
        self.set_detector_backend(settings.detector_backend)
        self.set_manual_mode(settings.manual_mode)
        self.set_trigger_seconds(settings.trigger_seconds)
        self.set_stop_seconds(settings.stop_seconds)
        self.set_segment_seconds(settings.segment_seconds)
        self.set_telegram_uploads(settings.telegram_uploads)
        self.set_preview_enabled(settings.preview_enabled)

        wanted = setting_to_source(settings.camera_source)
        wanted = self.config.camera.index if wanted is None else wanted
        if str(wanted) != str(self.camera.source):
            self.set_camera_source(wanted, fallback=settings.camera_fallback)
        self.set_camera_resolution(settings.camera_width, settings.camera_height)

    # ------------------------------------------------------------------
    # Recording state machine
    # ------------------------------------------------------------------
    def _toggle_manual_recording(self, frame) -> None:
        """Toggle recording on/off on user request."""
        if self.recorder.is_recording:
            self._stop_recording()
            logging.info("Recording stopped by user.")
        else:
            if frame is None:
                frame = self._last_frame
            if frame is None:
                logging.error("Cannot start recording before the first camera frame.")
                return
            try:
                output_path = self.recorder.start(frame.shape, self.camera.get_fps())
            except Exception as exc:
                logging.error("Failed to start manual recording: %s", exc)
            else:
                now = time.monotonic()
                self.state.output_path = output_path
                self.state.recording_started_at = now
                self.state.segment_started_at = self.recorder.segment_start_time
                self.state.manual_recording_active = True
                logging.info("Recording started by user.")

    def _update_recording_state(
        self, now: float, activity_detected: bool, frame
    ) -> bool:
        should_stop_recording = False

        # In manual mode, automatic detection-based recording is disabled
        if self._manual_mode:
            # Still track activity for overlay display, but don't auto-start/stop
            if activity_detected:
                self.state.inactivity_started_at = None
                if self.state.activity_started_at is None:
                    self.state.activity_started_at = now
            else:
                if self.recorder.is_recording:
                    if self.state.inactivity_started_at is None:
                        self.state.inactivity_started_at = now
                else:
                    self.state.activity_started_at = None
            return False

        # Automatic mode - original logic
        if activity_detected:
            self.state.inactivity_started_at = None

            if not self.recorder.is_recording:
                if self.state.activity_started_at is None:
                    self.state.activity_started_at = now

                if (
                    now - self.state.activity_started_at
                    >= self._recording_config.trigger_seconds
                ):
                    try:
                        output_path = self.recorder.start(
                            frame.shape, self.camera.get_fps()
                        )
                    except Exception as exc:
                        logging.error("Failed to start recording: %s", exc)
                        self.state.activity_started_at = now
                    else:
                        self.state.output_path = output_path
                        self.state.recording_started_at = now
                        self.state.segment_started_at = self.recorder.segment_start_time
            else:
                self.state.activity_started_at = now
        else:
            if self.recorder.is_recording:
                if self.state.inactivity_started_at is None:
                    self.state.inactivity_started_at = now
                elif (
                    now - self.state.inactivity_started_at
                    >= self._recording_config.stop_seconds
                ):
                    should_stop_recording = True
            else:
                self.state.activity_started_at = None

        return should_stop_recording

    def _stop_recording(self) -> None:
        completed_path = self.recorder.stop()
        self.state.activity_started_at = None
        self.state.inactivity_started_at = None
        self.state.recording_started_at = None
        self.state.segment_started_at = None
        self.state.output_path = None
        self.state.manual_recording_active = False

        if completed_path is not None:
            logging.info("Stopped recording. Saved file: %s", completed_path)
            self.uploader.enqueue(completed_path)

        self._finish_clip(completed_path)


HumanPresenceRecorderApp = ActivityRecorderApp
