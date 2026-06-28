from __future__ import annotations

import logging
import time

import cv2

from presence_recorder.camera import CameraManager
from presence_recorder.config import AppConfig
from presence_recorder.detectors.factory import create_detector
from presence_recorder.models import RecorderState
from presence_recorder.overlay import draw_overlay
from presence_recorder.recorder import VideoRecorder
from presence_recorder.telegram_uploader import TelegramUploader


class ActivityRecorderApp:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.state = RecorderState()
        self.camera = CameraManager(config.camera)
        self.detector = create_detector(config.detector)
        self.recorder = VideoRecorder(config.recording)
        self.uploader = TelegramUploader(config.telegram)
        self._manual_mode = config.recording.manual_mode

    def run(self) -> None:
        self.camera.open()
        logging.info("Using detector backend: %s", self.detector.backend_name)
        if self._manual_mode:
            logging.info("Manual recording mode enabled. Press 'r' to toggle recording, 'q' to exit.")
        else:
            logging.info("Automatic recording mode. Press 'q' in the video window to exit safely.")

        try:
            while True:
                frame = self.camera.read()
                now = time.monotonic()
                detections = self.detector.detect(frame)

                # Check for segment rotation (15-second splits)
                if self.recorder.is_recording and self.recorder.should_rotate_segment(now):
                    completed_path = self.recorder.rotate_segment(frame.shape, self.camera.get_fps())
                    if completed_path:
                        self.uploader.enqueue(completed_path)
                    # Update segment start time in state for overlay display
                    self.state.segment_started_at = self.recorder.segment_start_time

                should_stop_recording = self._update_recording_state(
                    now, bool(detections), frame
                )

                display_frame = frame.copy()
                draw_overlay(
                    display_frame,
                    detections,
                    self.state,
                    self.recorder.is_recording,
                    now,
                    self.config.recording,
                )

                if self.recorder.is_recording:
                    self.recorder.write(frame)

                if should_stop_recording:
                    self._stop_recording()

                cv2.imshow(self.config.display.window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logging.info("Exit requested by user.")
                    break
                elif key == ord("r") and self._manual_mode:
                    self._toggle_manual_recording(frame)

        except KeyboardInterrupt:
            logging.info("Interrupted by user.")
        except Exception:
            logging.exception("Fatal error in main loop.")
            raise
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self.recorder.is_recording:
            self._stop_recording()

        self.camera.release()
        cv2.destroyAllWindows()
        self.uploader.close()
        logging.info("Shutdown complete.")
        # Close all logging handlers (including Telegram log handler)
        logging.shutdown()

    def _toggle_manual_recording(self, frame) -> None:
        """Toggle recording on/off in manual mode."""
        if self.recorder.is_recording:
            self._stop_recording()
            logging.info("Manual recording stopped by user.")
        else:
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
                logging.info("Manual recording started by user.")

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
                    >= self.config.recording.trigger_seconds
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
                    >= self.config.recording.stop_seconds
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


HumanPresenceRecorderApp = ActivityRecorderApp
