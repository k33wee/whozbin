"""Tests for the UI-agnostic recorder commands (the TUI drives these via submit())."""

import dataclasses
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from presence_recorder.app import ActivityRecorderApp, NullFrontend
from presence_recorder.config import build_config
from presence_recorder.devices import CameraDevice
from presence_recorder.detectors.motion import MotionDetector
from presence_recorder.settings import Settings
from presence_recorder.telegram_uploader import TelegramUploader


def make_engine(tmp_path, **recording_overrides) -> ActivityRecorderApp:
    config = build_config(Settings())
    config = dataclasses.replace(
        config,
        camera=dataclasses.replace(config.camera, reconnect_delay_seconds=0.0),
        recording=dataclasses.replace(
            config.recording, output_dir=tmp_path, **recording_overrides
        ),
    )
    engine = ActivityRecorderApp(config, NullFrontend())
    return engine


def use_fake_camera(engine, frame=None):
    frame = frame if frame is not None else np.zeros((120, 160, 3), dtype=np.uint8)
    camera = engine.camera = MagicMock()
    camera.is_open = True
    camera.source = 0
    camera.config = engine.config.camera
    camera.describe.return_value = "Fake [0]"
    camera.get_fps.return_value = 20.0
    camera.read.return_value = frame
    engine.detector = MagicMock()
    engine.detector.detect.return_value = []
    engine.detector.backend_name = "fake"
    return camera


class TestDetectorAndMode:
    def test_switch_detector_rebuilds_detector(self):
        engine = make_engine("")
        assert isinstance(engine.detector, MotionDetector)
        engine.set_detector_backend("hog")
        assert engine.detector_backend == "hog"
        assert type(engine.detector).__name__ == "HOGPersonDetector"

    def test_switch_detector_rejects_unknown(self):
        engine = make_engine("")
        with pytest.raises(ValueError, match="Unsupported detector backend"):
            engine.set_detector_backend("magic")
        assert engine.detector_backend == "motion"

    def test_manual_mode_propagates_to_recorder_and_overlay_config(self):
        engine = make_engine("")
        engine.set_manual_mode(True)
        assert engine._manual_mode is True
        assert engine.manual_mode is True
        assert engine.recorder.config.manual_mode is True
        engine.set_manual_mode(False)
        assert engine.recorder.config.manual_mode is False

    def test_manual_recording_becomes_auto_stopped_when_leaving_manual_mode(self, tmp_path):
        engine = make_engine(tmp_path)
        use_fake_camera(engine)
        engine.set_manual_mode(True)
        engine._process_frame(engine.camera.read.return_value)
        engine.start_recording()
        assert engine.state.manual_recording_active is True
        engine.set_manual_mode(False)
        assert engine.state.manual_recording_active is False
        assert engine.state.inactivity_started_at is not None  # stop timer armed


class TestTimers:
    def test_timers_update_recorder_config(self):
        engine = make_engine("")
        engine.set_trigger_seconds(4)
        engine.set_stop_seconds(9)
        engine.set_segment_seconds(30)
        assert engine.recorder.config.trigger_seconds == 4.0
        assert engine.recorder.config.stop_seconds == 9.0
        assert engine.recorder.config.segment_duration_seconds == 30.0

    def test_timers_are_clamped(self):
        engine = make_engine("")
        engine.set_trigger_seconds(-5)
        engine.set_segment_seconds(0)
        assert engine.recorder.config.trigger_seconds == 0.0
        assert engine.recorder.config.segment_duration_seconds == 1.0


class TestPauseAndRecording:
    def test_pause_stops_ongoing_recording(self, tmp_path):
        engine = make_engine(tmp_path, manual_mode=True)
        use_fake_camera(engine)
        engine._process_frame(engine.camera.read.return_value)
        engine.start_recording()
        assert engine.recorder.is_recording
        engine._process_frame(engine.camera.read.return_value)
        engine.set_paused(True)
        engine._process_frame(engine.camera.read.return_value)
        assert engine.recorder.is_recording is False
        assert list(tmp_path.glob("*.mp4"))

    def test_paused_frames_are_not_recorded(self, tmp_path):
        engine = make_engine(tmp_path)
        use_fake_camera(engine)
        engine.set_paused(True)
        for _ in range(5):
            engine._process_frame(engine.camera.read.return_value)
        engine.detector.detect.assert_not_called()
        assert engine.state.activity_started_at is None

    def test_cannot_start_recording_while_paused(self):
        engine = make_engine("")
        use_fake_camera(engine)
        engine.set_paused(True)
        assert engine.start_recording() is None
        assert engine.recorder.is_recording is False

    def test_recording_starts_from_last_frame_without_preview(self, tmp_path):
        engine = make_engine(tmp_path, manual_mode=True)
        use_fake_camera(engine)
        engine.set_preview_enabled(True)
        engine._process_frame(engine.camera.read.return_value)
        engine.set_preview_enabled(False)
        engine._process_frame(engine.camera.read.return_value)
        assert engine.display_frame is None
        assert engine.start_recording() is not None

    def test_toggle_recording_round_trip(self, tmp_path):
        engine = make_engine(tmp_path, manual_mode=True)
        use_fake_camera(engine)
        engine._process_frame(engine.camera.read.return_value)
        engine.toggle_recording()
        assert engine.recorder.is_recording
        engine.toggle_recording()
        assert engine.recorder.is_recording is False
        assert engine.uploader.pending == 0  # Telegram not configured


class TestTelegramToggle:
    @pytest.fixture
    def uploader(self):
        config = dataclasses.replace(
            build_config(Settings()).telegram, bot_token="12345:ABC", chat_id="-100123"
        )
        return TelegramUploader(config)

    def test_enabled_reflects_runtime_switch(self, uploader):
        assert uploader.enabled is True
        uploader.uploads_enabled = False
        assert uploader.enabled is False

    def test_enqueue_skipped_when_switched_off(self, uploader, tmp_path):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        uploader.uploads_enabled = False
        uploader.enqueue(clip)
        assert uploader.pending == 0

    def test_successful_upload_is_counted(self, uploader, tmp_path):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        response = MagicMock()
        response.json.return_value = {"ok": True}
        with patch("requests.Session.post", return_value=response):
            uploader.enqueue(clip)
            uploader.close()
        assert uploader.uploaded == [clip]
        assert uploader.failed == []

    def test_failed_upload_is_kept_locally_and_counted(self, uploader, tmp_path):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        with patch("requests.Session.post", side_effect=OSError("offline")):
            uploader.enqueue(clip)
            uploader.close()
        assert clip.exists()
        assert uploader.failed == [clip]


class TestCommandsAndLoop:
    def test_submit_runs_command_on_loop_thread(self):
        engine = make_engine("")
        engine.submit(lambda e: e.set_manual_mode(True))
        engine._drain_commands()
        assert engine.manual_mode is True

    def test_failing_command_does_not_break_loop(self, caplog):
        engine = make_engine("")

        def boom(e):
            raise RuntimeError("nope")

        engine.submit(boom)
        engine._drain_commands()
        assert any("Command 'boom' failed" in r.message for r in caplog.records)

    def test_run_processes_frames_until_stop(self, tmp_path):
        engine = make_engine(tmp_path)
        camera = use_fake_camera(engine)
        engine._recording_config = dataclasses.replace(
            engine._recording_config, segment_duration_seconds=1e9
        )
        camera.read.side_effect = lambda: (engine.request_stop(), np.zeros((60, 80, 3), np.uint8))[1]
        engine.run()
        snapshot = engine.snapshot()
        assert snapshot.frames_processed == 1
        assert snapshot.camera_label == "Fake [0]"
        assert snapshot.frame_shape == (60, 80)
        assert engine.running is False

    def test_camera_error_is_retried_and_logged_once(self, tmp_path, caplog):
        engine = make_engine(tmp_path)
        camera = use_fake_camera(engine)
        camera.is_open = False
        attempts = []

        def failing_open():
            attempts.append(1)
            if len(attempts) == 3:
                engine.request_stop()
            raise RuntimeError("could not open camera")

        camera.open.side_effect = failing_open
        engine.run()
        assert len(attempts) == 3
        assert engine.camera_error == "could not open camera"
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        assert len(errors) == 1

    def test_commands_are_drained_while_camera_is_down(self, tmp_path):
        engine = make_engine(tmp_path)
        camera = use_fake_camera(engine)
        camera.is_open = False
        engine.submit(lambda e: e.set_manual_mode(True))

        def failing_open():
            engine.request_stop()
            raise RuntimeError("down")

        camera.open.side_effect = failing_open
        engine.run()
        assert engine.manual_mode is True


class TestSettingsRoundTrip:
    def test_apply_and_read_back(self, tmp_path):
        engine = make_engine(tmp_path)
        use_fake_camera(engine)
        engine.apply_settings(
            Settings(
                detector_backend="hog", manual_mode=True, trigger_seconds=3.5,
                stop_seconds=8, segment_seconds=20, telegram_uploads=False,
                preview_enabled=False,
            )
        )
        current = engine.current_settings()
        assert current.detector_backend == "hog"
        assert current.manual_mode is True
        assert current.trigger_seconds == 3.5
        assert current.stop_seconds == 8.0
        assert current.segment_seconds == 20.0
        assert current.telegram_uploads is False
        assert current.preview_enabled is False

    def test_selecting_same_camera_is_a_no_op(self, tmp_path):
        engine = make_engine(tmp_path)
        camera = use_fake_camera(engine)
        camera.open.reset_mock()
        engine.set_camera_source(0)
        camera.open.assert_not_called()
        assert camera.config.fallback == engine.config.camera.fallback

    def test_named_camera_keeps_fallback_index_does_not(self, tmp_path):
        engine = make_engine(tmp_path)
        camera = engine.camera  # real CameraManager
        with (
            patch("presence_recorder.camera.list_cameras", return_value=[CameraDevice(1, "iPad")]),
            patch("cv2.VideoCapture", return_value=MagicMock(isOpened=lambda: False)),
        ):
            engine.set_camera_source("iPad", fallback=True)
            assert camera.source == "iPad"
            assert camera.config.fallback == 0
            engine.set_camera_source("iPad", fallback=False)
            assert camera.config.fallback is None
            engine.set_camera_source(1, fallback=True)
            assert camera.source == 1
            assert camera.config.fallback is None

    def test_fallback_can_be_toggled_for_the_current_camera(self, tmp_path):
        engine = make_engine(tmp_path)
        camera = engine.camera
        with (
            patch("presence_recorder.camera.list_cameras", return_value=[CameraDevice(1, "iPad")]),
            patch("cv2.VideoCapture", return_value=MagicMock(isOpened=lambda: False)),
        ):
            engine.set_camera_source("iPad", fallback=True)
            engine.set_camera_source("iPad", fallback=False)
            assert camera.source == "iPad"
            assert camera.config.fallback is None
            engine.set_camera_source("iPad", fallback=True)
            assert camera.config.fallback == 0
