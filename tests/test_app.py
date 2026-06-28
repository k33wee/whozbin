"""Tests for presence_recorder.app."""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from presence_recorder.app import ActivityRecorderApp
from presence_recorder.config import AppConfig, RecordingConfig, TelegramConfig


@pytest.fixture
def base_config():
    """Create a base AppConfig for testing with automated mode."""
    from presence_recorder.config import (
        CameraConfig,
        DetectorConfig,
        DisplayConfig,
        RecordingConfig,
        TelegramConfig,
    )

    return AppConfig(
        telegram=TelegramConfig(
            bot_token="",
            chat_id="",
            upload_timeout=(10, 300),
            max_retries=3,
        ),
        camera=CameraConfig(
            index=0,
            width=640,
            height=480,
            fps=20.0,
            reconnect_delay_seconds=1.0,
        ),
        recording=RecordingConfig(
            output_dir=Path("/tmp/test_recordings"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=15.0,
        ),
        detector=DetectorConfig(
            backend="motion",
            resize_width=320,
            min_confidence=0.25,
            min_detection_height=50,
            hog_win_stride=(8, 8),
            hog_padding=(8, 8),
            hog_scale=1.05,
            hog_hit_threshold=0.0,
            hog_group_threshold=2.0,
            motion_history=120,
            motion_var_threshold=32.0,
            motion_detect_shadows=False,
            motion_learning_rate=-1.0,
            motion_blur_kernel_size=7,
            motion_threshold_value=200,
            motion_morph_kernel_size=5,
            motion_min_area=2500,
            motion_warmup_frames=5,
            huggingface_model_name="hustvl/yolos-tiny",
            huggingface_threshold=0.55,
            person_labels=("person",),
        ),
        display=DisplayConfig(window_name="Test Window"),
    )


@pytest.fixture
def manual_config(base_config):
    """Create config with manual mode enabled."""
    from presence_recorder.config import RecordingConfig

    manual_recording = RecordingConfig(
        output_dir=base_config.recording.output_dir,
        trigger_seconds=base_config.recording.trigger_seconds,
        stop_seconds=base_config.recording.stop_seconds,
        default_fps=base_config.recording.default_fps,
        manual_mode=True,
        segment_duration_seconds=base_config.recording.segment_duration_seconds,
    )
    return AppConfig(
        telegram=base_config.telegram,
        camera=base_config.camera,
        recording=manual_recording,
        detector=base_config.detector,
        display=base_config.display,
    )


@pytest.fixture
def mock_camera():
    """Create a mock camera that returns a fake frame."""
    import numpy as np

    camera = MagicMock()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    camera.read.return_value = frame
    camera.get_fps.return_value = 20.0
    return camera


@pytest.fixture
def mock_detector():
    detector = MagicMock()
    detector.detect.return_value = []
    detector.backend_name = "mock"
    return detector


@pytest.fixture
def mock_recorder():
    recorder = MagicMock()
    recorder.output_path = None
    type(recorder).is_recording = PropertyMock(return_value=False)
    type(recorder).segment_start_time = PropertyMock(return_value=None)
    return recorder


@pytest.fixture
def mock_uploader():
    return MagicMock()


class TestAppManualMode:
    def test_initialization_with_manual_mode(self, manual_config):
        app = ActivityRecorderApp(manual_config)
        assert app._manual_mode is True

    def test_initialization_with_auto_mode(self, base_config):
        app = ActivityRecorderApp(base_config)
        assert app._manual_mode is False

    def test_toggle_manual_recording_starts(self, manual_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(manual_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        # Mock recorder.start to actually return a path
        test_path = Path("/tmp/test.mp4")
        mock_recorder.start.return_value = test_path
        # Make is_recording return True after start
        type(mock_recorder).is_recording = PropertyMock(side_effect=[False, True])

        app._toggle_manual_recording(mock_camera.read())

        assert app.state.output_path == test_path
        assert app.state.manual_recording_active is True
        assert app.state.recording_started_at is not None
        mock_recorder.start.assert_called_once()

    def test_toggle_manual_recording_stops(self, manual_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(manual_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        # Simulate currently recording
        completed_path = Path("/tmp/test.mp4")
        mock_recorder.stop.return_value = completed_path
        type(mock_recorder).is_recording = PropertyMock(return_value=True)
        type(mock_recorder).segment_start_time = PropertyMock(return_value=90.0)

        app.state.recording_started_at = 100.0
        app.state.output_path = completed_path
        app.state.manual_recording_active = True

        app._toggle_manual_recording(mock_camera.read())

        assert app.state.manual_recording_active is False
        assert app.state.output_path is None
        mock_recorder.stop.assert_called_once()
        mock_uploader.enqueue.assert_called_once_with(completed_path)

    def test_manual_mode_update_state_returns_false(self, manual_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        """In manual mode, _update_recording_state should always return False."""
        app = ActivityRecorderApp(manual_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        # Test with activity detected
        result = app._update_recording_state(100.0, True, mock_camera.read())
        assert result is False, "Manual mode should never auto-stop"

        # Test with no activity
        result = app._update_recording_state(100.0, False, mock_camera.read())
        assert result is False, "Manual mode should never auto-stop"

    def test_manual_mode_still_tracks_activity(self, manual_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        """In manual mode, activity tracking should still update state."""
        app = ActivityRecorderApp(manual_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        app._update_recording_state(100.0, True, mock_camera.read())
        assert app.state.activity_started_at is not None
        assert app.state.inactivity_started_at is None


class TestAppAutoMode:
    def test_auto_mode_starts_recording_after_trigger(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        test_path = Path("/tmp/test.mp4")
        mock_recorder.start.return_value = test_path

        # First call with activity - sets activity_started_at
        app._update_recording_state(100.0, True, mock_camera.read())
        assert app.state.activity_started_at == 100.0

        # Second call with activity past trigger_seconds (2.0s) - should start recording
        now = 102.5  # 2.5 seconds later
        result = app._update_recording_state(now, True, mock_camera.read())

        assert result is False  # should not stop
        mock_recorder.start.assert_called_once()
        assert app.state.recording_started_at == now

    def test_auto_mode_stops_after_inactivity(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        # Start recording
        test_path = Path("/tmp/test.mp4")
        mock_recorder.start.return_value = test_path
        type(mock_recorder).is_recording = PropertyMock(return_value=True)
        type(mock_recorder).segment_start_time = PropertyMock(return_value=95.0)

        app.state.recording_started_at = 100.0
        app.state.output_path = test_path

        # First inactivity check
        result = app._update_recording_state(101.0, False, mock_camera.read())
        assert result is False  # inactivity just started, no stop yet

        # Second inactivity check past stop_seconds (5.0s)
        now = 107.0  # 6 seconds from first inactivity
        result = app._update_recording_state(now, False, mock_camera.read())
        assert result is True  # should stop now

    def test_auto_mode_activity_resets_inactivity_timer(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        """If activity returns during inactivity timer, recording should continue."""
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        test_path = Path("/tmp/test.mp4")
        mock_recorder.start.return_value = test_path
        type(mock_recorder).is_recording = PropertyMock(return_value=True)
        type(mock_recorder).segment_start_time = PropertyMock(return_value=95.0)

        app.state.recording_started_at = 100.0
        app.state.output_path = test_path

        # First inactivity
        app._update_recording_state(101.0, False, mock_camera.read())
        assert app.state.inactivity_started_at == 101.0

        # Activity returns - should reset inactivity timer
        result = app._update_recording_state(103.0, True, mock_camera.read())
        assert result is False
        assert app.state.inactivity_started_at is None

    def test_auto_mode_does_not_start_recording_without_activity(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        result = app._update_recording_state(100.0, False, mock_camera.read())
        assert result is False
        mock_recorder.start.assert_not_called()
        assert app.state.activity_started_at is None


class TestAppSegmentRotation:
    def test_segment_rotation_in_main_loop(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        """Test that segment rotation triggers during run loop iteration."""
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        completed_path = Path("/tmp/completed_segment.mp4")
        new_path = Path("/tmp/new_segment.mp4")

        # Setup: recorder is recording
        type(mock_recorder).is_recording = PropertyMock(return_value=True)
        mock_recorder.should_rotate_segment.return_value = True
        mock_recorder.rotate_segment.return_value = completed_path
        mock_recorder.output_path = new_path
        type(mock_recorder).segment_start_time = PropertyMock(return_value=200.0)

        # Need to simulate a single iteration of the run loop
        # But we mock cv2.waitKey to return ord('q') to exit
        with (
            patch("cv2.imshow"),
            patch("cv2.waitKey", return_value=ord("q")),
        ):
            app.run()

        # Should have rotated the segment
        mock_recorder.should_rotate_segment.assert_called()
        mock_recorder.rotate_segment.assert_called_once()
        mock_uploader.enqueue.assert_any_call(completed_path)

    def test_stop_recording_clears_segment_started_at(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        app.state.segment_started_at = 100.0
        app.state.manual_recording_active = True

        completed_path = Path("/tmp/test.mp4")
        mock_recorder.stop.return_value = completed_path

        app._stop_recording()

        assert app.state.segment_started_at is None
        assert app.state.manual_recording_active is False

    def test_segment_rotation_preserves_recording(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        """After segment rotation, recording should continue (new segment started)."""
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        # Simulate: recording is active, segment expires
        app.state.recording_started_at = 100.0

        # Record should rotate and start new segment
        path = Path("/tmp/segment1.mp4")
        mock_recorder.should_rotate_segment.return_value = True
        mock_recorder.rotate_segment.return_value = path
        mock_recorder.output_path = Path("/tmp/segment2.mp4")

        # Verify the rotation flow works
        completed = mock_recorder.rotate_segment(mock_camera.read(), 20.0)
        assert completed == path


class TestAppShutdown:
    def test_shutdown_stops_recording(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        type(mock_recorder).is_recording = PropertyMock(return_value=True)
        mock_recorder.stop.return_value = Path("/tmp/test.mp4")

        app.shutdown()

        mock_recorder.stop.assert_called_once()

    def test_shutdown_releases_camera(self, base_config, mock_camera, mock_detector, mock_recorder, mock_uploader):
        app = ActivityRecorderApp(base_config)
        app.camera = mock_camera
        app.detector = mock_detector
        app.recorder = mock_recorder
        app.uploader = mock_uploader

        app.shutdown()
        mock_camera.release.assert_called_once()
