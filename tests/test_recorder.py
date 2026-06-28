"""Tests for presence_recorder.recorder."""

import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, PropertyMock

import pytest

from presence_recorder.config import RecordingConfig
from presence_recorder.recorder import VideoRecorder


@pytest.fixture
def recording_config():
    return RecordingConfig(
        output_dir=Path("/tmp/test_recordings"),
        trigger_seconds=2.0,
        stop_seconds=5.0,
        default_fps=20.0,
        manual_mode=False,
        segment_duration_seconds=15.0,
    )


@pytest.fixture
def mock_video_writer():
    """Create a mock cv2.VideoWriter that reports isOpened() as True."""
    writer = MagicMock()
    writer.isOpened.return_value = True
    return writer


@pytest.fixture
def recorder(recording_config):
    return VideoRecorder(recording_config)


class TestVideoRecorderInitialState:
    def test_not_recording_initially(self, recorder):
        assert recorder.is_recording is False

    def test_output_path_none_initially(self, recorder):
        assert recorder.output_path is None

    def test_segment_start_time_none_initially(self, recorder):
        assert recorder.segment_start_time is None


class TestVideoRecorderStart:
    def test_start_sets_segment_start_time(self, recorder, mock_video_writer):
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            path = recorder.start(frame_shape, fps)

        assert recorder.is_recording is True
        assert path is not None
        assert path.suffix == ".mp4"
        assert recorder.segment_start_time is not None
        assert isinstance(recorder.segment_start_time, float)

    def test_start_returns_existing_path_if_already_recording(self, recorder, mock_video_writer):
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            first_path = recorder.start(frame_shape, fps)
            second_path = recorder.start(frame_shape, fps)

        assert first_path == second_path
        assert recorder.is_recording is True

    def test_start_creates_output_dir(self, recorder, mock_video_writer, tmp_path):
        recorder.config = RecordingConfig(
            output_dir=tmp_path / "nested" / "dir",
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=15.0,
        )
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            path = recorder.start(frame_shape, fps)

        assert (tmp_path / "nested" / "dir").exists()
        assert path.parent == tmp_path / "nested" / "dir"

    def test_start_raises_on_failure(self, recorder):
        """When no codec works, start should raise RuntimeError."""
        failing_writer = MagicMock()
        failing_writer.isOpened.return_value = False

        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=failing_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            with pytest.raises(RuntimeError, match="Failed to create a video writer"):
                recorder.start(frame_shape, fps)

        assert recorder.is_recording is False


class TestVideoRecorderStop:
    def test_stop_resets_segment_start_time(self, recorder, mock_video_writer):
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)

        assert recorder.segment_start_time is not None

        completed = recorder.stop()
        assert recorder.segment_start_time is None
        assert completed is not None

    def test_stop_returns_none_when_not_recording(self, recorder):
        completed = recorder.stop()
        assert completed is None

    def test_stop_clears_state(self, recorder, mock_video_writer):
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)

        recorder.stop()
        assert recorder.is_recording is False
        assert recorder.output_path is None


class TestVideoRecorderSegmentRotation:
    def test_should_rotate_false_when_not_recording(self, recorder):
        assert recorder.should_rotate_segment(100.0) is False

    def test_should_rotate_false_when_segment_not_expired(self, recorder, mock_video_writer):
        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)

        # Immediately check - should not need rotation
        now = recorder.segment_start_time + 1.0  # 1 second elapsed
        assert recorder.should_rotate_segment(now) is False

    def test_should_rotate_true_when_segment_expired(self, recorder, mock_video_writer):
        recorder.config = RecordingConfig(
            output_dir=Path("/tmp/test"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=0.05,  # 50ms for fast test
        )

        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)

        # Wait for segment to expire
        time.sleep(0.06)
        now = time.monotonic()
        assert recorder.should_rotate_segment(now) is True

    def test_rotate_segment_returns_completed_path(self, recorder, mock_video_writer):
        recorder.config = RecordingConfig(
            output_dir=Path("/tmp/test"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=0.05,
        )

        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)
            original_path = recorder.output_path

            time.sleep(0.06)
            completed_path = recorder.rotate_segment(frame_shape, fps)

        # Should return the completed segment path
        assert completed_path is not None
        assert completed_path == original_path

        # A new segment should be recording (new output path, different from completed)
        assert recorder.is_recording is True
        assert recorder.output_path is not None
        assert recorder.output_path != completed_path

    def test_rotate_segment_resets_timer(self, recorder, mock_video_writer):
        recorder.config = RecordingConfig(
            output_dir=Path("/tmp/test"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=0.05,
        )

        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)
            old_segment_start = recorder.segment_start_time

            time.sleep(0.06)
            recorder.rotate_segment(frame_shape, fps)

        # New segment start time should be after old one
        assert recorder.segment_start_time is not None
        assert recorder.segment_start_time > old_segment_start

    def test_multiple_rotations(self, recorder, mock_video_writer):
        recorder.config = RecordingConfig(
            output_dir=Path("/tmp/test"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=0.03,  # 30ms for fast test
        )

        frame_shape = (480, 640, 3)
        fps = 20.0

        paths = []
        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            recorder.start(frame_shape, fps)
            paths.append(recorder.output_path)

            # Rotate twice
            for i in range(2):
                time.sleep(0.04)
                p = recorder.rotate_segment(frame_shape, fps)
                assert p is not None
                paths.append(p)

        # Each rotation should return a path (the completed segment)
        assert len(paths) == 3
        # All completed paths should be valid (non-None)
        assert all(p is not None for p in paths)
        # Recorder should still be recording after all rotations
        assert recorder.is_recording is True

    def test_should_rotate_uses_config_duration(self, recorder, mock_video_writer):
        """Test that segment_duration_seconds from config is respected."""
        custom_config = RecordingConfig(
            output_dir=Path("/tmp/test"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=30.0,  # 30 seconds
        )
        custom_recorder = VideoRecorder(custom_config)

        frame_shape = (480, 640, 3)
        fps = 20.0

        with (
            patch("cv2.VideoWriter", return_value=mock_video_writer),
            patch("cv2.VideoWriter_fourcc", return_value=0),
        ):
            custom_recorder.start(frame_shape, fps)

        # 25 seconds elapsed - should NOT rotate yet
        now = custom_recorder.segment_start_time + 25.0
        assert custom_recorder.should_rotate_segment(now) is False

        # 31 seconds elapsed - SHOULD rotate
        now = custom_recorder.segment_start_time + 31.0
        assert custom_recorder.should_rotate_segment(now) is True
