"""Tests for presence_recorder.overlay."""

from pathlib import Path
from unittest.mock import patch

import pytest

from presence_recorder.config import RecordingConfig
from presence_recorder.models import Detection, RecorderState
from presence_recorder.overlay import draw_overlay


@pytest.fixture
def auto_recording_config():
    return RecordingConfig(
        output_dir=Path("recordings"),
        trigger_seconds=2.0,
        stop_seconds=5.0,
        default_fps=20.0,
        manual_mode=False,
        segment_duration_seconds=15.0,
    )


@pytest.fixture
def manual_recording_config():
    return RecordingConfig(
        output_dir=Path("recordings"),
        trigger_seconds=2.0,
        stop_seconds=5.0,
        default_fps=20.0,
        manual_mode=True,
        segment_duration_seconds=15.0,
    )


@pytest.fixture
def frame():
    import numpy as np
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestOverlayManualMode:
    def test_shows_manual_mode_when_idle(self, frame, manual_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, False, 100.0, manual_recording_config)

        # Check that manual mode hint is rendered
        manual_hints = [
            call for call in mock_put_text.call_args_list
            if "MANUAL" in str(call[0][1]) and "press 'r'" in str(call[0][1])
        ]
        assert len(manual_hints) > 0, "Should show manual mode hint when idle"

    def test_shows_manual_mode_when_recording(self, frame, manual_recording_config):
        state = RecorderState(
            recording_started_at=90.0,
            segment_started_at=95.0,
            manual_recording_active=True,
        )

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, manual_recording_config)

        # Should show manual recording active
        manual_hints = [
            call for call in mock_put_text.call_args_list
            if "MANUAL" in str(call[0][1]) and "press 'r'" in str(call[0][1])
        ]
        assert len(manual_hints) > 0, "Should show manual mode hint when recording"

    def test_shows_auto_mode(self, frame, auto_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, False, 100.0, auto_recording_config)

        # Check AUTO mode is shown
        auto_texts = [
            call for call in mock_put_text.call_args_list
            if "[AUTO]" in str(call[0][1])
        ]
        assert len(auto_texts) > 0, "Should show AUTO mode indicator"


class TestOverlaySegmentInfo:
    def test_shows_segment_duration_when_recording(self, frame, auto_recording_config):
        state = RecorderState(
            recording_started_at=85.0,
            segment_started_at=95.0,  # 5 seconds ago
        )

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        segment_texts = [
            call for call in mock_put_text.call_args_list
            if "Segment" in str(call[0][1])
        ]
        assert len(segment_texts) > 0, "Should show segment info when recording"
        # 100.0 - 95.0 = 5.0s segment duration
        assert "5.0s" in str(segment_texts[0][0])

    def test_shows_segment_remaining_time(self, frame, auto_recording_config):
        state = RecorderState(
            recording_started_at=85.0,
            segment_started_at=95.0,  # 5 seconds elapsed, 10 remaining
        )

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        segment_texts = [
            call for call in mock_put_text.call_args_list
            if "next in" in str(call[0][1])
        ]
        assert len(segment_texts) > 0, "Should show remaining segment time"
        # 15.0 - 5.0 = 10.0s remaining
        assert "10.0" in str(segment_texts[0][0])

    def test_no_segment_info_when_not_recording(self, frame, auto_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, False, 100.0, auto_recording_config)

        segment_texts = [
            call for call in mock_put_text.call_args_list
            if "Segment" in str(call[0][1])
        ]
        assert len(segment_texts) == 0, "Should not show segment info when not recording"

    def test_no_segment_info_when_segment_started_at_none(self, frame, auto_recording_config):
        """When recording but segment_started_at is somehow None."""
        state = RecorderState(
            recording_started_at=85.0,
            segment_started_at=None,
        )

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        segment_texts = [
            call for call in mock_put_text.call_args_list
            if "Segment" in str(call[0][1])
        ]
        assert len(segment_texts) == 0, "Should not show segment info when start time is None"


class TestOverlayRecordingState:
    def test_shows_recording_yes(self, frame, auto_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        recording_texts = [
            call for call in mock_put_text.call_args_list
            if "Recording: YES" in str(call[0][1])
        ]
        assert len(recording_texts) > 0

    def test_shows_recording_no(self, frame, auto_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, False, 100.0, auto_recording_config)

        recording_texts = [
            call for call in mock_put_text.call_args_list
            if "Recording: NO" in str(call[0][1])
        ]
        assert len(recording_texts) > 0

    def test_shows_recording_duration(self, frame, auto_recording_config):
        state = RecorderState(recording_started_at=90.0)

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        duration_texts = [
            call for call in mock_put_text.call_args_list
            if "Recording duration: 10.0s" in str(call[0][1])
        ]
        assert len(duration_texts) > 0

    def test_shows_inactivity_timer(self, frame, auto_recording_config):
        state = RecorderState(
            recording_started_at=90.0,
            inactivity_started_at=97.0,
        )

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        stop_texts = [
            call for call in mock_put_text.call_args_list
            if "Stop in" in str(call[0][1])
        ]
        assert len(stop_texts) > 0
        # 5.0 - (100.0 - 97.0) = 2.0s remaining
        assert "2.0s" in str(stop_texts[0][0])

    def test_shows_waiting_for_activity(self, frame, auto_recording_config):
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, False, 100.0, auto_recording_config)

        waiting = [
            call for call in mock_put_text.call_args_list
            if "waiting for activity" in str(call[0][1])
        ]
        assert len(waiting) > 0

    def test_detected_regions_count(self, frame, auto_recording_config):
        detections = [
            Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.9),
            Detection(x1=20, y1=20, x2=40, y2=40, confidence=0.8),
        ]
        state = RecorderState()

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, detections, state, False, 100.0, auto_recording_config)

        regions_texts = [
            call for call in mock_put_text.call_args_list
            if "Detected regions: 2" in str(call[0][1])
        ]
        assert len(regions_texts) > 0

    def test_shows_stop_timer_idle_when_no_inactivity(self, frame, auto_recording_config):
        state = RecorderState(recording_started_at=90.0)

        with patch("cv2.putText") as mock_put_text:
            draw_overlay(frame, [], state, True, 100.0, auto_recording_config)

        idle_texts = [
            call for call in mock_put_text.call_args_list
            if "Stop timer: idle" in str(call[0][1])
        ]
        assert len(idle_texts) > 0
