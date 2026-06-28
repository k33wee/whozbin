"""Tests for presence_recorder.models."""

from pathlib import Path

from presence_recorder.models import Detection, RecorderState


class TestRecorderState:
    def test_default_values(self):
        state = RecorderState()
        assert state.activity_started_at is None
        assert state.inactivity_started_at is None
        assert state.recording_started_at is None
        assert state.output_path is None
        assert state.manual_recording_active is False
        assert state.segment_started_at is None

    def test_manual_recording_active_type(self):
        state = RecorderState()
        assert isinstance(state.manual_recording_active, bool)

    def test_manual_recording_active_can_be_set(self):
        state = RecorderState()
        state.manual_recording_active = True
        assert state.manual_recording_active is True

    def test_segment_started_at_can_be_set(self):
        state = RecorderState()
        state.segment_started_at = 123.45
        assert state.segment_started_at == 123.45

    def test_segment_started_can_be_reset_to_none(self):
        state = RecorderState()
        state.segment_started_at = 123.45
        state.segment_started_at = None
        assert state.segment_started_at is None

    def test_output_path_can_be_set(self):
        state = RecorderState()
        p = Path("/tmp/test.mp4")
        state.output_path = p
        assert state.output_path == p

    def test_all_fields_set(self):
        state = RecorderState(
            activity_started_at=1.0,
            inactivity_started_at=2.0,
            recording_started_at=3.0,
            output_path=Path("/tmp/test.mp4"),
            manual_recording_active=True,
            segment_started_at=4.0,
        )
        assert state.activity_started_at == 1.0
        assert state.inactivity_started_at == 2.0
        assert state.recording_started_at == 3.0
        assert state.output_path == Path("/tmp/test.mp4")
        assert state.manual_recording_active is True
        assert state.segment_started_at == 4.0


class TestDetection:
    def test_creation(self):
        d = Detection(x1=10, y1=20, x2=100, y2=200, confidence=0.95, label="person")
        assert d.x1 == 10
        assert d.y1 == 20
        assert d.x2 == 100
        assert d.y2 == 200
        assert d.confidence == 0.95
        assert d.label == "person"

    def test_default_label(self):
        d = Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.5)
        assert d.label == "activity"

    def test_is_frozen(self):
        d = Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.5)
        import pytest

        with pytest.raises(AttributeError):
            d.x1 = 100  # type: ignore
