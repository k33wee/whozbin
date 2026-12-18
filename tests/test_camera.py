"""Tests for presence_recorder.camera (no real device needed)."""

from unittest.mock import MagicMock, patch

import pytest

from presence_recorder.camera import CameraError, CameraManager
from presence_recorder.config import CameraConfig
from presence_recorder.devices import CameraDevice

DEVICES = [CameraDevice(0, "FaceTime HD Camera"), CameraDevice(1, "iPad")]


def make_manager(source=None, fallback=None):
    config = CameraConfig(
        index=0, width=640, height=480, fps=20.0, reconnect_delay_seconds=0.0,
        source=source, fallback=fallback,
    )
    return CameraManager(config)


def fake_capture():
    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.read.return_value = (True, MagicMock())
    return capture


class TestSourceResolution:
    def test_named_source_resolves_to_opencv_index(self):
        manager = make_manager("iPad", fallback=0)
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES),
            patch("cv2.VideoCapture", return_value=fake_capture()) as capture,
        ):
            manager.open()
        assert capture.call_args.args[0] == 1
        assert manager.active_label == "iPad [1]"
        assert manager.using_fallback is False
        assert manager.describe() == "iPad [1]"

    def test_missing_named_source_falls_back_to_default_camera(self):
        manager = make_manager("iPad", fallback=0)
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES[:1]),
            patch("cv2.VideoCapture", return_value=fake_capture()) as capture,
        ):
            manager.open()
        assert capture.call_count == 1  # only the fallback is tried, the iPad is not listed
        assert capture.call_args.args[0] == 0
        assert manager.using_fallback is True
        assert "fallback" in manager.describe()

    def test_missing_named_source_without_fallback_raises(self):
        manager = make_manager("iPad")
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES[:1]),
            pytest.raises(CameraError, match="iPad"),
        ):
            manager.open()

    def test_default_source_is_the_index(self):
        manager = make_manager()
        assert manager.source == 0
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES),
            patch("cv2.VideoCapture", return_value=fake_capture()) as capture,
        ):
            manager.open()
        assert capture.call_args.args[0] == 0

    def test_numeric_string_source(self):
        manager = make_manager("1")
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES),
            patch("cv2.VideoCapture", return_value=fake_capture()) as capture,
        ):
            manager.open()
        assert capture.call_args.args[0] == 1
        assert manager.active_label == "iPad [1]"

    def test_url_source_uses_ffmpeg_backend(self):
        manager = make_manager("rtsp://192.168.1.5/stream")
        with patch("cv2.VideoCapture", return_value=fake_capture()) as capture:
            manager.open()
        assert capture.call_args.args[0] == "rtsp://192.168.1.5/stream"

    def test_set_source_reopens_on_next_read(self):
        manager = make_manager("iPad", fallback=0)
        with (
            patch("presence_recorder.camera.list_cameras", return_value=DEVICES),
            patch("cv2.VideoCapture", return_value=fake_capture()) as capture,
        ):
            manager.open()
            manager.set_source(0, fallback=None)
            assert manager.is_open is False
            manager.read()
        assert capture.call_args.args[0] == 0
        assert manager.config.fallback is None


class TestReadFailures:
    def test_read_returns_frame(self):
        manager = make_manager()
        capture = fake_capture()
        with patch("cv2.VideoCapture", return_value=capture):
            manager.open()
            assert manager.read() is capture.read.return_value[1]

    def test_read_raises_after_one_failed_reconnect(self):
        manager = make_manager()
        capture = fake_capture()
        frame = MagicMock()
        # open probe ok, read fails, reconnect probe ok, read fails again
        capture.read.side_effect = [(True, frame), (False, None), (True, frame), (False, None)]
        with (
            patch("cv2.VideoCapture", return_value=capture),
            pytest.raises(CameraError, match="frame read still failed"),
        ):
            manager.open()
            manager.read()
        assert manager.is_open is False

    def test_open_failure_collects_errors(self):
        manager = make_manager("iPad")
        with (
            patch("presence_recorder.camera.list_cameras", return_value=[]),
            patch("cv2.VideoCapture", return_value=fake_capture()),
            pytest.raises(CameraError, match="iPad"),
        ):
            manager.open()
