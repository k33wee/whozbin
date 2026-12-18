"""Tests for presence_recorder.devices."""

from presence_recorder.devices import CameraDevice, find_camera, is_network_source, parse_avfoundation_listing

LISTING = """[AVFoundation indev @ 0x7cc7018180] AVFoundation video devices:
[AVFoundation indev @ 0x7cc7018180] [0] FaceTime HD Camera  [uid:1FD4B3A2-236E-492B-8CE5-255DD288CE50]
[AVFoundation indev @ 0x7cc7018180] [1] Capture screen 0
[AVFoundation indev @ 0x7cc7018180] [2] iPad  [uid:ABCD-1234]
[AVFoundation indev @ 0x7cc7018180] AVFoundation audio devices:
[AVFoundation indev @ 0x7cc7018180] [0] MacBook Pro Microphone
"""


class TestParseListing:
    def test_screens_are_dropped_and_indices_renumbered(self):
        # OpenCV only counts real video devices, so the iPad is index 1, not 2.
        devices = parse_avfoundation_listing(LISTING)
        assert devices == [
            CameraDevice(0, "FaceTime HD Camera"),
            CameraDevice(1, "iPad"),
        ]

    def test_empty_listing(self):
        assert parse_avfoundation_listing("nothing here") == []


class TestFindCamera:
    DEVICES = [CameraDevice(0, "FaceTime HD Camera"), CameraDevice(1, "iPad Pro")]

    def test_exact_name_wins(self):
        assert find_camera("ipad pro", self.DEVICES).index == 1

    def test_substring(self):
        assert find_camera("iPad", self.DEVICES).index == 1

    def test_unknown(self):
        assert find_camera("GoPro", self.DEVICES) is None


def test_is_network_source():
    assert is_network_source("rtsp://host/stream") is True
    assert is_network_source("iPad") is False
    assert is_network_source(0) is False
