"""Several cameras at once: the hub, the camera settings and the Telegram commands."""

import dataclasses
import time
from unittest.mock import MagicMock

import numpy as np

from presence_recorder.app import ActivityRecorderApp, NullFrontend
from presence_recorder.config import MAX_CAMERAS, build_camera_setups, build_config
from presence_recorder.hub import RecorderHub
from presence_recorder.settings import CameraSlot, Settings, load_settings, save_settings
from presence_recorder.hub import CameraChannel

FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


def fake_camera(engine, label="Fake"):
    """Replace the engine's camera with one that always returns frames."""
    camera = engine.camera = MagicMock()
    camera.is_open = True
    camera.source = engine.config.camera.source
    camera.config = engine.config.camera
    camera.describe.return_value = label
    camera.get_fps.return_value = 20.0
    camera.read.side_effect = lambda: (time.sleep(0.01), FRAME)[1]
    camera.open.return_value = None
    return camera


def make_channel(tmp_path, name, source):
    """A camera channel whose engine reads frames from a fake camera."""
    setup = build_camera_setups(Settings(cameras=[CameraSlot(name, source)]))[0]
    config = dataclasses.replace(
        setup.config,
        camera=dataclasses.replace(setup.config.camera, reconnect_delay_seconds=0.0),
        recording=dataclasses.replace(
            setup.config.recording, output_dir=tmp_path / setup.config.recording.output_dir.name
        ),
    )
    engine = ActivityRecorderApp(config, NullFrontend(), label=name)
    fake_camera(engine, f"{name} cam")
    return CameraChannel(name, engine)


def make_hub(tmp_path, cameras):
    """cameras: list of (name, source)."""
    return RecorderHub(
        [make_channel(tmp_path, name, source) for name, source in cameras], owns_services=False
    )


def test_each_camera_records_in_its_own_folder(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    try:
        hub.start()
        time.sleep(0.4)
        for channel in hub.channels:
            channel.engine.submit(lambda e: e.toggle_recording())
        time.sleep(0.8)
        for channel in hub.channels:
            channel.engine.submit(lambda e: e.toggle_recording())
        time.sleep(0.5)
    finally:
        hub.close(timeout=5)
    for name in ("salotto", "cucina"):
        assert list((tmp_path / name).glob("*.mp4")), name
    assert not list(tmp_path.glob("*.mp4"))  # nothing in the common folder


def test_only_the_active_camera_is_toggled(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    hub.channels[1].engine._manual_mode = True
    hub.channels[1].engine._last_frame = FRAME
    assert hub.active.name == "salotto"
    assert hub.set_active("cucina")
    assert hub.active.engine is hub.channels[1].engine
    hub.toggle_recording()
    hub.channels[1].engine._drain_commands()
    assert hub.channels[1].engine.recorder.is_recording
    hub.channels[0].engine._drain_commands()
    assert not hub.channels[0].engine.recorder.is_recording
    hub.cycle_active()
    assert hub.active.name == "salotto"
    assert hub.index_of("CUCINA") == 1


def test_switches_go_to_every_camera(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    hub.set_manual_mode(True)
    hub.set_detector_backend("hog")
    hub.set_trigger_seconds(4)
    for channel in hub.channels:
        channel.engine._drain_commands()
        assert channel.engine.manual_mode is True
        assert channel.engine.detector_backend == "hog"
        assert channel.engine.snapshot().trigger_seconds == 4


def test_clip_requests_by_camera_name(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    for channel in hub.channels:
        channel.engine._manual_mode = False
        channel.engine._last_frame = FRAME
    assert "No camera called 'ingresso'" in hub.record_clip(20, camera="ingresso")
    answer = hub.record_clip(20, camera="salotto")
    assert "Recording after 20s" in answer
    assert hub.channels[0].engine.clip_active
    assert not hub.channels[1].engine.clip_active
    hub.cancel_clip()
    hub.channels[0].engine._drain_commands()
    assert not hub.channels[0].engine.clip_active


def test_clip_without_camera_records_from_all(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    for channel in hub.channels:
        channel.engine._last_frame = FRAME
    answer = hub.record_clip(5, camera=None)
    assert answer.count("Recording after 5s") == 2
    assert "salotto:" in answer and "cucina:" in answer


def test_add_remove_and_rename_cameras(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0")])
    assert hub.add_camera("", "1").startswith("Give the camera a name")
    assert "already exists" in hub.add_camera("salotto", "1")
    assert hub.add_camera("cucina", "").startswith("Choose a device")
    assert hub.add_camera("!!!", "1").startswith("The camera name needs")
    assert hub.add_camera("cucina", "http://192.168.1.50:4747/video") is None
    assert [c.name for c in hub.channels] == ["salotto", "cucina"]
    assert hub.channels[1].engine.config.camera.source == "http://192.168.1.50:4747/video"
    assert hub.channels[1].engine.camera.source == "http://192.168.1.50:4747/video"
    assert hub.channels[1].output_dir.name == "cucina"

    assert hub.rename_camera("salotto", "salotto") is None
    assert "already exists" in hub.rename_camera("salotto", "cucina")
    assert hub.rename_camera("salotto", "Soggiorno") is None
    assert hub.active.name == "Soggiorno"
    assert hub.active.output_dir.name == "soggiorno"
    assert hub.rename_camera("salotto", "Altro").startswith("No camera called")

    while len(hub.channels) < MAX_CAMERAS:
        assert hub.add_camera(f"cam{len(hub.channels)}", "0") is None
    assert hub.add_camera("troppa", "0").startswith(f"At most {MAX_CAMERAS}")

    assert hub.remove_camera("cucina") is True
    assert hub.remove_camera("cucina") is False
    assert hub.remove_camera("nonesta") is False
    while len(hub.channels) > 1:
        hub.remove_camera(hub.channels[-1].name)
    assert hub.remove_camera(hub.channels[0].name) is False  # the last one stays


def test_status_lists_every_camera(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    text = hub.status_text()
    assert "watching 2 camera(s)" in text
    assert "salotto: idle, watching for activity" in text
    assert "cucina: idle, watching for activity" in text
    assert "On-demand clip: -" in text


def test_current_settings_round_trip(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "iPad"), ("cucina", "http://192.168.1.50:4747/video")])
    settings = hub.current_settings()
    assert [(s.name, s.source) for s in settings.cameras] == [
        ("salotto", "iPad"),
        ("cucina", "http://192.168.1.50:4747/video"),
    ]
    assert settings.cameras[0].fallback is True
    hub.set_manual_mode(True)
    hub.channels[0].engine._drain_commands()
    assert hub.current_settings().manual_mode is True
    hub.set_manual_mode(False)
    hub.channels[0].engine._drain_commands()


def test_apply_settings_keeps_matching_cameras(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0"), ("cucina", "1")])
    hub.apply_settings(
        Settings(
            cameras=[CameraSlot("salotto", "2"), CameraSlot("ingresso", "3")], manual_mode=True
        )
    )
    assert [c.name for c in hub.channels] == ["salotto", "ingresso"]
    hub.channels[0].engine._drain_commands()
    assert hub.channels[0].engine.camera.set_source.call_args.args[0] == 2
    for channel in hub.channels:
        channel.engine._drain_commands()  # the switches are queued after the camera list
        assert channel.engine.manual_mode is True


def test_clip_finished_notice_names_the_camera(tmp_path):
    hub = make_hub(tmp_path, [("salotto", "0")])
    engine = hub.active.engine
    engine._manual_mode = False
    engine._last_frame = FRAME
    engine.record_clip(1, reply_to=42)
    engine.state.recording_started_at = time.monotonic()
    engine._clip_segments = 1
    engine._finish_clip(None)
    text, chat_id = hub.notifications.get_nowait()
    assert text == "[salotto] Clip finished: 1 segment(s) kept on the Mac."
    assert chat_id == 42
