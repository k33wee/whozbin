"""Tests for the Textual dashboard, driven headlessly with a fake camera."""

import asyncio
import dataclasses
import json
import time
from unittest.mock import MagicMock

import numpy as np
from textual.widgets import Button, Input, Select, Static, TabbedContent

from presence_recorder.app import ActivityRecorderApp
from presence_recorder.config import build_config
from presence_recorder.settings import Settings
from presence_recorder.tui.app import NO_SOURCE, WhozbinDashboard

FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


def make_engine(tmp_path):
    config = build_config(Settings())
    config = dataclasses.replace(
        config,
        camera=dataclasses.replace(config.camera, reconnect_delay_seconds=0.0),
        recording=dataclasses.replace(config.recording, output_dir=tmp_path),
    )
    engine = ActivityRecorderApp(config)
    camera = engine.camera = MagicMock()
    camera.is_open = True
    camera.source = 0
    camera.config = config.camera
    camera.describe.return_value = "Fake [0]"
    camera.get_fps.return_value = 20.0
    camera.read.side_effect = lambda: (time.sleep(0.01), FRAME)[1]
    return engine


def text(widget) -> str:
    return str(widget.render())


def run(coro):
    return asyncio.run(coro)


async def drive(engine, path, actions, settle=0.5):
    """Start the dashboard, run ``actions(pilot, app)``, and stop the engine."""
    app = WhozbinDashboard(engine, path)
    try:
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause(settle)
            try:
                await actions(pilot, app)
            except Exception:
                # A crash swaps the screen for Textual's error view: report the cause.
                if app._exception is not None:
                    raise app._exception from None
                raise
            return app
    finally:
        engine.request_stop()


def test_mount_does_not_change_engine_state(tmp_path):
    engine = make_engine(tmp_path)

    async def check(pilot, app):
        await pilot.press("2")  # compose the settings tab: selects announce their value
        await pilot.pause(0.6)

    run(drive(engine, tmp_path / "s.json", check))
    assert engine.detector_backend == "motion"
    assert (engine.camera.config.width, engine.camera.config.height) == (1280, 720)
    engine.camera.open.assert_not_called()  # no spurious camera switch / resolution change


def test_keys_drive_the_engine(tmp_path):
    engine = make_engine(tmp_path)

    async def press(pilot, app):
        await pilot.press("a", "d", "t")
        await pilot.pause(0.5)
        await pilot.press("p")
        await pilot.pause(0.5)
        await pilot.press("v")
        await pilot.pause(0.5)

    run(drive(engine, tmp_path / "s.json", press))
    assert engine.manual_mode is True
    assert engine.detector_backend == "hog"
    assert engine.uploader.uploads_enabled is False
    assert engine.paused is True
    assert engine.snapshot().preview_enabled is False


def test_dashboard_shows_status_and_switches_follow_engine(tmp_path):
    engine = make_engine(tmp_path)

    async def look(pilot, app):
        await pilot.press("a")
        await pilot.pause(0.8)
        assert "MANUAL" in text(app.query_one("#status"))
        assert app.query_one("#sw_manual").value is True
        assert "Fake" in app.export_screenshot()
        await pilot.press("1", "2", "3")
        await pilot.pause(0.3)
        assert app.query_one(TabbedContent).active == "log_tab"

    run(drive(engine, tmp_path / "s.json", look))


def test_settings_tab_reflects_engine_values(tmp_path):
    engine = make_engine(tmp_path)

    async def look(pilot, app):
        await pilot.press("2")
        await pilot.pause(0.6)
        assert app.query_one("#sel_detector", Select).value == "motion"
        assert app.query_one("#sel_resolution", Select).value == "1280x720"
        assert text(app.query_one("#trigger_value")) == "2"
        await pilot.click("#trigger_inc")
        await pilot.pause(0.5)
        assert text(app.query_one("#trigger_value")) == "2.5"

    run(drive(engine, tmp_path / "s.json", look))
    assert engine.snapshot().trigger_seconds == 2.5


def test_user_select_change_is_applied_but_echoes_are_not(tmp_path):
    engine = make_engine(tmp_path)

    async def act(pilot, app):
        await pilot.press("2")
        await pilot.pause(0.5)
        app.query_one("#sel_detector", Select).value = "hog"  # what a user pick looks like
        await pilot.pause(0.5)

    run(drive(engine, tmp_path / "s.json", act))
    assert engine.detector_backend == "hog"


def test_unlisted_camera_source_is_not_switched_on_mount(tmp_path):
    engine = make_engine(tmp_path)
    engine.camera.source = "rtsp://tablet/stream"

    async def look(pilot, app):
        await pilot.press("2")
        await pilot.pause(0.8)
        assert app.query_one("#sel_camera", Select).value != NO_SOURCE  # shows a device…
        assert app.query_one("#in_url", Input).value == "rtsp://tablet/stream"  # …but keeps the URL

    run(drive(engine, tmp_path / "s.json", look))
    engine.camera.set_source.assert_not_called()


def test_stream_url_input_switches_source(tmp_path):
    engine = make_engine(tmp_path)

    async def act(pilot, app):
        await pilot.press("2")
        await pilot.pause(0.5)
        app.query_one("#in_url", Input).value = "rtsp://192.168.1.20:8080/h264"
        await pilot.click("#btn_url")
        await pilot.pause(0.5)

    run(drive(engine, tmp_path / "s.json", act))
    engine.camera.set_source.assert_called_once()
    assert engine.camera.set_source.call_args.args[0] == "rtsp://192.168.1.20:8080/h264"


def test_save_writes_live_settings(tmp_path):
    engine = make_engine(tmp_path)
    path = tmp_path / "nested" / "settings.json"

    async def act(pilot, app):
        await pilot.press("d")
        await pilot.pause(0.4)
        await pilot.press("s")
        await pilot.pause(0.8)

    run(drive(engine, path, act))
    saved = json.loads(path.read_text())
    assert saved["detector_backend"] == "hog"
    assert saved["camera_source"] == "0"
    assert saved["segment_seconds"] == 15.0


def test_quit_stops_the_engine_thread(tmp_path):
    engine = make_engine(tmp_path)
    app = WhozbinDashboard(engine, tmp_path / "s.json")
    thread = app._thread

    async def quit_and_wait():
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.4)
            assert thread.is_alive()
            await pilot.press("q")

    run(quit_and_wait())
    thread.join(timeout=5)
    assert thread.is_alive() is False
    assert engine.recorder.is_recording is False


def test_camera_error_is_shown_with_retry_hint(tmp_path):
    engine = make_engine(tmp_path)
    engine.camera.is_open = False
    engine.camera.open.side_effect = RuntimeError("iPad not found")

    async def look(pilot, app):
        await pilot.pause(0.8)
        assert "CAMERA UNAVAILABLE" in text(app.query_one("#status"))
        assert "iPad not found" in text(app.query_one("#no_signal"))
        assert app.query_one("#preview_box").display is False

    run(drive(engine, tmp_path / "s.json", look))
    assert engine.camera_error == "iPad not found"


def test_r_key_toggles_a_real_recording(tmp_path):
    engine = make_engine(tmp_path)

    async def act(pilot, app):
        await pilot.press("r")
        await pilot.pause(0.8)
        assert engine.snapshot().recording is True
        assert "REC" in text(app.query_one("#status"))
        await pilot.press("r")
        await pilot.pause(0.5)

    run(drive(engine, tmp_path / "s.json", act))
    assert list(tmp_path.glob("*.mp4"))


# ---------------------------------------------------------------- multi-camera
from presence_recorder.hub import CameraChannel, RecorderHub  # noqa: E402


def make_multi(tmp_path, names=("salotto", "cucina")):
    """A hub over two fake cameras; returns (hub, engines)."""
    engines = []
    for position, name in enumerate(names):
        engine = make_engine(tmp_path / name)
        engine.camera.source = position
        engine.label = name
        engines.append(engine)
    hub = RecorderHub(
        [CameraChannel(name, engine) for name, engine in zip(names, engines)],
        owns_services=False,
    )
    return hub, engines


def test_every_camera_is_listed_and_c_shows_the_next_one(tmp_path):
    hub, engines = make_multi(tmp_path)

    async def look(pilot, app):
        await pilot.pause(0.5)
        cams = app.query_one("#cams", Static)
        assert cams.display is True
        assert "salotto" in text(cams) and "cucina" in text(cams)
        assert hub.active.name == "salotto"
        await pilot.press("c")
        await pilot.pause(0.3)
        assert hub.active.name == "cucina"
        assert "▶ cucina" in text(cams)

    run(drive(hub, tmp_path / "s.json", look))
    assert len(hub.channels) == 2  # `c` never switches the device of a listed camera


def test_r_records_only_the_camera_shown(tmp_path):
    hub, engines = make_multi(tmp_path)

    async def act(pilot, app):
        await pilot.press("c")  # show cucina
        await pilot.pause(0.3)
        await pilot.press("r")
        await pilot.pause(0.8)
        assert engines[1].snapshot().recording is True
        assert engines[0].snapshot().recording is False
        assert "cucina" in text(app.query_one("#status")) or "REC" in text(app.query_one("#status"))
        await pilot.press("r")

    run(drive(hub, tmp_path / "s.json", act))
    assert list((tmp_path / "cucina").glob("*.mp4"))
    assert not list((tmp_path / "salotto").glob("*.mp4"))


def test_slot_select_and_name_box_edit_the_shown_camera(tmp_path):
    hub, engines = make_multi(tmp_path)

    async def act(pilot, app):
        await pilot.press("2")  # compose the settings tab
        await pilot.pause(0.6)
        slot = app.query_one("#sel_slot", Select)
        assert [value for _, value in app.slot_options()] == ["0", "1"]
        slot.value = "1"
        await pilot.pause(0.6)
        assert hub.active.name == "cucina"
        name = app.query_one("#in_name", Input)
        assert name.value == "cucina"
        name.value = "Cucina nuova"
        name.focus()
        await pilot.pause(0.2)
        await pilot.press("enter")  # Input.Submitted renames the camera
        await pilot.pause(0.4)
        assert [c.name for c in hub.channels] == ["salotto", "Cucina nuova"]

    run(drive(hub, tmp_path / "s.json", act))


def test_add_camera_from_the_settings_tab(tmp_path):
    hub, engines = make_multi(tmp_path, names=("salotto",))

    async def act(pilot, app):
        await pilot.press("2")
        await pilot.pause(0.6)
        app.query_one("#in_new_name", Input).value = "cucina"
        app.query_one("#in_new_source", Input).value = "http://192.168.1.50:4747/video"
        app.query_one("#btn_add", Button).press()
        await pilot.pause(0.6)
        assert [c.name for c in hub.channels] == ["salotto", "cucina"]
        assert hub.is_alive(hub.channels[1])  # it starts recording right away
        await pilot.press("s")
        await pilot.pause(0.8)

    run(drive(hub, tmp_path / "s.json", act))
    saved = json.loads((tmp_path / "s.json").read_text())
    assert [(c["name"], c["source"]) for c in saved["cameras"]] == [
        ("salotto", "0"),
        ("cucina", "http://192.168.1.50:4747/video"),
    ]
    assert saved["camera_source"] == "0"  # the single-camera key older versions read
