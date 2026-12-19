"""Textual dashboard: live status, preview, controls and persistent settings for whozbin."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)
from textual_image.widget import AutoImage

from presence_recorder.app import ActivityRecorderApp, NullFrontend, StatusSnapshot
from presence_recorder.hub import CameraChannel, RecorderHub
from presence_recorder.config import (
    CAMERA_RESOLUTIONS,
    DETECTOR_BACKENDS,
    MAX_CAMERAS,
    camera_folder_name,
)
from presence_recorder.devices import CameraDevice, find_camera, list_cameras
from presence_recorder.settings import (
    Settings,
    default_settings_path,
    load_settings,
    save_settings,
)
from presence_recorder.tui.log_bridge import QueueLogHandler

STATUS_INTERVAL = 0.2
PREVIEW_INTERVAL = 0.1  # ~10 fps; frames are rescaled before rendering
PREVIEW_MAX_WIDTH = 960

CSS = """
#status {
    height: 3; padding: 0 1;
    content-align: left middle; text-style: bold;
}
#stats { height: auto; padding: 0 1; margin-bottom: 1; }
#cams { height: auto; padding: 0 1; margin-bottom: 1; }
.row > Select { width: 44; }
#sel_slot { width: 24; }
#in_new_name { width: 20; }
#crash { background: $error; color: $text; padding: 0 1; display: none; }
#preview_box { height: 1fr; width: 100%; content-align: center middle; }
#no_signal {
    width: 100%; height: 1fr; content-align: center middle;
    text-style: bold; color: $text-muted;
}
.pane { padding: 0 1; }
.section { color: $accent; text-style: bold; margin-top: 1; }
.row { height: 3; align: left middle; }
.row > Label { width: 22; }
.row > .value { width: 10; content-align: center middle; text-style: bold; }
.row > Select { width: 44; }
.row > Input { width: 1fr; }
.row > .hint { width: auto; color: $text-muted; margin-left: 2; }
#log { height: 1fr; }
"""


class Row(Horizontal):
    """A settings line: fixed-width label followed by one or more controls."""

    def __init__(self, label: str, *widgets, hint: str | None = None) -> None:
        super().__init__(classes="row")
        self._label = label
        self._widgets = widgets
        self._hint = hint

    def compose(self) -> ComposeResult:
        yield Label(self._label)
        yield from self._widgets
        if self._hint:
            yield Label(self._hint, classes="hint")


class SettingRow(Row):
    """Label, ``[-] value [+]`` row for numeric settings."""

    def __init__(self, label: str, key: str, value: str) -> None:
        super().__init__(
            label,
            Button("−", id=f"{key}_dec"),
            Static(value, id=f"{key}_value", classes="value"),
            Button("+", id=f"{key}_inc"),
        )
        self.key = key


NO_CAMERA = "__no_camera__"
NO_SOURCE = "__source_not_listed__"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def remaining(start: float | None, now: float, total: float) -> str | None:
    if start is None:
        return None
    return f"{max(0.0, total - (now - start)):.1f}s"


def first_line(message: str | None) -> str:
    return (message or "").strip().splitlines()[0] if message else ""


def frame_to_pil(frame, max_width: int):
    """Convert an OpenCV BGR frame to a PIL image no wider than ``max_width``."""
    from PIL import Image

    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / width
        frame = cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))


class WhozbinDashboard(App):
    """Control surface for an :class:`ActivityRecorderApp` running in a worker thread."""

    CSS = CSS
    TITLE = "whozbin"
    SUB_TITLE = "activity recorder"
    HEADER_ICON = "◉"

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+q", "quit", "Quit", priority=True, show=False),
        Binding("r", "toggle_recording", "Record"),
        Binding("a", "toggle_mode", "Auto/Manual"),
        Binding("p", "toggle_pause", "Pause"),
        Binding("d", "cycle_detector", "Detector"),
        Binding("c", "cycle_camera", "Camera"),  # next camera; with one camera, next device
        Binding("v", "toggle_preview", "Preview"),
        Binding("t", "toggle_telegram", "Telegram"),
        Binding("s", "save_settings", "Save"),
        Binding("1", "app.tab('dashboard')", "Dashboard", show=False),
        Binding("2", "app.tab('settings')", "Settings", show=False),
        Binding("3", "app.tab('log_tab')", "Log", show=False),
    ]

    def __init__(self, engine: ActivityRecorderApp, settings_path: Path | None = None) -> None:
        super().__init__()
        if isinstance(engine, ActivityRecorderApp):
            engine = RecorderHub.wrap(engine)  # one camera: same facade as a hub
        self.engine = engine
        self.settings_path = settings_path or default_settings_path()
        for channel in self.engine.channels:
            channel.engine.frontend = NullFrontend()
        self._slot_key: tuple[str, ...] | None = None  # camera names the slot select lists
        # One loop thread per camera; the first one is started by the hub on mount.
        self._thread = self.engine.prepare_channel(self.engine.channels[0])
        self._log_handler = QueueLogHandler()
        self._devices: list[CameraDevice] = []
        self._stopping = False
        self._last_preview_frame = -1
        self._synced: dict[str, object] = {}  # last value each select was aligned to

    @property
    def active(self) -> CameraChannel:
        return self.engine.active

    def action_tab(self, tab_id: str) -> None:
        self.query_one(TabbedContent).active = tab_id

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        # Selects start on the engine's real values: they announce their initial option
        # with a Changed event on mount, which must not be mistaken for a user choice.
        snapshot = self.engine.snapshot()
        camera = self.engine.camera.config
        yield Header(show_clock=True)
        with TabbedContent(initial="dashboard"):
            with TabPane("Dashboard", id="dashboard", classes="pane"):
                yield Static("", id="status")
                yield Static("", id="stats")
                yield Static("", id="crash")
                yield Static("", id="cams")
                with Container(id="preview_box"):
                    yield AutoImage(id="preview")
                yield Static("", id="no_signal")

            with TabPane("Settings", id="settings", classes="pane"):
                with VerticalScroll():
                    yield Label("Recording", classes="section")
                    yield Row(
                        "Mode",
                        Switch(id="sw_manual"),
                        hint="on = manual (r starts/stops), off = auto on activity",
                    )
                    yield SettingRow("Trigger after (s)", "trigger", "2")
                    yield SettingRow("Stop after idle (s)", "stop", "5")
                    yield SettingRow("Segment length (s)", "segment", "15")

                    yield Label("Detection", classes="section")
                    yield Row(
                        "Detector",
                        Select([(b, b) for b in DETECTOR_BACKENDS], value=snapshot.detector_backend, id="sel_detector", allow_blank=False),
                    )
                    yield Row("Pause", Switch(id="sw_pause"), hint="stop detecting and recording")

                    yield Label("Camera", classes="section")
                    yield Row(
                        "Cameras",
                        Select(self.slot_options(), value="0", id="sel_slot", allow_blank=False),
                        Button("Rescan", id="btn_rescan"),
                        Button("Remove", id="btn_remove", variant="error"),
                        hint=f"shown here, and the one `r` records · max {MAX_CAMERAS}",
                    )
                    yield Row("Name", Input(id="in_name"), hint="clips folder, Telegram label, /clip <name>")
                    yield Row("Device", Select(self.camera_options(), id="sel_camera", allow_blank=False))
                    yield Row("Stream URL", Input(placeholder="http://192.168.1.186:4747/video", id="in_url"), Button("Use URL", id="btn_url"))
                    yield Row(
                        "Fallback",
                        Switch(id="sw_fallback"),
                        hint="use the default camera when this camera is missing",
                    )
                    yield Row(
                        "Add camera",
                        Input(placeholder="name, e.g. cucina", id="in_new_name"),
                        Input(placeholder="device, index or http://…/video", id="in_new_source"),
                        Button("Add", id="btn_add", variant="success"),
                    )
                    yield Row(
                        "Resolution",
                        Select(
                            [(f"{w} × {h}", f"{w}x{h}") for w, h in CAMERA_RESOLUTIONS],
                            value=f"{camera.width}x{camera.height}",
                            id="sel_resolution",
                            allow_blank=False,
                        ),
                    )

                    yield Label("Output", classes="section")
                    yield Row("Telegram", Switch(id="sw_telegram"), hint="upload finished clips")
                    yield Row("Live preview", Switch(id="sw_preview"), hint="draw the overlay and show frames here")
                    yield Row(
                        "Settings file",
                        Button("Save", id="btn_save", variant="success"),
                        Button("Reload", id="btn_reload"),
                        Button("Open folder", id="btn_open_folder"),
                    )
                    yield Static(str(self.settings_path), id="settings_path", classes="hint")

            with TabPane("Log", id="log_tab", classes="pane"):
                yield RichLog(id="log", markup=False, wrap=True, max_lines=2000)
        yield Footer()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_mount(self) -> None:
        self._log_handler.install()
        self.refresh_devices()
        self.engine.start()
        self.set_interval(STATUS_INTERVAL, self.refresh_status)
        self.set_interval(PREVIEW_INTERVAL, self.refresh_preview)

    async def action_quit(self) -> None:
        self._stopping = True
        self.engine.request_stop()
        self.exit()

    def on_unmount(self) -> None:
        # The engine outlives the dashboard only inside run_dashboard, which joins it.
        self.engine.request_stop()

    # ------------------------------------------------------------------
    # Key actions
    # ------------------------------------------------------------------
    def submit_engine(self, command, message: str | None = None) -> None:
        """Run ``command(hub)``, which queues work on the cameras; optionally toast about it."""
        self.engine.submit(command)
        if message:
            self.notify(message)

    def run_engine(self, command, error: str | None = None):
        """Like :meth:`submit_engine` but returns the hub's answer (errors are reported)."""
        try:
            return command(self.engine)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            logging.getLogger(__name__).debug("Command failed.", exc_info=True)
            if error:
                self.notify(f"{error}: {exc}", severity="error")
            return None

    def action_toggle_recording(self) -> None:
        self.submit_engine(lambda e: e.toggle_recording())

    def action_toggle_mode(self) -> None:
        self.submit_engine(lambda e: e.set_manual_mode(not e.manual_mode))

    def action_toggle_pause(self) -> None:
        self.submit_engine(lambda e: e.set_paused(not e.paused))

    def action_cycle_detector(self) -> None:
        def cycle(engine: ActivityRecorderApp) -> None:
            backends = list(DETECTOR_BACKENDS)
            current = backends.index(engine.detector_backend)
            engine.set_detector_backend(backends[(current + 1) % len(backends)])
        self.submit_engine(cycle)

    def action_cycle_camera(self) -> None:
        if len(self.engine.channels) > 1:
            channel = self.engine.cycle_active()
            self._last_preview_frame = -1
            self.notify(f"Showing {channel.display_name} — `r` records this camera")
            return
        devices = self.refresh_devices()
        if not devices:
            self.notify("No cameras detected.", severity="warning")
            return
        current = self.current_device_position(devices)
        target = devices[((current or 0) + 1) % len(devices)]
        self.submit_engine(lambda e: e.set_camera_source(target.name), f"Switching to {target.name}")

    def action_toggle_preview(self) -> None:
        self.submit_engine(lambda e: e.set_preview_enabled(not e.snapshot().preview_enabled))

    def action_toggle_telegram(self) -> None:
        self.submit_engine(lambda e: e.set_telegram_uploads(not e.uploader.uploads_enabled))

    def action_save_settings(self) -> None:
        self.save_settings()

    # ------------------------------------------------------------------
    # Widget events
    # ------------------------------------------------------------------
    def _adjust(self, key: str, delta: float) -> None:
        setters = {
            "trigger": lambda e, d: e.set_trigger_seconds(e.snapshot().trigger_seconds + d),
            "stop": lambda e, d: e.set_stop_seconds(e.snapshot().stop_seconds + d),
            "segment": lambda e, d: e.set_segment_seconds(e.snapshot().segment_seconds + d),
        }
        if key in setters:
            self.submit_engine(lambda e: setters[key](e, delta))

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id.endswith("_dec") or button_id.endswith("_inc"):
            key = button_id.rsplit("_", 1)[0]
            steps = {"trigger": 0.5, "stop": 1.0, "segment": 5.0}
            if key in steps:
                self._adjust(key, steps[key] if button_id.endswith("_inc") else -steps[key])
            return
        actions = {
            "btn_rescan": lambda: self.notify(f"Found {len(self.refresh_devices())} camera(s)."),
            "btn_url": lambda: self.use_url(self.query_one("#in_url", Input).value),
            "btn_add": self.add_camera,
            "btn_remove": self.remove_camera,
            "btn_save": self.save_settings,
            "btn_reload": self.reload_settings,
            "btn_open_folder": self.open_recordings_folder,
        }
        if button_id in actions:
            actions[button_id]()

    @on(Input.Submitted, "#in_url")
    def _url_submitted(self, event: Input.Submitted) -> None:
        self.use_url(event.value)

    def use_url(self, value: str) -> None:
        url = value.strip()
        if "://" not in url:
            self.notify("Enter a full stream URL such as rtsp://host:port/stream", severity="warning")
            return
        self.submit_engine(lambda e: e.set_camera_source(url), f"Opening stream {url}")

    def add_camera(self) -> None:
        name = self.query_one("#in_new_name", Input).value.strip()
        source = self.query_one("#in_new_source", Input).value.strip()
        error = self.run_engine(lambda e: e.add_camera(name, source))
        if error:
            self.notify(error, severity="warning")
            return
        self.query_one("#in_new_name", Input).value = ""
        self.query_one("#in_new_source", Input).value = ""
        self.notify(f"Camera {name} added; clips go to recordings/{camera_folder_name(name)}")

    def remove_camera(self) -> None:
        channel = self.active
        removed = self.run_engine(lambda e: e.remove_camera(channel.name))
        if removed:
            self.notify(f"Camera {channel.display_name} removed")
        elif channel.name:
            self.notify("The last camera cannot be removed.", severity="warning")

    @on(Input.Submitted, "#in_name")
    def _name_submitted(self, event: Input.Submitted) -> None:
        self.rename_camera(event.value)

    def rename_camera(self, value: str) -> None:
        channel = self.active
        error = self.run_engine(lambda e: e.rename_camera(channel.name, value))
        if error:
            self.notify(error, severity="warning")
        elif value.strip() != channel.name:
            self.notify(f"Camera renamed to {channel.name}")

    def open_recordings_folder(self) -> None:
        folder = self.engine.recordings_dir.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        webbrowser.open(folder.as_uri())

    @on(Switch.Changed)
    def _switch_changed(self, event: Switch.Changed) -> None:
        # The dashboard itself flips these switches to mirror the engine; ignore echoes.
        snapshot = self.engine.snapshot()
        current = {
            "sw_manual": snapshot.manual_mode,
            "sw_pause": snapshot.paused,
            "sw_telegram": snapshot.telegram_uploads,
            "sw_preview": snapshot.preview_enabled,
            "sw_fallback": self.engine.camera.config.fallback is not None,
        }
        switch_id = event.switch.id or ""
        if switch_id not in current or current[switch_id] == event.value:
            return
        commands = {
            "sw_manual": lambda e: e.set_manual_mode(event.value),
            "sw_pause": lambda e: e.set_paused(event.value),
            "sw_telegram": lambda e: e.set_telegram_uploads(event.value),
            "sw_preview": lambda e: e.set_preview_enabled(event.value),
            "sw_fallback": lambda e: e.set_camera_source(e.camera.source, fallback=event.value),
        }
        self.submit_engine(commands[switch_id])

    @on(Select.Changed)
    def _select_changed(self, event: Select.Changed) -> None:
        # A Select announces whatever it is showing (initial option, a set_options reset)
        # with a Changed event: only a value the dashboard never set is a user choice.
        select_id = event.select.id or ""
        if (
            self.is_blank(event.value)
            or select_id not in self._synced
            or self._synced[select_id] == event.value
        ):
            return
        value = str(event.value)
        if select_id == "sel_detector":
            if value != self.engine.detector_backend:
                self.submit_engine(lambda e: e.set_detector_backend(value), f"Detector: {value}")
        elif select_id == "sel_slot":
            self.submit_engine(lambda e: e.set_active(int(value)))
            self._last_preview_frame = -1
        elif select_id == "sel_camera":
            self.submit_engine(lambda e: e.set_camera_source(value), f"Camera: {value}")
        elif select_id == "sel_resolution":
            width, height = (int(part) for part in value.split("x"))
            if (width, height) != (
                self.engine.camera.config.width, self.engine.camera.config.height
            ):
                self.submit_engine(lambda e: e.set_camera_resolution(width, height))

    @staticmethod
    def is_blank(value) -> bool:
        return value is None or value == Select.BLANK or value in (NO_CAMERA, NO_SOURCE)

    # ------------------------------------------------------------------
    # Periodic refresh
    # ------------------------------------------------------------------
    def refresh_status(self) -> None:
        # Tab panes are composed asynchronously: a timer tick may land before the
        # dashboard widgets exist, in which case there is nothing to update yet.
        if self._stopping or not self.query("#status"):
            return
        # The Log tab is composed lazily; until then records simply stay queued.
        for log in self.query(RichLog):
            for record in self._log_handler.drain():
                log.write(record)

        stopped = self.engine.stopped_channels
        crash = self.query_one("#crash", Static)
        if stopped and not self.engine.running:
            names = ", ".join(channel.display_name for channel in stopped)
            crash.update(
                f" ⚠  RECORDER STOPPED unexpectedly ({names}) — check the Log tab, then restart whozbin."
            )
            crash.display = True
        elif crash.display:
            crash.display = False

        snapshot = self.engine.snapshot()
        self.render_status(snapshot)
        self.render_stats(snapshot)
        self.render_cameras()
        self.sync_settings(snapshot)
        self.sync_preview_visibility(snapshot)

    def refresh_preview(self) -> None:
        if self._stopping or not self.query("#preview"):
            return
        snapshot = self.engine.snapshot()
        if not snapshot.preview_enabled or snapshot.frames_processed == self._last_preview_frame:
            return
        frame = self.engine.display_frame
        if frame is None:
            return
        self._last_preview_frame = snapshot.frames_processed
        try:
            image = self.query_one("#preview", AutoImage)
            self.fit_preview(image, frame.shape[1], frame.shape[0])
            image.image = frame_to_pil(frame, PREVIEW_MAX_WIDTH)
        except Exception:  # noqa: BLE001 - a broken preview must not kill the dashboard
            logging.getLogger(__name__).debug("Preview render failed.", exc_info=True)

    def fit_preview(self, image: AutoImage, width: int, height: int) -> None:
        """Size the preview to the available box; a terminal cell is twice as tall as wide."""
        box = self.query_one("#preview_box", Container).content_size
        if box.width <= 0 or box.height <= 0:
            return
        aspect = width / height
        cols = max(1, int(min(box.width, aspect * box.height * 2)))
        rows = max(1, int(cols / aspect / 2))
        if (image.styles.width, image.styles.height) != (cols, rows):
            image.styles.width, image.styles.height = cols, rows

    def render_status(self, s: StatusSnapshot) -> None:
        now = time.monotonic()
        widget = self.query_one("#status", Static)
        if s.camera_error:
            widget.update(Text(f" ⚠  CAMERA UNAVAILABLE (retrying) — {first_line(s.camera_error)}", style="bold red"))
        elif s.paused:
            widget.update(Text(" ⏸  PAUSED — detection and recording are off (p to resume)", style="bold yellow"))
        elif s.recording:
            parts = [f" ●  REC  {format_duration(now - (s.recording_started_at or now))}"]
            if s.segment_started_at is not None:
                parts.append(f"segment {now - s.segment_started_at:.1f}/{s.segment_seconds:g}s")
            if s.clip_seconds_remaining is not None:
                parts.append(f"on-demand clip {s.clip_seconds_remaining:.0f}s left")
            else:
                stop_in = remaining(s.inactivity_started_at, now, s.stop_seconds)
                parts.append(f"stops in {stop_in}" if stop_in else "stop timer idle")
            if s.manual_recording_active:
                parts.append("started by hand")
            widget.update(Text("   ".join(parts), style="bold white on red"))
        elif s.activity_started_at is not None and not s.manual_mode:
            widget.update(Text(f" ◷  ACTIVITY — recording in {remaining(s.activity_started_at, now, s.trigger_seconds)} if it continues", style="bold yellow"))
        elif s.manual_mode:
            widget.update(Text(" ○  MANUAL — press r to start recording", style="bold cyan"))
        else:
            widget.update(Text(" ○  IDLE — watching for activity", style="bold green"))

    def render_cameras(self) -> None:
        """One line per camera; hidden while there is a single one (the status says it all)."""
        widget = self.query_one("#cams", Static)
        summaries = self.engine.summaries()
        widget.display = len(summaries) > 1
        if not widget.display:
            return
        active_index = self.engine.channels.index(self.active)
        now = time.monotonic()
        lines = Text()
        for index, (channel, c) in enumerate(zip(self.engine.channels, summaries)):
            if not c.running:
                state, style = "stopped — restart whozbin", "bold red"
            elif c.camera_error:
                state, style = f"⚠ {first_line(c.camera_error)}", "yellow"
            elif c.paused:
                state, style = "paused", "yellow"
            elif c.recording:
                state = f"● REC {format_duration(now - (channel.engine.snapshot().recording_started_at or now))}"
                if c.clip_seconds_remaining is not None:
                    state += f" · clip {c.clip_seconds_remaining:.0f}s left"
                state, style = state, "bold red"
            elif c.activity_detected:
                state, style = "◷ activity", "yellow"
            else:
                state, style = "○ idle", "green"
            frame = f"  {c.camera_label} · {c.processing_fps:.0f} fps" if c.frame_shape else ""
            if index:
                lines.append("\n")
            lines.append_text(
                Text.assemble(
                    ("▶ " if index == active_index else "  ", "bold"),
                    (f"{c.name}  ", "bold"),
                    (state, style),
                    (frame, "dim"),
                )
            )
        widget.update(lines)

    def render_stats(self, s: StatusSnapshot) -> None:
        table = Table.grid(expand=True)
        for _ in range(2):
            table.add_column(justify="left", ratio=1)
        frame = f"{s.frame_shape[1]}×{s.frame_shape[0]} @ {s.processing_fps:.1f} fps" if s.frame_shape else "no frames"
        activity = f"{s.detection_count} region(s)" if s.activity_detected else "none"
        if not s.telegram_configured:
            telegram = "not configured"
        elif not s.telegram_uploads:
            telegram = "off"
        else:
            telegram = f"on · {s.telegram_pending} queued · {s.telegram_uploaded} sent · {s.telegram_failed} failed"
        cells = [
            f"Camera    [b]{s.camera_label}[/b]",
            f"Frame     [b]{frame}[/b]",
            f"Detector  [b]{s.detector_backend}[/b]",
            f"Timers    [b]{s.trigger_seconds:g}s[/b] trigger · [b]{s.stop_seconds:g}s[/b] stop · [b]{s.segment_seconds:g}s[/b] segments",
            f"Activity  [b]{activity}[/b]",
            f"Telegram  {telegram}",
            f"Uptime    {format_duration(s.uptime_seconds)}",
            f"File      [i]{s.output_path.name if s.output_path else '-'}[/i]",
        ]
        for index in range(0, len(cells), 2):
            table.add_row(Text.from_markup(cells[index]), Text.from_markup(cells[index + 1]))
        self.query_one("#stats", Static).update(table)

    def sync_settings(self, s: StatusSnapshot) -> None:
            self.set_switch("sw_manual", s.manual_mode)
            self.set_switch("sw_pause", s.paused)
            self.set_switch("sw_fallback", self.engine.camera.config.fallback is not None)
            self.set_switch("sw_telegram", s.telegram_uploads)
            self.set_switch("sw_preview", s.preview_enabled)
            self.set_value("trigger", f"{s.trigger_seconds:g}")
            self.set_value("stop", f"{s.stop_seconds:g}")
            self.set_value("segment", f"{s.segment_seconds:g}")
            self.set_select("sel_detector", s.detector_backend)
            self.set_select("sel_resolution", f"{self.engine.camera.config.width}x{self.engine.camera.config.height}")
            self.sync_camera_select()
            self.sync_camera_section()

    def set_switch(self, switch_id: str, value: bool) -> None:
        self.query_one(f"#{switch_id}", Switch).value = value  # no-op unless it changes

    def set_value(self, key: str, text: str) -> None:
        self.query_one(f"#{key}_value", Static).update(text)  # no-op unless it changes

    def set_select(self, select_id: str, value: str) -> None:
        """Align a select with the engine and remember it, so echoes can be told apart."""
        self._synced[select_id] = value
        widget = self.query_one(f"#{select_id}", Select)
        if str(widget.value) != value:
            try:
                widget.value = value
            except Exception:  # noqa: BLE001 - value not (yet) among the options
                pass

    def slot_options(self) -> list[tuple[str, str]]:
        return [
            (f"{position + 1}  {channel.display_name}", str(position))
            for position, channel in enumerate(self.engine.channels)
        ]

    def sync_camera_section(self) -> None:
        """Keep the camera list, the active slot and the name box in step with the hub."""
        names = tuple(channel.name for channel in self.engine.channels)
        if names != self._slot_key:
            self._slot_key = names
            select = self.query_one("#sel_slot", Select)
            select.set_options(self.slot_options())
            self._synced["sel_slot"] = select.value
        self.set_select("sel_slot", str(self.engine.channels.index(self.active)))
        name_input = self.query_one("#in_name", Input)
        if self.active.name != name_input.value and self.focused is not name_input:
            name_input.value = self.active.name

    def sync_camera_select(self) -> None:
        """Keep the camera select on the active device without disturbing the user."""
        source = self.engine.camera.source
        if isinstance(source, str) and "://" in source:
            url_input = self.query_one("#in_url", Input)
            if url_input.value != source:
                url_input.value = source
            return
        position = self.current_device_position()
        self.set_select(
            "sel_camera", self._devices[position].name if position is not None else NO_SOURCE
        )

    def refresh_devices(self) -> list[CameraDevice]:
        """Re-enumerate cameras and rebuild the device select."""
        try:
            self._devices = list_cameras()
        except Exception:  # noqa: BLE001 - discovery must never break the dashboard
            logging.getLogger(__name__).debug("Camera listing failed.", exc_info=True)
            self._devices = []
        select = self.query_one("#sel_camera", Select)
        select.set_options(self.camera_options())
        self._synced["sel_camera"] = select.value  # whatever set_options left it showing
        return self._devices

    def camera_options(self) -> list[tuple[str, str]]:
        """Options for the device select; the sentinel keeps the select non-empty."""
        options = [(f"[{d.index}] {d.name}", d.name) for d in self._devices]
        return options or [("no cameras found — check permissions", NO_CAMERA)]

    def current_device_position(self, devices: list[CameraDevice] | None = None) -> int | None:
        """Position in ``devices`` of the configured source, or ``None`` if unknown."""
        devices = self._devices if devices is None else devices
        source = self.engine.camera.source
        if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
            index = int(source)
            return next((i for i, d in enumerate(devices) if d.index == index), None)
        device = find_camera(str(source), devices)
        return next((i for i, d in enumerate(devices) if device is not None and d == device), None)

    def sync_preview_visibility(self, s: StatusSnapshot) -> None:
        visible = s.preview_enabled and s.frames_processed > 0
        self.query_one("#preview_box", Container).display = visible
        message = self.query_one("#no_signal", Static)
        message.display = not visible
        if visible:
            return
        if s.camera_error:
            text = Text()
            text.append("No camera signal\n\n", style="bold")
            text.append(first_line(s.camera_error) + "\n\n", style="yellow")
            text.append(
                f"Retrying every {self.engine.camera.config.reconnect_delay_seconds:g}s. "
                "Settings → Camera picks another device; `c` shows the next camera.",
            )
        elif not s.preview_enabled:
            text = "Preview disabled — press v to enable."
        else:
            text = "Waiting for the first camera frame…"
        message.update(text)

    # ------------------------------------------------------------------
    # Settings persistence
    # ------------------------------------------------------------------
    def save_settings(self) -> None:
        """Persist the live settings on the recorder thread, then notify."""
        done = threading.Event()
        outcome: dict[str, object] = {}

        def command(engine: ActivityRecorderApp) -> None:
            try:
                outcome["path"] = save_settings(engine.current_settings(), self.settings_path)
            except Exception as exc:  # noqa: BLE001 - reported to the user
                outcome["error"] = exc
            finally:
                done.set()

        self.engine.submit(command)
        self.run_worker(self.await_save(done, outcome), exclusive=True)

    async def await_save(self, done: threading.Event, outcome: dict) -> None:
        await asyncio.to_thread(done.wait, 10.0)
        if "error" in outcome:
            self.notify(f"Could not save settings: {outcome['error']}", severity="error")
        elif not done.is_set():
            self.notify("Settings not saved: the recorder did not respond.", severity="error")
        else:
            self.notify(f"Settings saved to {outcome['path']}", severity="information")

    def reload_settings(self) -> None:
        settings: Settings = load_settings(self.settings_path)
        self.engine.submit(lambda e: e.apply_settings(settings))
        self.notify(f"Settings loaded from {self.settings_path}")
