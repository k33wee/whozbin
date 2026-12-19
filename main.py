"""Entrypoint for the whozbin activity recorder.

    uv run whozbin                     TUI dashboard (camera, detection, settings, log)
    uv run whozbin --window            legacy OpenCV preview window
    uv run whozbin --list-cameras      show cameras, including Continuity Camera devices
    uv run whozbin --camera iPad       start on the iPad (falls back to the default camera)

Up to MAX_CAMERAS cameras record at the same time, each in its own thread and folder
(recordings/<camera>/); add them from Settings → Camera. `--camera` sets the first one.

Settings come from `.env`, `presence_recorder/config.py` defaults and the settings file
(`~/.config/whozbin/settings.json`, editable from the dashboard). CLI flags override them
for the current session.
"""

from __future__ import annotations

import argparse
import logging
import sys

from presence_recorder.app import NullFrontend, OpenCVFrontend
from presence_recorder.config import (
    CAMERA_RESOLUTIONS,
    DETECTOR_BACKENDS,
    build_camera_setups,
)
from presence_recorder.hub import RecorderHub
from presence_recorder.devices import list_cameras
from presence_recorder.logging_utils import configure_logging
from presence_recorder.settings import (
    default_settings_path,
    load_settings,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="whozbin",
        description="Camera activity recorder with motion detection and Telegram upload.",
    )
    interface = parser.add_mutually_exclusive_group()
    interface.add_argument(
        "--tui", action="store_true", help="control dashboard in the terminal (default)"
    )
    interface.add_argument(
        "--window", action="store_true", help="legacy OpenCV preview window (no dashboard)"
    )
    interface.add_argument(
        "--headless", action="store_true", help="no interface at all (e.g. a service)"
    )
    parser.add_argument("--list-cameras", action="store_true", help="list cameras and exit")

    parser.add_argument(
        "--camera",
        metavar="SOURCE",
        help="device name (e.g. iPad), index (e.g. 0) or stream URL; the first camera for this session",
    )
    parser.add_argument(
        "--detector", choices=DETECTOR_BACKENDS, help="detector backend for this session"
    )
    parser.add_argument(
        "--resolution", choices=[f"{w}x{h}" for w, h in CAMERA_RESOLUTIONS], metavar="WxH"
    )
    parser.add_argument("--manual", action="store_true", help="start in manual recording mode")
    parser.add_argument("--auto", dest="manual", action="store_false", help="start in automatic mode")
    parser.set_defaults(manual=None)  # unset: keep what the settings file says
    parser.add_argument("--trigger", type=float, metavar="SECONDS", help="activity time before recording")
    parser.add_argument("--stop", type=float, metavar="SECONDS", help="idle time before stopping")
    parser.add_argument("--segment", type=float, metavar="SECONDS", help="clip length before rotation")
    parser.add_argument("--no-upload", action="store_true", help="disable Telegram uploads")
    parser.add_argument("--no-preview", action="store_true", help="disable overlay and live preview")
    parser.add_argument(
        "--settings", metavar="FILE", help=f"settings file (default: {default_settings_path()})"
    )
    return parser.parse_args(argv)


def print_cameras() -> int:
    cameras = list_cameras()
    if not cameras:
        print("No cameras found.")
        print(
            "On macOS, device names are listed with ffmpeg (`brew install ffmpeg`); "
            "an iPad appears here as a Continuity Camera when it is nearby, unlocked and "
            "signed into the same Apple ID."
        )
        return 1
    print("Cameras (OpenCV index  name):")
    for camera in cameras:
        print(f"  {camera}")
    return 0


def main(argv: list[str] | None = None) -> int | None:
    args = parse_args(argv)

    if args.list_cameras:
        return print_cameras()

    settings_path = None
    if args.settings:
        from pathlib import Path

        settings_path = Path(args.settings).expanduser()
    settings = load_settings(settings_path)

    if args.camera is not None:
        settings.camera_source = args.camera.strip()
    if args.detector:
        settings.detector_backend = args.detector
    if args.resolution:
        width, height = (int(part) for part in args.resolution.split("x"))
        settings.camera_width, settings.camera_height = width, height
    if args.manual is not None:
        settings.manual_mode = args.manual
    if args.trigger is not None:
        settings.trigger_seconds = args.trigger
    if args.stop is not None:
        settings.stop_seconds = args.stop
    if args.segment is not None:
        settings.segment_seconds = args.segment
    settings.telegram_uploads = not args.no_upload
    settings.preview_enabled = not args.no_preview

    try:
        setups = build_camera_setups(settings)
    except ValueError as exc:
        print(f"whozbin: {exc}", file=sys.stderr)
        return 2

    configure_logging(setups[0].config.telegram)
    if len(setups) == 1:
        setup = setups[0]
        logging.info("Camera source: %s", describe_source(setup))
    else:
        logging.info(
            "Cameras: %s", ", ".join(f"{s.name or '?'} = {describe_source(s)}" for s in setups)
        )

    def frontend_for(position: int, setup):
        if args.window and position == 0:
            return OpenCVFrontend(setup.config.display.window_name)
        return NullFrontend()

    hub = RecorderHub.build(setups, frontend_for)
    if args.window or args.headless:
        hub.run()
        return None

    from presence_recorder.tui import run_dashboard

    run_dashboard(hub, settings_path)
    return None


def describe_source(setup) -> str:
    camera = setup.config.camera
    if camera.source is None:
        return f"default camera [{camera.index}]"
    return str(camera.source)


if __name__ == "__main__":
    sys.exit(main())
