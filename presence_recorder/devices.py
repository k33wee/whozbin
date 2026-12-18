"""Camera device discovery.

OpenCV can only open AVFoundation cameras by index, so to use an iPad through
Continuity Camera (or any other external webcam) we need the index that corresponds to
its name. The device list is read from ``ffmpeg -f avfoundation -list_devices`` when
available; ffmpeg synthesises extra "Capture screen N" entries that OpenCV does not
count, so those are dropped before numbering.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

LIST_TIMEOUT_SECONDS = 10.0
_ENTRY_RE = re.compile(r"^\[(\d+)\]\s+(.*)$")
_UID_RE = re.compile(r"\s*\[uid:.*\]\s*$")


@dataclass(frozen=True, slots=True)
class CameraDevice:
    index: int
    name: str

    def __str__(self) -> str:
        return f"[{self.index}] {self.name}"


class DeviceNotFoundError(RuntimeError):
    def __init__(self, query: str, devices: list[CameraDevice]) -> None:
        self.query = query
        self.devices = devices
        listing = "\n".join(f"  {device}" for device in devices) or "  (none found)"
        super().__init__(
            f"Camera {query!r} not found. Available cameras:\n{listing}\n"
            "For an iPad: keep it nearby, unlocked, signed into the same Apple ID, "
            "with Continuity Camera enabled, then rescan."
        )


def is_network_source(source) -> bool:
    return isinstance(source, str) and "://" in source


def parse_avfoundation_listing(output: str) -> list[CameraDevice]:
    """Parse ffmpeg's avfoundation device listing into OpenCV-compatible indices."""
    devices: list[CameraDevice] = []
    in_video_section = False
    for line in output.splitlines():
        if "AVFoundation video devices:" in line:
            in_video_section = True
            continue
        if "AVFoundation audio devices:" in line:
            break
        if not in_video_section:
            continue
        # Lines look like: [AVFoundation indev @ 0x..] [0] FaceTime HD Camera  [uid:..]
        start = line.find("] [")
        match = _ENTRY_RE.match(line[start + 2 :]) if start != -1 else None
        if match:
            name = _UID_RE.sub("", match.group(2)).strip()
            if name.startswith("Capture screen"):
                continue
            devices.append(CameraDevice(index=len(devices), name=name))
    return devices


def _list_avfoundation() -> list[CameraDevice]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        logging.debug("ffmpeg not found; camera names unavailable, using indices only.")
        return []
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
            timeout=LIST_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logging.warning("Camera listing failed: %s", exc)
        return []
    return parse_avfoundation_listing(result.stderr)


def _list_video4linux() -> list[CameraDevice]:
    return [
        CameraDevice(index=int(path.name[5:]), name=path.name)
        for path in sorted(Path("/dev").glob("video*"), key=lambda p: int(p.name[5:]))
    ]


def list_cameras() -> list[CameraDevice]:
    """List cameras in OpenCV index order. Empty when discovery is unavailable."""
    if sys.platform == "darwin":
        return _list_avfoundation()
    if sys.platform.startswith("linux"):
        return _list_video4linux()
    return []


def find_camera(query: str, devices: list[CameraDevice] | None = None) -> CameraDevice | None:
    """Match a camera by exact name first, then case-insensitive substring."""
    devices = list_cameras() if devices is None else devices
    needle = query.strip().lower()
    for device in devices:
        if device.name.lower() == needle:
            return device
    for device in devices:
        if needle in device.name.lower():
            return device
    return None
