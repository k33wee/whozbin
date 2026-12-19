"""Persistent, user-editable settings shared by the TUI, the CLI and the config module.

Settings are stored as JSON so the TUI can rewrite them at runtime. Every field has a
default that mirrors `presence_recorder.config`; a missing or invalid file simply falls
back to the defaults, so deleting the file is always a safe "reset".

Cameras live in ``cameras`` (up to ``config.MAX_CAMERAS`` slots). ``camera_source`` and
``camera_fallback`` are kept as a view on the first slot so that older code and older
settings files (which only knew one camera) keep working.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SETTINGS_ENV_VAR = "WHOZBIN_SETTINGS_FILE"


def default_settings_path() -> Path:
    override = os.getenv(SETTINGS_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "whozbin" / "settings.json"


@dataclass(slots=True)
class CameraSlot:
    """One camera: an optional label plus the same source a single camera always had."""

    name: str = ""  # label used for the clips folder, Telegram and /clip <camera>
    source: str = ""  # "", device index ("1"), device name ("iPad"), or URL
    fallback: bool = True  # fall back to the default camera if the source is missing


@dataclass(slots=True, init=False)
class Settings:
    """Runtime settings that can be changed live and persisted between runs."""

    cameras: list[CameraSlot] = field(default_factory=lambda: [CameraSlot()])
    camera_width: int = 1280  # resolution shared by every camera
    camera_height: int = 720
    detector_backend: str = "motion"  # motion | hog | huggingface

    manual_mode: bool = False
    trigger_seconds: float = 2.0
    stop_seconds: float = 5.0
    segment_seconds: float = 15.0

    telegram_uploads: bool = True
    preview_enabled: bool = True

    def __init__(
        self,
        camera_source: str = "",
        camera_fallback: bool = True,
        cameras: list | None = None,
        **options: Any,
    ) -> None:
        parsed = parse_camera_slots(cameras) if cameras else None
        if cameras and parsed is None:
            raise ValueError(f"Invalid cameras: {cameras!r}")
        self.cameras = parsed or [CameraSlot(source=str(camera_source), fallback=bool(camera_fallback))]
        for spec in fields(self):
            if spec.name == "cameras":
                continue
            if spec.name not in options:
                setattr(self, spec.name, spec.default_factory() if callable(spec.default_factory) else spec.default)
            else:
                value = options.pop(spec.name)
                setattr(self, spec.name, _coerce(spec.name, spec.default, value))
        if options:
            raise TypeError(f"Unknown settings: {', '.join(sorted(options))}")

    # ------------------------------------------------------------------
    # Single-camera view on the first slot
    # ------------------------------------------------------------------
    @property
    def camera_source(self) -> str:
        return self.cameras[0].source

    @camera_source.setter
    def camera_source(self, value: str) -> None:
        self.cameras[0].source = "" if value is None else str(value).strip()

    @property
    def camera_fallback(self) -> bool:
        return self.cameras[0].fallback

    @camera_fallback.setter
    def camera_fallback(self, value: bool) -> None:
        self.cameras[0].fallback = bool(value)


def parse_camera_slots(value: Any) -> list[CameraSlot] | None:
    """Parse the ``cameras`` entry of a settings file; ``None`` when it is invalid.

    Accepts a list of objects (``{"name": .., "source": .., "fallback": ..}``), of plain
    source strings, or of :class:`CameraSlot`. An empty list means "the default camera".
    """
    if not isinstance(value, list):
        return None
    slots: list[CameraSlot] = []
    for item in value:
        if isinstance(item, CameraSlot):
            slots.append(item)
            continue
        if isinstance(item, str):
            slots.append(CameraSlot(source=item))
            continue
        if isinstance(item, dict):
            unknown = set(item) - {"name", "source", "fallback"}
            if unknown:
                raise ValueError(f"Unknown camera setting(s): {', '.join(sorted(unknown))}")
            slots.append(
                CameraSlot(
                    name=str(item.get("name") or ""),
                    source=str(item.get("source") or ""),
                    fallback=_coerce("fallback", True, item.get("fallback", True)),
                )
            )
            continue
        return None
    return slots or [CameraSlot()]


def _coerce(field_name: str, current: Any, value: Any) -> Any:
    """Return ``value`` converted to the type of ``current``, or ``current`` if invalid."""
    if value is None:
        return current
    try:
        if isinstance(current, bool):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if isinstance(current, int):
            return int(value)
        if isinstance(current, float):
            return float(value)
        if isinstance(current, str):
            return str(value)
    except (TypeError, ValueError):
        return current
    return current


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from ``path`` (default: user settings file), tolerating any error."""
    target = path or default_settings_path()
    try:
        raw = json.loads(target.read_text())
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError) as exc:
        logging.warning("Ignoring unreadable settings file %s: %s", target, exc)
        return Settings()

    if not isinstance(raw, dict):
        logging.warning("Ignoring settings file %s: expected a JSON object.", target)
        return Settings()

    known = {f.name for f in fields(Settings)}
    settings = Settings()
    for key, value in raw.items():
        if key == "cameras":
            try:
                settings.cameras = parse_camera_slots(value) or settings.cameras
            except ValueError as exc:
                logging.warning("Ignoring cameras in %s: %s", target, exc)
        elif key in known:
            setattr(settings, key, _coerce(key, getattr(settings, key), value))
        elif key in ("camera_source", "camera_fallback") and "cameras" not in raw:
            # A file written by a single-camera version: it describes the only camera.
            setattr(settings, key, _coerce(key, getattr(settings, key), value))
        else:
            logging.debug("Ignoring unknown settings key %r in %s.", key, target)
    return settings


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Write ``settings`` atomically to ``path`` and return the path used."""
    target = path or default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings_to_dict(settings), indent=2)
    temp = target.with_suffix(".json.tmp")
    temp.write_text(payload + "\n")
    temp.replace(target)
    return target


def settings_to_dict(settings: Settings) -> dict[str, Any]:
    """Settings as JSON data, including the single-camera keys older versions read."""
    data = asdict(settings)
    data["camera_source"] = settings.camera_source
    data["camera_fallback"] = settings.camera_fallback
    return data


def source_to_setting(source: int | str | None) -> str:
    """Normalise a camera source into its persistent string form."""
    if source is None:
        return ""
    return str(source).strip()


def setting_to_source(value: str) -> int | str | None:
    """Inverse of :func:`source_to_setting`: numeric strings become indices."""
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    return text
