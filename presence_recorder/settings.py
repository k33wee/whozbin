"""Persistent, user-editable settings shared by the TUI, the CLI and the config module.

Settings are stored as JSON so the TUI can rewrite them at runtime. Every field has a
default that mirrors `presence_recorder.config`; a missing or invalid file simply falls
back to the defaults, so deleting the file is always a safe "reset".
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

SETTINGS_ENV_VAR = "WHOZBIN_SETTINGS_FILE"


def default_settings_path() -> Path:
    override = os.getenv(SETTINGS_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "whozbin" / "settings.json"


@dataclass(slots=True)
class Settings:
    """Runtime settings that can be changed live and persisted between runs."""

    camera_source: str = ""  # "", device index ("1"), device name ("iPad"), or URL
    camera_fallback: bool = True  # fall back to the default camera if the source is missing
    camera_width: int = 1280
    camera_height: int = 720

    detector_backend: str = "motion"  # motion | hog | huggingface

    manual_mode: bool = False
    trigger_seconds: float = 2.0
    stop_seconds: float = 5.0
    segment_seconds: float = 15.0

    telegram_uploads: bool = True
    preview_enabled: bool = True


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
    settings = Settings()
    target = path or default_settings_path()
    try:
        raw = json.loads(target.read_text())
    except FileNotFoundError:
        return settings
    except (OSError, ValueError) as exc:
        logging.warning("Ignoring unreadable settings file %s: %s", target, exc)
        return settings

    if not isinstance(raw, dict):
        logging.warning("Ignoring settings file %s: expected a JSON object.", target)
        return settings

    known = {f.name for f in fields(Settings)}
    for key, value in raw.items():
        if key in known:
            setattr(settings, key, _coerce(key, getattr(settings, key), value))
        else:
            logging.debug("Ignoring unknown settings key %r in %s.", key, target)
    return settings


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Write ``settings`` atomically to ``path`` and return the path used."""
    target = path or default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(settings), indent=2)
    temp = target.with_suffix(".json.tmp")
    temp.write_text(payload + "\n")
    temp.replace(target)
    return target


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
