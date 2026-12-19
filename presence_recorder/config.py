from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

from presence_recorder.settings import (
    CameraSlot,
    Settings,
    setting_to_source,
    source_to_setting,
)

# Load environment variables from .env file
load_dotenv()

DETECTOR_BACKENDS = ("motion", "hog", "huggingface")

# -----------------------------------------------------------------------------
# User configuration
# -----------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
# Telegram user IDs allowed to send commands to the bot (/clip, /status), comma separated.
# An empty list means nobody can record: /start replies with the caller's ID.
TELEGRAM_ALLOWED_USERS = os.getenv("TELEGRAM_ALLOWED_USERS", "")
TELEGRAM_BOT_ENABLED = True  # Command bot (/clip N seconds on demand)
MAX_CLIP_SECONDS = 60

DETECTOR_BACKEND = "motion"  # Options: "motion", "hog", "huggingface"
HUGGINGFACE_MODEL_NAME = "hustvl/yolos-tiny"

CAMERA_INDEX = 0
OUTPUT_DIR = Path("recordings")
MAX_CAMERAS = 4  # cameras recorded at the same time; each gets its own thread
MAX_CAMERA_NAME_LENGTH = 32
WINDOW_NAME = "Whozbin Activity Recorder"

PRESENCE_TRIGGER_SECONDS = 2.0
ABSENCE_STOP_SECONDS = 5.0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
DEFAULT_RECORDING_FPS = 20.0
CAMERA_RECONNECT_DELAY_SECONDS = 2.0

DETECTION_RESIZE_WIDTH = 960
MIN_DETECTION_CONFIDENCE = 0.25
MIN_DETECTION_HEIGHT = 96

HOG_WIN_STRIDE = (8, 8)
HOG_PADDING = (8, 8)
HOG_SCALE = 1.05
HOG_HIT_THRESHOLD = 0.0
HOG_GROUP_THRESHOLD = 2.0

MOTION_HISTORY = 120
MOTION_VAR_THRESHOLD = 32.0
MOTION_DETECT_SHADOWS = False
MOTION_LEARNING_RATE = -1.0
MOTION_BLUR_KERNEL_SIZE = 7
MOTION_THRESHOLD_VALUE = 200
MOTION_MORPH_KERNEL_SIZE = 5
MOTION_MIN_AREA = 2500
MOTION_WARMUP_FRAMES = 45

HUGGINGFACE_THRESHOLD = 0.55
PERSON_LABELS = ("person",)

TELEGRAM_UPLOAD_TIMEOUT = (10, 300)
TELEGRAM_MAX_RETRIES = 3

# Camera source is configured through the TUI / settings file ("iPad" selects the
# Continuity Camera by name, a number selects an OpenCV index, a URL opens a stream).
CAMERA_RESOLUTIONS = ((1920, 1080), (1280, 720), (960, 540), (640, 480))

# New features
MANUAL_RECORDING_MODE = False  # When True, recording only starts/stops with keybind ('r' key). Set to True to override automatic detection-based recording.
VIDEO_SEGMENT_DURATION_SECONDS = 15.0  # Split videos into segments of this duration

TELEGRAM_UPLOADS_ENABLED = True
PREVIEW_ENABLED = True  # Draw the overlay / live preview in the dashboard


@dataclass(frozen=True, slots=True)
class TelegramConfig:
    bot_token: str
    chat_id: str
    upload_timeout: tuple[int, int]
    max_retries: int
    uploads_enabled: bool = True  # runtime switch driven by the dashboard
    allowed_users: tuple[int, ...] = ()  # Telegram user IDs allowed to command the bot
    bot_enabled: bool = True

    @property
    def enabled(self) -> bool:
        invalid_values = {
            "",
            "YOUR_TELEGRAM_BOT_TOKEN",
            "YOUR_TELEGRAM_CHAT_ID",
        }
        return (
            self.bot_token not in invalid_values and self.chat_id not in invalid_values
        )


@dataclass(frozen=True, slots=True)
class CameraConfig:
    index: int
    width: int
    height: int
    fps: float
    reconnect_delay_seconds: float
    source: str | int | None = None  # None -> use index
    fallback: str | int | None = None  # used when a named source is unavailable
    preview_enabled: bool = True


@dataclass(frozen=True, slots=True)
class RecordingConfig:
    output_dir: Path
    trigger_seconds: float
    stop_seconds: float
    default_fps: float
    manual_mode: bool
    segment_duration_seconds: float


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    backend: str
    resize_width: int
    min_confidence: float
    min_detection_height: int
    hog_win_stride: tuple[int, int]
    hog_padding: tuple[int, int]
    hog_scale: float
    hog_hit_threshold: float
    hog_group_threshold: float
    motion_history: int
    motion_var_threshold: float
    motion_detect_shadows: bool
    motion_learning_rate: float
    motion_blur_kernel_size: int
    motion_threshold_value: int
    motion_morph_kernel_size: int
    motion_min_area: int
    motion_warmup_frames: int
    huggingface_model_name: str
    huggingface_threshold: float
    person_labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DisplayConfig:
    window_name: str


@dataclass(frozen=True, slots=True)
class AppConfig:
    telegram: TelegramConfig
    camera: CameraConfig
    recording: RecordingConfig
    detector: DetectorConfig
    display: DisplayConfig


def build_config(settings: Settings | None = None) -> AppConfig:
    """Build the app config from module defaults, optionally overridden by ``settings``."""
    settings = settings or Settings()
    source: str | int | None = setting_to_source(settings.camera_source)
    fallback_source: str | int | None = None
    if source is not None:
        fallback_source = CAMERA_INDEX if settings.camera_fallback else None

    return AppConfig(
        telegram=TelegramConfig(
            bot_token=TELEGRAM_BOT_TOKEN.strip(),
            chat_id=TELEGRAM_CHAT_ID.strip(),
            upload_timeout=TELEGRAM_UPLOAD_TIMEOUT,
            max_retries=TELEGRAM_MAX_RETRIES,
            uploads_enabled=settings.telegram_uploads and TELEGRAM_UPLOADS_ENABLED,
            allowed_users=parse_user_ids(TELEGRAM_ALLOWED_USERS),
            bot_enabled=TELEGRAM_BOT_ENABLED,
        ),
        camera=CameraConfig(
            index=CAMERA_INDEX,
            width=settings.camera_width or CAMERA_WIDTH,
            height=settings.camera_height or CAMERA_HEIGHT,
            fps=DEFAULT_RECORDING_FPS,
            reconnect_delay_seconds=CAMERA_RECONNECT_DELAY_SECONDS,
            source=source,
            fallback=fallback_source,
            preview_enabled=settings.preview_enabled,
        ),
        recording=RecordingConfig(
            output_dir=OUTPUT_DIR,
            trigger_seconds=settings.trigger_seconds,
            stop_seconds=settings.stop_seconds,
            default_fps=DEFAULT_RECORDING_FPS,
            manual_mode=settings.manual_mode,
            segment_duration_seconds=settings.segment_seconds,
        ),
        detector=DetectorConfig(
            backend=(settings.detector_backend or DETECTOR_BACKEND).strip().lower(),
            resize_width=DETECTION_RESIZE_WIDTH,
            min_confidence=MIN_DETECTION_CONFIDENCE,
            min_detection_height=MIN_DETECTION_HEIGHT,
            hog_win_stride=HOG_WIN_STRIDE,
            hog_padding=HOG_PADDING,
            hog_scale=HOG_SCALE,
            hog_hit_threshold=HOG_HIT_THRESHOLD,
            hog_group_threshold=HOG_GROUP_THRESHOLD,
            motion_history=MOTION_HISTORY,
            motion_var_threshold=MOTION_VAR_THRESHOLD,
            motion_detect_shadows=MOTION_DETECT_SHADOWS,
            motion_learning_rate=MOTION_LEARNING_RATE,
            motion_blur_kernel_size=MOTION_BLUR_KERNEL_SIZE,
            motion_threshold_value=MOTION_THRESHOLD_VALUE,
            motion_morph_kernel_size=MOTION_MORPH_KERNEL_SIZE,
            motion_min_area=MOTION_MIN_AREA,
            motion_warmup_frames=MOTION_WARMUP_FRAMES,
            huggingface_model_name=HUGGINGFACE_MODEL_NAME,
            huggingface_threshold=HUGGINGFACE_THRESHOLD,
            person_labels=tuple(label.lower() for label in PERSON_LABELS),
        ),
        display=DisplayConfig(window_name=WINDOW_NAME),
    )


@dataclass(frozen=True, slots=True)
class CameraSetup:
    """One camera to record: its label ("" for the unnamed single camera) and config."""

    name: str
    config: AppConfig


def camera_folder_name(name: str) -> str:
    """Folder-safe form of a camera label, e.g. ``"Cucina sud"`` -> ``"cucina-sud"``."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug[:MAX_CAMERA_NAME_LENGTH].rstrip("-")


def camera_setup(template: AppConfig, name: str, source, fallback: bool = True) -> CameraSetup:
    """Build the config of one camera from ``template`` (resolution, timers, detector...).

    Named cameras record in ``recordings/<name>/``; an unnamed one keeps the plain
    ``recordings/`` folder. ``source`` is None for the default camera.
    """
    source = setting_to_source(source) if isinstance(source, str) else source
    may_fall_back = bool(fallback) and source is not None
    output_dir = OUTPUT_DIR / camera_folder_name(name) if name.strip() else OUTPUT_DIR
    config = replace(
        template,
        camera=replace(
            template.camera,
            source=source,
            fallback=template.camera.index if may_fall_back else None,
        ),
        recording=replace(template.recording, output_dir=output_dir),
    )
    return CameraSetup(name.strip(), config)


def build_camera_setups(settings: Settings) -> list[CameraSetup]:
    """Configs of every configured camera; the first one is the primary camera."""
    slots = settings.cameras
    if len(slots) > MAX_CAMERAS:
        raise ValueError(f"At most {MAX_CAMERAS} cameras are supported, {len(slots)} configured.")

    named = len(slots) > 1
    folders: set[str] = set()
    setups = []
    for slot in slots:
        name = slot.name.strip()
        if named and not name:
            raise ValueError("Give every camera a name (Settings → Camera → Name).")
        folder = camera_folder_name(name)
        if name and not folder:
            raise ValueError(f"Camera name {name!r} has no letters or digits.")
        if folder and folder in folders:
            raise ValueError(f"Camera name {name!r} is already used.")
        folders.add(folder)
        template = build_config(settings) if not setups else setups[0].config
        setups.append(camera_setup(template, name, slot.source, slot.fallback))
    return setups


def parse_user_ids(raw: str) -> tuple[int, ...]:
    """Parse ``"123, 456"`` into user IDs, ignoring anything that is not an integer."""
    ids = []
    for part in raw.split(","):
        try:
            ids.append(int(part.strip()))
        except ValueError:
            continue
    return tuple(ids)


def config_to_settings(config: AppConfig) -> Settings:
    """Derive the persistent settings represented by an :class:`AppConfig`."""
    return Settings(
        cameras=[CameraSlot(source=source_to_setting(config.camera.source), fallback=config.camera.fallback is not None)],
        camera_width=config.camera.width,
        camera_height=config.camera.height,
        detector_backend=config.detector.backend,
        manual_mode=config.recording.manual_mode,
        trigger_seconds=config.recording.trigger_seconds,
        stop_seconds=config.recording.stop_seconds,
        segment_seconds=config.recording.segment_duration_seconds,
        preview_enabled=config.camera.preview_enabled,
        telegram_uploads=config.telegram.uploads_enabled,
    )
