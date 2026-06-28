from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# -----------------------------------------------------------------------------
# User configuration
# -----------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

DETECTOR_BACKEND = "motion"  # Options: "motion", "hog", "huggingface"
HUGGINGFACE_MODEL_NAME = "hustvl/yolos-tiny"

CAMERA_INDEX = 0
OUTPUT_DIR = Path("recordings")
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

# New features
MANUAL_RECORDING_MODE = False  # When True, recording only starts/stops with keybind ('r' key). Set to True to override automatic detection-based recording.
VIDEO_SEGMENT_DURATION_SECONDS = 15.0  # Split videos into segments of this duration


@dataclass(frozen=True, slots=True)
class TelegramConfig:
    bot_token: str
    chat_id: str
    upload_timeout: tuple[int, int]
    max_retries: int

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


def build_config() -> AppConfig:
    return AppConfig(
        telegram=TelegramConfig(
            bot_token=TELEGRAM_BOT_TOKEN.strip(),
            chat_id=TELEGRAM_CHAT_ID.strip(),
            upload_timeout=TELEGRAM_UPLOAD_TIMEOUT,
            max_retries=TELEGRAM_MAX_RETRIES,
        ),
        camera=CameraConfig(
            index=CAMERA_INDEX,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=DEFAULT_RECORDING_FPS,
            reconnect_delay_seconds=CAMERA_RECONNECT_DELAY_SECONDS,
        ),
        recording=RecordingConfig(
            output_dir=OUTPUT_DIR,
            trigger_seconds=PRESENCE_TRIGGER_SECONDS,
            stop_seconds=ABSENCE_STOP_SECONDS,
            default_fps=DEFAULT_RECORDING_FPS,
            manual_mode=MANUAL_RECORDING_MODE,
            segment_duration_seconds=VIDEO_SEGMENT_DURATION_SECONDS,
        ),
        detector=DetectorConfig(
            backend=DETECTOR_BACKEND.strip().lower(),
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
