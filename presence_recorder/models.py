from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True, slots=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "activity"


@dataclass(slots=True)
class RecorderState:
    activity_started_at: Optional[float] = None
    inactivity_started_at: Optional[float] = None
    recording_started_at: Optional[float] = None
    output_path: Optional[Path] = None
    manual_recording_active: bool = False
    segment_started_at: Optional[float] = None
    clip_until: Optional[float] = None  # deadline of an on-demand clip
    activity_detected: bool = False
    detection_count: int = 0
