from __future__ import annotations

import cv2

from presence_recorder.config import RecordingConfig
from presence_recorder.models import Detection, RecorderState


def draw_overlay(
    frame,
    detections: list[Detection],
    state: RecorderState,
    recording_enabled: bool,
    now: float,
    recording_config: RecordingConfig,
) -> None:
    for detection in detections:
        cv2.rectangle(frame, (detection.x1, detection.y1), (detection.x2, detection.y2), (0, 200, 0), 2)
        label = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (detection.x1, max(20, detection.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2,
        )

    lines = [
        f"Recording: {'YES' if recording_enabled else 'NO'}",
        f"People detected: {len(detections)}",
    ]

    if recording_enabled:
        if state.recording_started_at is not None:
            lines.append(f"Recording duration: {now - state.recording_started_at:.1f}s")
        if state.absence_started_at is not None:
            remaining = max(0.0, recording_config.stop_seconds - (now - state.absence_started_at))
            lines.append(f"Stop in: {remaining:.1f}s if no person returns")
        else:
            lines.append("Stop timer: idle")
    else:
        if state.presence_started_at is not None:
            remaining = max(0.0, recording_config.trigger_seconds - (now - state.presence_started_at))
            lines.append(f"Record in: {remaining:.1f}s if person stays")
        else:
            lines.append("Record timer: waiting for person")

    y = 30
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 30
