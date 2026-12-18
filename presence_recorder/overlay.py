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
        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            (0, 200, 0),
            2,
        )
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

    mode = "MANUAL" if recording_config.manual_mode else "AUTO"
    lines = [
        f"Recording: {'YES' if recording_enabled else 'NO'}  [{mode}]",
        f"Detected regions: {len(detections)}",
    ]

    if recording_enabled:
        if state.recording_started_at is not None:
            total_duration = now - state.recording_started_at
            lines.append(f"Recording duration: {total_duration:.1f}s")
        # Show current segment duration
        if state.segment_started_at is not None:
            segment_duration = now - state.segment_started_at
            remaining = max(0.0, recording_config.segment_duration_seconds - segment_duration)
            lines.append(f"Segment: {segment_duration:.1f}s (next in {remaining:.1f}s)")
        if state.clip_until is not None:
            lines.append(f"On-demand clip: {max(0.0, state.clip_until - now):.1f}s left")
        elif state.inactivity_started_at is not None:
            remaining = max(
                0.0, recording_config.stop_seconds - (now - state.inactivity_started_at)
            )
            lines.append(f"Stop in: {remaining:.1f}s if no activity returns")
        else:
            lines.append("Stop timer: idle")
        if state.manual_recording_active:
            lines.append("Mode: MANUAL (press 'r' to stop)")
    else:
        if state.activity_started_at is not None:
            remaining = max(
                0.0,
                recording_config.trigger_seconds - (now - state.activity_started_at),
            )
            lines.append(f"Record in: {remaining:.1f}s if activity continues")
        else:
            lines.append("Record timer: waiting for activity")
        if recording_config.manual_mode:
            lines.append("Mode: MANUAL (press 'r' to start)")

    y = 30
    for line in lines:
        cv2.putText(
            frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        y += 30
