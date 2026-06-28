from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from presence_recorder.config import RecordingConfig


class VideoRecorder:
    def __init__(self, config: RecordingConfig) -> None:
        self.config = config
        self._writer: Optional[cv2.VideoWriter] = None
        self._output_path: Optional[Path] = None
        self._segment_start_time: Optional[float] = None

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def output_path(self) -> Optional[Path]:
        return self._output_path

    @property
    def segment_start_time(self) -> Optional[float]:
        return self._segment_start_time

    def start(self, frame_shape, fps: float) -> Path:
        if self.is_recording:
            assert self._output_path is not None
            return self._output_path

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = self.config.output_dir / f"output_{timestamp}.mp4"

        height, width = frame_shape[:2]
        normalized_fps = fps if fps and fps > 1 else self.config.default_fps

        for codec in ("mp4v", "avc1"):
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*codec),
                normalized_fps,
                (width, height),
            )
            if writer.isOpened():
                self._writer = writer
                self._output_path = output_path
                self._segment_start_time = time.monotonic()
                logging.info(
                    "Started recording to %s using codec %s at %.2f FPS.",
                    output_path,
                    codec,
                    normalized_fps,
                )
                return output_path
            writer.release()

        raise RuntimeError(
            "Failed to create a video writer with MP4-compatible codecs (mp4v, avc1)."
        )

    def write(self, frame) -> None:
        if self._writer is not None:
            self._writer.write(frame)

    def stop(self) -> Optional[Path]:
        if self._writer is not None:
            self._writer.release()

        completed_path = self._output_path
        self._writer = None
        self._output_path = None
        self._segment_start_time = None
        return completed_path

    def should_rotate_segment(self, now: float) -> bool:
        """Check if the current segment has exceeded the segment duration."""
        if not self.is_recording or self._segment_start_time is None:
            return False
        return (now - self._segment_start_time) >= self.config.segment_duration_seconds

    def rotate_segment(self, frame_shape, fps: float) -> Optional[Path]:
        """Stop current segment and start a new one. Returns the completed segment path."""
        completed_path = self.stop()
        if completed_path:
            logging.info("Segment completed after %.2fs: %s",
                        self.config.segment_duration_seconds, completed_path)
        # Start new segment
        self.start(frame_shape, fps)
        return completed_path
