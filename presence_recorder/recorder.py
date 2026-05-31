from __future__ import annotations

import logging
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

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def output_path(self) -> Optional[Path]:
        return self._output_path

    def start(self, frame_shape, fps: float) -> Path:
        if self.is_recording:
            assert self._output_path is not None
            return self._output_path

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
        return completed_path
