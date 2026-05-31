from __future__ import annotations

from presence_recorder.config import DetectorConfig
from presence_recorder.detectors.hog import HOGPersonDetector
from presence_recorder.detectors.motion import MotionDetector


def create_detector(config: DetectorConfig):
    if config.backend == "motion":
        return MotionDetector(config)

    if config.backend == "hog":
        return HOGPersonDetector(config)

    if config.backend == "huggingface":
        from presence_recorder.detectors.huggingface import HuggingFacePersonDetector

        return HuggingFacePersonDetector(config)

    raise ValueError(f"Unsupported detector backend: {config.backend}")
