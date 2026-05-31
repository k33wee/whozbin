from __future__ import annotations

import cv2

from presence_recorder.config import DetectorConfig
from presence_recorder.detectors.common import resize_for_detection
from presence_recorder.models import Detection


class HOGPersonDetector:
    """CPU-only person detector based on OpenCV's built-in HOG + SVM model."""

    backend_name = "hog"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame) -> list[Detection]:
        processed_frame, scale_x, scale_y = resize_for_detection(
            frame, self.config.resize_width
        )
        rects, weights = self.hog.detectMultiScale(
            processed_frame,
            winStride=self.config.hog_win_stride,
            padding=self.config.hog_padding,
            scale=self.config.hog_scale,
            hitThreshold=self.config.hog_hit_threshold,
            groupThreshold=self.config.hog_group_threshold,
        )

        detections: list[Detection] = []
        for (x, y, w, h), weight in zip(rects, weights):
            confidence = float(weight)
            if (
                confidence < self.config.min_confidence
                or h < self.config.min_detection_height
            ):
                continue

            detections.append(
                Detection(
                    x1=int(x / scale_x),
                    y1=int(y / scale_y),
                    x2=int((x + w) / scale_x),
                    y2=int((y + h) / scale_y),
                    confidence=confidence,
                    label="person",
                )
            )

        return detections
