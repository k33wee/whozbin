from __future__ import annotations

import cv2

from presence_recorder.config import DetectorConfig
from presence_recorder.detectors.common import resize_for_detection
from presence_recorder.models import Detection


class MotionDetector:
    """Static-camera motion detector based on OpenCV MOG2 background subtraction."""

    backend_name = "motion"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config.motion_history,
            varThreshold=self.config.motion_var_threshold,
            detectShadows=self.config.motion_detect_shadows,
        )
        self.warmup_frames_remaining = max(0, self.config.motion_warmup_frames)

        blur_kernel_size = max(1, self.config.motion_blur_kernel_size)
        if blur_kernel_size % 2 == 0:
            blur_kernel_size += 1
        self.blur_kernel_size = (blur_kernel_size, blur_kernel_size)

        morph_kernel_size = max(1, self.config.motion_morph_kernel_size)
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size),
        )

    def detect(self, frame) -> list[Detection]:
        processed_frame, scale_x, scale_y = resize_for_detection(
            frame, self.config.resize_width
        )

        if self.blur_kernel_size[0] > 1:
            processed_frame = cv2.GaussianBlur(
                processed_frame, self.blur_kernel_size, 0
            )

        foreground_mask = self.background_subtractor.apply(
            processed_frame,
            learningRate=self.config.motion_learning_rate,
        )

        if self.warmup_frames_remaining > 0:
            self.warmup_frames_remaining -= 1
            return []

        _, thresholded_mask = cv2.threshold(
            foreground_mask,
            self.config.motion_threshold_value,
            255,
            cv2.THRESH_BINARY,
        )
        cleaned_mask = cv2.morphologyEx(
            thresholded_mask,
            cv2.MORPH_OPEN,
            self.morph_kernel,
        )
        cleaned_mask = cv2.morphologyEx(
            cleaned_mask,
            cv2.MORPH_CLOSE,
            self.morph_kernel,
        )
        cleaned_mask = cv2.dilate(cleaned_mask, self.morph_kernel, iterations=2)

        contours, _ = cv2.findContours(
            cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: list[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.config.motion_min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            detections.append(
                Detection(
                    x1=max(0, int(x / scale_x)),
                    y1=max(0, int(y / scale_y)),
                    x2=max(0, int((x + w) / scale_x)),
                    y2=max(0, int((y + h) / scale_y)),
                    confidence=1.0,
                    label="motion",
                )
            )

        detections.sort(
            key=lambda detection: (
                (detection.x2 - detection.x1) * (detection.y2 - detection.y1)
            ),
            reverse=True,
        )
        return detections
