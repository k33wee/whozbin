from __future__ import annotations

import cv2


def resize_for_detection(frame, resize_width: int):
    height, width = frame.shape[:2]
    if width <= resize_width:
        return frame, 1.0, 1.0

    scale = resize_width / float(width)
    resized = cv2.resize(frame, (int(width * scale), int(height * scale)))
    return resized, scale, scale
