from __future__ import annotations

import logging
import time

import cv2

from presence_recorder.config import CameraConfig


class CameraManager:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._camera: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._camera = self._open_camera_once()

    def read(self):
        if self._camera is None:
            self.open()

        ok, frame = self._camera.read()
        if ok and frame is not None:
            return frame

        logging.error(
            "Camera frame read failed. Releasing camera and attempting reconnect."
        )
        self.release()
        self._camera = self._reconnect()

        ok, frame = self._camera.read()
        if not ok or frame is None:
            raise RuntimeError(
                "Camera reconnect succeeded but frame read still failed."
            )

        return frame

    def get_fps(self) -> float:
        if self._camera is None:
            return self.config.fps

        return float(self._camera.get(cv2.CAP_PROP_FPS))

    def release(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None

    def _reconnect(self) -> cv2.VideoCapture:
        while True:
            try:
                logging.warning("Attempting to reconnect to the camera.")
                return self._open_camera_once()
            except Exception as exc:
                logging.error("Camera reconnect failed: %s", exc)
                time.sleep(self.config.reconnect_delay_seconds)

    def _open_camera_once(self) -> cv2.VideoCapture:
        backends = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(cv2.CAP_ANY)

        last_error = "Unable to initialize camera."

        for backend in backends:
            camera = cv2.VideoCapture(self.config.index, backend)
            if not camera.isOpened():
                camera.release()
                last_error = f"Backend {backend} could not open camera index {self.config.index}."
                continue

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            camera.set(cv2.CAP_PROP_FPS, self.config.fps)

            ok, _ = camera.read()
            if ok:
                logging.info(
                    "Opened camera index %s using backend %s.",
                    self.config.index,
                    backend,
                )
                return camera

            camera.release()
            last_error = (
                f"Backend {backend} opened camera but failed to read the first frame."
            )

        raise RuntimeError(last_error)
