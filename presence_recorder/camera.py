from __future__ import annotations

import logging
from dataclasses import replace

import cv2

from presence_recorder.config import CameraConfig
from presence_recorder.devices import (
    DeviceNotFoundError,
    find_camera,
    is_network_source,
    list_cameras,
)


_KEEP = object()


class CameraError(RuntimeError):
    """Raised when no camera source could be opened."""


class CameraManager:
    """Opens the configured camera, preferring a named source and falling back.

    ``config.source`` may be an OpenCV index, a device name (Continuity Camera exposes
    the iPad as e.g. "iPad") or a stream URL. When a named source is missing the optional
    ``config.fallback`` is used instead; every (re)open tries the preferred source first,
    so an iPad that comes back into range is picked up automatically.
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._camera: cv2.VideoCapture | None = None
        self._source = config.source if config.source is not None else config.index
        self.known_devices = []
        self.active_label = "camera not open"
        self.using_fallback = False

    @property
    def is_open(self) -> bool:
        return self._camera is not None

    @property
    def source(self):
        return self._source

    def set_source(self, source, fallback=_KEEP) -> None:
        """Switch source; the camera is released and reopened on the next read."""
        self._source = source
        if fallback is not _KEEP:
            self.config = replace(self.config, fallback=fallback)
        self.release()

    def set_resolution(self, width: int, height: int) -> None:
        self.config = replace(self.config, width=width, height=height)
        self.release()

    def open(self) -> None:
        self.known_devices = [] if is_network_source(self._source) else list_cameras()
        self._camera = self._open_with_fallback(self._source)

    def read(self):
        if self._camera is None:
            self.open()

        ok, frame = self._camera.read()
        if ok and frame is not None:
            return frame

        logging.error("Camera frame read failed. Releasing camera and attempting reconnect.")
        self.release()
        self._camera = self._open_with_fallback(self._source)

        ok, frame = self._camera.read()
        if not ok or frame is None:
            self.release()
            raise CameraError("Camera reconnect succeeded but frame read still failed.")

        return frame

    def get_fps(self) -> float:
        if self._camera is None:
            return self.config.fps

        return float(self._camera.get(cv2.CAP_PROP_FPS))

    def release(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None

    def describe(self) -> str:
        """Human readable description of the open camera, e.g. ``iPad [1]``."""
        if self.using_fallback:
            return f"{self.active_label} (fallback; waiting for {self._source})"
        return self.active_label

    def _open_with_fallback(self, source) -> cv2.VideoCapture:
        candidates = [source]
        if self.config.fallback is not None and self.config.fallback != source:
            candidates.append(self.config.fallback)

        errors: list[str] = []
        for position, candidate in enumerate(candidates):
            try:
                camera, label = self._open_once(candidate)
            except Exception as exc:  # noqa: BLE001 - try the next candidate
                errors.append(str(exc).strip())
                continue

            self.using_fallback = position > 0
            self.active_label = label
            if self.using_fallback:
                logging.warning(
                    "Preferred camera %s unavailable, using fallback %s.", source, label
                )
            return camera

        raise CameraError("\n".join(dict.fromkeys(errors)) or "No camera source configured.")

    def _open_once(self, source) -> tuple[cv2.VideoCapture, str]:
        if is_network_source(source):
            camera = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not camera.isOpened():
                camera.release()
                raise CameraError(f"Could not open stream {source}.")
            return camera, str(source)

        index, label = self._resolve_index(source)
        return self._open_index(index), f"{label} [{index}]"

    def _resolve_index(self, source) -> tuple[int, str]:
        if not isinstance(source, str):
            return int(source), "camera"

        query = source.strip()
        if query.isdigit():
            index = int(query)
            name = next((d.name for d in self.known_devices if d.index == index), "camera")
            return index, name

        device = find_camera(query, self.known_devices)
        if device is None:
            self.known_devices = list_cameras()
            device = find_camera(query, self.known_devices)
        if device is None:
            raise DeviceNotFoundError(query, self.known_devices)
        return device.index, device.name

    def _open_index(self, index: int) -> cv2.VideoCapture:
        backends = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(cv2.CAP_ANY)

        last_error = f"Unable to initialize camera {index}."

        for backend in backends:
            camera = cv2.VideoCapture(index, backend)
            if not camera.isOpened():
                camera.release()
                last_error = f"Backend {backend} could not open camera index {index}."
                continue

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            camera.set(cv2.CAP_PROP_FPS, self.config.fps)

            ok, _ = camera.read()
            if ok:
                logging.info("Opened camera index %s using backend %s.", index, backend)
                return camera

            camera.release()
            last_error = (
                f"Backend {backend} opened camera {index} but failed to read the first frame."
            )

        raise CameraError(last_error)
