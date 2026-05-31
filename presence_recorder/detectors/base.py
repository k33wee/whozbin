from __future__ import annotations

from typing import Protocol

from presence_recorder.models import Detection


class PersonDetector(Protocol):
    backend_name: str

    def detect(self, frame) -> list[Detection]:
        ...
