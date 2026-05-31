from __future__ import annotations

import logging
from types import SimpleNamespace

import cv2

from presence_recorder.config import DetectorConfig
from presence_recorder.detectors.common import resize_for_detection
from presence_recorder.models import Detection


class HuggingFacePersonDetector:
    """Optional detector backend using a pretrained Hugging Face object detection model."""

    backend_name = "huggingface"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._torch = self._import_torch()
        self._processor_cls, self._model_cls = self._import_transformers()
        self.device = self._select_device()
        self.image_processor = self._processor_cls.from_pretrained(
            self.config.huggingface_model_name
        )
        self.model = self._model_cls.from_pretrained(self.config.huggingface_model_name)
        self.model.to(self.device)
        self.model.eval()
        logging.info(
            "Loaded Hugging Face detector %s on %s.",
            self.config.huggingface_model_name,
            self.device,
        )

    def detect(self, frame) -> list[Detection]:
        processed_frame, scale_x, scale_y = resize_for_detection(
            frame, self.config.resize_width
        )
        rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

        inputs = self.image_processor(images=rgb_frame, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with self._torch.no_grad():
            outputs = self.model(**inputs)

        cpu_outputs = SimpleNamespace(
            logits=outputs.logits.detach().cpu(),
            pred_boxes=outputs.pred_boxes.detach().cpu(),
        )
        target_sizes = self._torch.tensor(
            [[processed_frame.shape[0], processed_frame.shape[1]]]
        )
        results = self.image_processor.post_process_object_detection(
            cpu_outputs,
            threshold=self.config.huggingface_threshold,
            target_sizes=target_sizes,
        )[0]

        detections: list[Detection] = []
        for score, label, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            label_name = (
                self.model.config.id2label[int(label)].strip().lower().replace("_", " ")
            )
            if label_name not in self.config.person_labels:
                continue

            x1, y1, x2, y2 = box.tolist()
            detections.append(
                Detection(
                    x1=max(0, int(x1 / scale_x)),
                    y1=max(0, int(y1 / scale_y)),
                    x2=max(0, int(x2 / scale_x)),
                    y2=max(0, int(y2 / scale_y)),
                    confidence=float(score),
                    label=label_name,
                )
            )

        return detections

    @staticmethod
    def _import_torch():
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "The Hugging Face detector requires PyTorch. Install it with the packages listed in requirements-hf.txt."
            ) from exc
        return torch

    @staticmethod
    def _import_transformers():
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
        except ImportError as exc:
            raise RuntimeError(
                "The Hugging Face detector requires transformers. Install it with the packages listed in requirements-hf.txt."
            ) from exc
        return AutoImageProcessor, AutoModelForObjectDetection

    def _select_device(self):
        if (
            hasattr(self._torch.backends, "mps")
            and self._torch.backends.mps.is_available()
        ):
            return self._torch.device("mps")
        return self._torch.device("cpu")
