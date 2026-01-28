from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import Settings


@dataclass
class BoundingBox:
    label: str
    confidence: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class MuzzleDetector:
    """Wrapper around a YOLO model that knows how to parse detections."""

    def __init__(self, settings: Settings):
        self._settings = settings
        weights_path = settings.model_path
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {weights_path}. "
                "Place the trained weights there or configure MODEL_PATH."
            )
        self._model = YOLO(str(weights_path))
        self._class_names = self._model.names

    def _predict(self, frame: np.ndarray) -> Sequence[BoundingBox]:
        """Run inference on a single frame and return parsed bounding boxes."""
        result = self._model(
            frame,
            conf=self._settings.confidence_threshold,
            device=self._settings.device,
        )[0]
        detections: List[BoundingBox] = []
        if not hasattr(result, "boxes") or result.boxes is None:
            return detections

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_idx = int(box.cls[0])
            label = self._class_names.get(cls_idx, f"class_{cls_idx}")
            detections.append(
                BoundingBox(
                    label=label,
                    confidence=conf,
                    x_min=int(x1),
                    y_min=int(y1),
                    x_max=int(x2),
                    y_max=int(y2),
                )
            )
        return detections

    def detect(self, frame: np.ndarray) -> List[BoundingBox]:
        """Return detections for the given image."""
        return list(self._predict(frame))

    def annotate(self, frame: np.ndarray) -> Tuple[np.ndarray, List[BoundingBox]]:
        """Draw bounding boxes on the frame and return it alongside raw detections."""
        detections = self._predict(frame)
        annotated = frame.copy()
        for det in detections:
            color = (0, 200, 0) if "muzzle" in det.label.lower() else (20, 20, 220)
            cv2.rectangle(annotated, (det.x_min, det.y_min), (det.x_max, det.y_max), color, 2)
            caption = f"{det.label}: {det.confidence:.2f}"
            cv2.putText(
                annotated,
                caption,
                (det.x_min, max(0, det.y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                lineType=cv2.LINE_AA,
            )
        return annotated, list(detections)


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR array."""
    bytes_array = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(bytes_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode the provided image.")
    return image
