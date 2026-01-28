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
        return self._non_max_suppression(detections)

    @staticmethod
    def _intersection_over_union(a: BoundingBox, b: BoundingBox) -> float:
        """Return IoU for two boxes defined in absolute pixel coordinates."""
        inter_x_min = max(a.x_min, b.x_min)
        inter_y_min = max(a.y_min, b.y_min)
        inter_x_max = min(a.x_max, b.x_max)
        inter_y_max = min(a.y_max, b.y_max)

        inter_w = max(0, inter_x_max - inter_x_min)
        inter_h = max(0, inter_y_max - inter_y_min)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0

        area_a = max(0, a.x_max - a.x_min) * max(0, a.y_max - a.y_min)
        area_b = max(0, b.x_max - b.x_min) * max(0, b.y_max - b.y_min)
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    def _non_max_suppression(self, boxes: Sequence[BoundingBox]) -> List[BoundingBox]:
        """Apply class-agnostic NMS with the configured IoU threshold."""
        threshold = self._settings.nms_threshold
        if not boxes or threshold <= 0:
            return list(boxes)

        keep: List[BoundingBox] = []
        for candidate in sorted(boxes, key=lambda bbox: bbox.confidence, reverse=True):
            if all(self._intersection_over_union(candidate, kept) < threshold for kept in keep):
                keep.append(candidate)
        return keep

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
