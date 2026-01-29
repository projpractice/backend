from __future__ import annotations

from statistics import mean, median
from typing import Dict, Iterable, List, Optional, Sequence

from app.config import Settings
from app.schemas import BoundingBoxSchema


def _lower_set(values: Iterable[str]) -> set[str]:
    return {value.lower() for value in values}


def compute_stats(
    detections: Sequence[BoundingBoxSchema],
    image_width: Optional[int],
    image_height: Optional[int],
    conf_threshold: Optional[float],
    config: Settings,
) -> Dict[str, Optional[float]]:
    """
    Compute per-request statistics based on configured labels and thresholds.

    All calculations operate on detections filtered by confidence threshold.
    """

    threshold = (
        conf_threshold
        if conf_threshold is not None
        else config.conf_threshold_default
    )
    filtered = [det for det in detections if det.confidence >= threshold]

    dog_labels = _lower_set(config.dog_labels)
    dog_nomuzzle_labels = _lower_set(config.dog_nomuzzle_labels)
    dog_muzzle_labels = _lower_set(config.dog_muzzle_labels)
    all_dog_labels = dog_labels | dog_nomuzzle_labels | dog_muzzle_labels

    def is_label(det: BoundingBoxSchema, valid_labels: set[str]) -> bool:
        return det.label.lower() in valid_labels

    dog_detections = [det for det in filtered if is_label(det, all_dog_labels)]
    nomuzzle_detections = [
        det for det in filtered if is_label(det, dog_nomuzzle_labels)
    ]
    muzzle_detections = [
        det for det in filtered if is_label(det, dog_muzzle_labels)
    ]

    dogs_total = len(dog_detections)
    dogs_nomuzzle = len(nomuzzle_detections)
    dogs_muzzle = len(muzzle_detections)
    nomuzzle_rate = (
        dogs_nomuzzle / dogs_total if dogs_total > 0 else 0.0
    )

    conf_values = [det.confidence for det in nomuzzle_detections]
    conf_mean_nomuzzle = mean(conf_values) if conf_values else None

    if conf_values:
        conf_median_nomuzzle: Optional[float] = median(conf_values)
    else:
        conf_median_nomuzzle = None

    low_conf_nomuzzle_count = sum(
        1 for det in nomuzzle_detections if det.confidence < config.low_conf_threshold
    )

    bbox_area_median_dog: Optional[float]
    small_dog_count: int
    if not dog_detections or not image_width or not image_height:
        bbox_area_median_dog = None
        small_dog_count = 0
    else:
        frame_area = image_width * image_height
        areas = []
        for det in dog_detections:
            width = max(det.x_max - det.x_min, 0)
            height = max(det.y_max - det.y_min, 0)
            areas.append((width * height) / frame_area if frame_area else 0.0)
        bbox_area_median_dog = median(areas) if areas else None
        small_dog_count = sum(
            1 for area in areas if area < config.small_dog_area_threshold
        )

    return {
        "dogs_total": dogs_total,
        "dogs_nomuzzle": dogs_nomuzzle,
        "dogs_muzzle": dogs_muzzle,
        "nomuzzle_rate": nomuzzle_rate,
        "conf_mean_nomuzzle": conf_mean_nomuzzle,
        "conf_median_nomuzzle": conf_median_nomuzzle,
        "low_conf_nomuzzle_count": low_conf_nomuzzle_count,
        "bbox_area_median_dog": bbox_area_median_dog,
        "small_dog_count": small_dog_count,
    }
