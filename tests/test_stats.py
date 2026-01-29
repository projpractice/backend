import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.schemas import BoundingBoxSchema
from app.stats import compute_stats


def make_box(
    label: str,
    confidence: float,
    x_min: int = 0,
    y_min: int = 0,
    x_max: int = 10,
    y_max: int = 10,
) -> BoundingBoxSchema:
    return BoundingBoxSchema(
        label=label,
        confidence=confidence,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def test_compute_stats_empty():
    settings = Settings()
    stats = compute_stats([], None, None, settings.conf_threshold_default, settings)

    assert stats["dogs_total"] == 0
    assert stats["nomuzzle_rate"] == 0.0
    assert stats["conf_mean_nomuzzle"] is None
    assert stats["bbox_area_median_dog"] is None
    assert stats["small_dog_count"] == 0


def test_compute_stats_single_nomuzzle():
    settings = Settings()
    detections = [make_box("dog_nomuzzle", 0.9, 0, 0, 10, 10)]

    stats = compute_stats(detections, 100, 100, 0.2, settings)

    assert stats["dogs_total"] == 1
    assert stats["dogs_nomuzzle"] == 1
    assert stats["nomuzzle_rate"] == 1.0
    assert stats["conf_mean_nomuzzle"] == 0.9
    assert stats["conf_median_nomuzzle"] == 0.9
    assert stats["low_conf_nomuzzle_count"] == 0
    assert stats["small_dog_count"] == 1  # 0.01 < 0.02 threshold
    assert stats["bbox_area_median_dog"] == 0.01


def test_compute_stats_mixed_labels():
    settings = Settings()
    detections = [
        make_box("dog", 0.8, 0, 0, 20, 20),
        make_box("dog_muzzle", 0.95, 0, 0, 30, 30),
        make_box("dog_nomuzzle", 0.4, 0, 0, 10, 10),
    ]

    stats = compute_stats(detections, 100, 100, 0.3, settings)

    assert stats["dogs_total"] == 3
    assert stats["dogs_nomuzzle"] == 1
    assert stats["dogs_muzzle"] == 1
    assert stats["nomuzzle_rate"] == 1 / 3
    assert stats["conf_mean_nomuzzle"] == 0.4
    assert stats["conf_median_nomuzzle"] == 0.4
    assert stats["low_conf_nomuzzle_count"] == 1
    assert stats["bbox_area_median_dog"] == 0.04
    assert stats["small_dog_count"] == 1
