from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_path: Path = Field(
        default=Path("models/best.pt"),
        alias="MODEL_PATH",
        description="Path to the trained YOLO weights.",
    )
    confidence_threshold: float = Field(
        default=0.25,
        alias="CONFIDENCE_THRESHOLD",
        ge=0.0,
        le=1.0,
        description="Minimum confidence score for returning a detection.",
    )
    nms_threshold: float = Field(
        default=0.5,
        alias="NMS_THRESHOLD",
        ge=0.0,
        le=1.0,
        description="IoU threshold used for Non-Maximum Suppression.",
    )
    dog_labels: List[str] = Field(
        default_factory=lambda: ["dog", "dangerous_dogs"],
        alias="DOG_LABELS",
        description="Labels considered as general dog detections.",
    )
    dog_nomuzzle_labels: List[str] = Field(
        default_factory=lambda: [
            "dog_nomuzzle",
            "dog_no_muzzle",
            "nomuzzle_dog",
            "no_muzzle",
        ],
        alias="DOG_NOMUZZLE_LABELS",
        description="Labels indicating a dog without a muzzle.",
    )
    dog_muzzle_labels: List[str] = Field(
        default_factory=lambda: [
            "dog_muzzle",
            "dog_with_muzzle",
            "muzzle_dog",
            "muzzle",
        ],
        alias="DOG_MUZZLE_LABELS",
        description="Labels indicating a muzzled dog.",
    )
    conf_threshold_default: float = Field(
        default=0.25,
        alias="CONF_THRESHOLD_DEFAULT",
        ge=0.0,
        le=1.0,
        description="Default threshold used to filter detections for stats.",
    )
    low_conf_threshold: float = Field(
        default=0.6,
        alias="LOW_CONF_THRESHOLD",
        ge=0.0,
        le=1.0,
        description="Confidence threshold below which detections count as low-confidence.",
    )
    small_dog_area_threshold: float = Field(
        default=0.02,
        alias="SMALL_DOG_AREA_THR",
        ge=0.0,
        le=1.0,
        description="Normalized area threshold to consider a dog bounding box small.",
    )
    database_url: str = Field(
        default="sqlite:///app.db",
        alias="DATABASE_URL",
        description="Database connection string used for inference history.",
    )
    device: str = Field(
        default="mps",
        alias="DEVICE",
        description="Computation device passed to the detection model.",
    )
    max_video_frames: int = Field(
        default=0,
        alias="MAX_VIDEO_FRAMES",
        ge=0,
        description="Optional safety limit for processed frames (0 = all frames).",
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
