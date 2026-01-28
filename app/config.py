from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field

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
