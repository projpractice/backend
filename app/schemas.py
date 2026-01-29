from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field
from pydantic.config import ConfigDict


class BoundingBoxSchema(BaseModel):
    label: str
    confidence: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class DetectionStatsSchema(BaseModel):
    dogs_total: int
    dogs_nomuzzle: int
    dogs_muzzle: int
    nomuzzle_rate: float
    conf_mean_nomuzzle: Optional[float] = None
    conf_median_nomuzzle: Optional[float] = None
    low_conf_nomuzzle_count: int
    bbox_area_median_dog: Optional[float] = None
    small_dog_count: int
    inference_time_ms: Optional[float] = None
    status: str
    error_message: Optional[str] = None


class ImageDetectionsResponse(BaseModel):
    request_id: str
    detections: List[BoundingBoxSchema]
    stats: DetectionStatsSchema


class HistoryItemSchema(BaseModel):
    id: str
    created_at: datetime
    source_type: str
    filename: Optional[str] = None
    dogs_total: int
    dogs_nomuzzle: int
    dogs_muzzle: Optional[int] = None
    nomuzzle_rate: float
    inference_time_ms: Optional[float] = None
    status: str


class HistoryListResponse(BaseModel):
    total: int
    items: List[HistoryItemSchema]


class HistoryDetailResponse(BaseModel):
    id: str
    created_at: datetime
    source_type: str
    filename: Optional[str] = None
    content_hash: Optional[str] = None
    conf_threshold: float
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    dogs_total: int
    dogs_nomuzzle: int
    dogs_muzzle: Optional[int] = None
    nomuzzle_rate: float
    conf_mean_nomuzzle: Optional[float] = None
    conf_median_nomuzzle: Optional[float] = None
    low_conf_nomuzzle_count: int
    bbox_area_median_dog: Optional[float] = None
    small_dog_count: int
    inference_time_ms: Optional[float] = None
    status: str
    error_message: Optional[str] = None
    raw_result_json: Optional[str] = None


class PeriodSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: Optional[datetime] = Field(None, alias="from")
    to: Optional[datetime] = None


class SummaryRequestsSchema(BaseModel):
    total: int
    success: int
    error: int


class SummaryDogsSchema(BaseModel):
    total: int
    nomuzzle: int
    muzzle: int
    nomuzzle_rate: float


class SummaryPerformanceSchema(BaseModel):
    inference_time_ms_avg: Optional[float] = None
    inference_time_ms_p95: Optional[float] = None


class StatsSummaryResponse(BaseModel):
    period: PeriodSchema
    requests: SummaryRequestsSchema
    dogs: SummaryDogsSchema
    performance: SummaryPerformanceSchema
