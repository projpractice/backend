from typing import List

from pydantic import BaseModel


class BoundingBoxSchema(BaseModel):
    label: str
    confidence: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class ImageDetectionsResponse(BaseModel):
    detections: List[BoundingBoxSchema]
