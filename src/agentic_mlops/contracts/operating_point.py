"""Fixed-confidence object detection evidence and release limits."""

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class OperatingPointPolicy(BaseModel):
    dataset_id: str = Field(min_length=1)
    confidence: float = Field(gt=0, le=1)
    match_iou: float = Field(gt=0, le=1)
    max_miss_rate: float = Field(ge=0, le=1)
    max_false_positives_per_image: float = Field(ge=0, allow_inf_nan=False)
    max_negative_alert_rate: float = Field(ge=0, le=1)
    min_labeled_defects: int = Field(default=1, ge=1)
    min_negative_images: int = Field(default=1, ge=1)


class OperatingPointReport(BaseModel):
    schema_version: Literal[1]
    dataset_id: str = Field(min_length=1)
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confidence: float = Field(gt=0, le=1)
    match_iou: float = Field(gt=0, le=1)
    images: int = Field(strict=True, gt=0)
    labeled_defects: int = Field(strict=True, ge=0)
    missed_defects: int = Field(strict=True, ge=0)
    false_positives: int = Field(strict=True, ge=0)
    negative_images: int = Field(strict=True, ge=0)
    negative_images_with_detections: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if (
            self.negative_images > self.images
            or self.labeled_defects < self.images - self.negative_images
            or self.missed_defects > self.labeled_defects
            or self.negative_images_with_detections
            > min(self.negative_images, self.false_positives)
        ):
            raise ValueError("Inconsistent detection counts.")
        return self
