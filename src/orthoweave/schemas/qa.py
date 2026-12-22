"""Pydantic v2 schemas for offline scientific QA evaluation reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from orthoweave import __version__
from orthoweave.schemas.inspect import BoundingBox


class ConfusionMatrix(BaseModel):
    """Exact pixel-level confusion matrix computed strictly inside valid pixels."""

    tp: int = Field(..., ge=0)
    fp: int = Field(..., ge=0)
    fn: int = Field(..., ge=0)
    tn: int = Field(..., ge=0)


class PixelMetrics(BaseModel):
    """Pixel-level classification accuracy metrics."""

    user_accuracy: float = Field(..., ge=0.0, le=1.0)
    producer_accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    iou: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    overall_accuracy: float = Field(..., ge=0.0, le=1.0)
    kappa: float = Field(..., ge=-1.0, le=1.0)


class ObjectMetrics(BaseModel):
    """Object-level (patch-level) detection metrics matched by greedy 1-to-1 IoU."""

    iou_threshold: float = Field(..., gt=0.0, le=1.0)
    pred_count: int = Field(..., ge=0)
    gt_count: int = Field(..., ge=0)
    matched_tp: int = Field(..., ge=0)
    fp_count: int = Field(..., ge=0)
    fn_count: int = Field(..., ge=0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)


class ErrorPatchSummary(BaseModel):
    """Metadata summary for a Top-K false-positive or false-negative error patch."""

    rank: int = Field(..., ge=1)
    error_type: Literal["FP", "FN"]
    area_m2: float = Field(..., ge=0.0)
    centroid_lon: float
    centroid_lat: float
    bbox: BoundingBox
    image_data_uri: Optional[str] = None


class QAReport(BaseModel):
    """Top-level quantitative evaluation report emitted by `orthoweave eval`."""

    schema_version: Literal["0.1"] = "0.1"
    engine_version: str = __version__
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    mode: Literal["single", "pair"]
    pred_path: str
    gt_path: str
    t1_path: str
    t2_path: Optional[str] = None
    reference_crs: str
    evaluation_shape: tuple[int, int]
    valid_pixels: int = Field(..., ge=0)
    excluded_nodata_pixels: int = Field(..., ge=0)
    confusion_matrix: ConfusionMatrix
    pixel_metrics: PixelMetrics
    object_metrics: ObjectMetrics
    top_fp_patches: list[ErrorPatchSummary] = Field(default_factory=list)
    top_fn_patches: list[ErrorPatchSummary] = Field(default_factory=list)
