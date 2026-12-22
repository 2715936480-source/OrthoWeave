"""Pydantic v2 schemas for streaming raster inspection reports."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from orthoweave import __version__

AlertSeverity = Literal["info", "warning", "error", "critical"]
OverallSeverity = Literal["ok", "info", "warning", "error", "critical"]


class InspectAlert(BaseModel):
    """Structured diagnostic warning or error emitted during inspection."""

    code: str
    severity: AlertSeverity
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class BoundingBox(BaseModel):
    """Axis-aligned spatial bounding box in a specified CRS."""

    minx: float
    miny: float
    maxx: float
    maxy: float
    crs: Optional[str] = None


class RasterInspectSummary(BaseModel):
    """Single-raster inspection metadata and streaming pixel statistics."""

    path: str
    driver: str
    crs: Optional[str] = None
    epsg: Optional[int] = None
    is_geographic: Optional[bool] = None
    width: int
    height: int
    band_count: int
    dtypes: list[str]
    dtype: str
    resolution: tuple[float, float]
    resolution_units: Optional[str] = None
    nodata: Optional[float] = None
    nodatavals: list[Optional[float]]
    bounds: BoundingBox
    total_pixels: int = Field(..., ge=0)
    valid_pixels: int = Field(..., ge=0)
    valid_pixel_ratio: float = Field(..., ge=0.0, le=1.0)
    empty_block_count: int = Field(..., ge=0)
    total_block_count: int = Field(..., ge=0)
    is_tiled: bool
    block_shapes: list[tuple[int, int]]
    has_overviews: bool
    overview_levels: list[int]
    is_cog_like: bool
    compression: Optional[str] = None
    alerts: list[InspectAlert] = Field(default_factory=list)


class PairInspectComparison(BaseModel):
    """Dual-raster spatial alignment and overlap analysis in T1 reference CRS."""

    reference_crs: Optional[str] = None
    crs_match: bool
    resolution_match: bool
    t1_resolution_in_ref: Optional[tuple[float, float]] = None
    t2_resolution_in_ref: Optional[tuple[float, float]] = None
    resolution_ratio: Optional[tuple[float, float]] = None
    has_overlap: bool
    intersection_bbox: Optional[BoundingBox] = None
    t1_area_sqm: Optional[float] = None
    t2_area_sqm: Optional[float] = None
    intersection_area_sqm: Optional[float] = None
    overlap_ratio_t1: float = Field(default=0.0, ge=0.0, le=1.0)
    overlap_ratio_t2: float = Field(default=0.0, ge=0.0, le=1.0)
    overlap_ratio_union: float = Field(default=0.0, ge=0.0, le=1.0)
    alerts: list[InspectAlert] = Field(default_factory=list)


class InspectReport(BaseModel):
    """Top-level report returned by `orthoweave inspect`."""

    schema_version: Literal["0.1"] = "0.1"
    engine_version: str = __version__
    mode: Literal["single", "pair"]
    t1: RasterInspectSummary
    t2: Optional[RasterInspectSummary] = None
    comparison: Optional[PairInspectComparison] = None
    alerts: list[InspectAlert] = Field(default_factory=list)
    highest_severity: OverallSeverity = "ok"
