"""Pydantic v2 schema for offline performance benchmark reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from orthoweave import __version__


class BenchReport(BaseModel):
    """Structured throughput and peak-memory report emitted by `orthoweave bench`."""

    schema_version: Literal["0.1"] = "0.1"
    engine_version: str = __version__
    image_size: tuple[int, int]
    total_pixels: int = Field(..., ge=0)
    tile_size: int = Field(..., ge=1)
    overlap: int = Field(..., ge=0)
    blend_mode: str
    batch_size: int = Field(..., ge=1)
    total_tiles: int = Field(..., ge=0)
    processed_tiles: int = Field(..., ge=0)
    skipped_empty_tiles: int = Field(..., ge=0)
    detected_patches: int = Field(..., ge=0)
    stage_timings_sec: dict[str, float]
    throughput_mpix_per_sec: float = Field(..., ge=0.0)
    peak_memory_mb: float = Field(..., ge=0.0)
    temp_cleaned: bool
