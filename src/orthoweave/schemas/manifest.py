"""Pydantic v2 contract for run manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from orthoweave import __version__
from orthoweave.schemas.inspect import BoundingBox, InspectReport
from orthoweave.schemas.model_spec import TaskType


class RunManifest(BaseModel):
    """Audit manifest recording inputs, model contract, inspection report, and status."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1"] = "0.1"
    engine_version: str = __version__
    run_id: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["planned", "inspected", "running", "completed", "failed"] = "planned"
    model_spec_path: Optional[str] = None
    model_name: Optional[str] = None
    model_task: Optional[TaskType] = None
    model_spec_snapshot: Optional[dict[str, Any]] = None
    model_weights_sha256: Optional[str] = None
    execution_provider: Optional[str] = None
    inputs: list[str] = Field(..., min_length=1)
    input_sha256: dict[str, str] = Field(default_factory=dict)
    output_dir: Optional[str] = None
    working_crs: Optional[str] = None
    target_resolution: Optional[tuple[float, float]] = None
    effective_bbox: Optional[BoundingBox] = None
    total_tiles: int = Field(default=0, ge=0)
    processed_tiles: int = Field(default=0, ge=0)
    skipped_empty_tiles: int = Field(default=0, ge=0)
    detected_patches: int = Field(default=0, ge=0)
    total_change_area_m2: float = Field(default=0.0, ge=0.0)
    cloud_mask_applied: bool = False
    cloud_mask_mode: Optional[str] = None
    masked_cloud_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_memory_mb: Optional[float] = Field(default=None, ge=0.0)
    stage_timings_sec: dict[str, float] = Field(default_factory=dict)
    outputs: dict[str, str] = Field(default_factory=dict)
    inspect_report: Optional[InspectReport] = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
