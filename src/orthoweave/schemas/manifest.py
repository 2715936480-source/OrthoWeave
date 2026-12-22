"""Pydantic v2 contract for run manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from orthoweave import __version__
from orthoweave.schemas.inspect import InspectReport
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
    inputs: list[str] = Field(..., min_length=1)
    output_dir: Optional[str] = None
    working_crs: Optional[str] = None
    target_resolution: Optional[tuple[float, float]] = None
    inspect_report: Optional[InspectReport] = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
