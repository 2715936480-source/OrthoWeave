"""Pydantic v2 schema for offline environment diagnostics (`orthoweave doctor`)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from orthoweave import __version__


class DoctorCheck(BaseModel):
    """Result of an individual environment or smoke-test check."""

    name: str
    ok: bool
    detail: str


class DoctorReport(BaseModel):
    """Structured diagnostic report emitted by `orthoweave doctor`."""

    schema_version: Literal["0.1"] = "0.1"
    engine_version: str = __version__
    healthy: bool
    python_version: str
    python_executable: str
    platform_system: str
    platform_release: str
    architecture: str
    proj_network_enabled: bool
    libraries: dict[str, dict[str, Any]] = Field(default_factory=dict)
    smoke_test_passed: bool
    smoke_test_temp_cleaned: bool
    smoke_test_elapsed_ms: float = Field(..., ge=0.0)
    checks: list[DoctorCheck] = Field(default_factory=list)
