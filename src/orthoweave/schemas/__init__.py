"""Configuration and report schemas for OrthoWeave."""

from orthoweave.schemas.bench import BenchReport
from orthoweave.schemas.doctor import DoctorCheck, DoctorReport
from orthoweave.schemas.inspect import (
    AlertSeverity,
    BoundingBox,
    InspectAlert,
    InspectReport,
    OverallSeverity,
    PairInspectComparison,
    RasterInspectSummary,
)
from orthoweave.schemas.manifest import RunManifest
from orthoweave.schemas.model_spec import (
    BackendSpec,
    CloudMaskSpec,
    InputSpec,
    ModelSpec,
    NormalizationSpec,
    PostprocessSpec,
    TaskType,
    TilingSpec,
)
from orthoweave.schemas.qa import (
    ConfusionMatrix,
    ErrorPatchSummary,
    ObjectMetrics,
    PixelMetrics,
    QAReport,
)

__all__ = [
    "AlertSeverity",
    "BackendSpec",
    "BenchReport",
    "BoundingBox",
    "CloudMaskSpec",
    "ConfusionMatrix",
    "DoctorCheck",
    "DoctorReport",
    "ErrorPatchSummary",
    "InputSpec",
    "InspectAlert",
    "InspectReport",
    "ModelSpec",
    "NormalizationSpec",
    "ObjectMetrics",
    "OverallSeverity",
    "PairInspectComparison",
    "PixelMetrics",
    "PostprocessSpec",
    "QAReport",
    "RasterInspectSummary",
    "RunManifest",
    "TaskType",
    "TilingSpec",
]
