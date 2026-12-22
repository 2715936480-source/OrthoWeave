"""Backend factory registry."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from orthoweave.backends.base import BaseBackend
from orthoweave.backends.hook_backend import PythonHookBackend
from orthoweave.backends.onnx_backend import ONNXBackend
from orthoweave.backends.spectral import SpectralIndexBackend
from orthoweave.schemas.model_spec import ModelSpec


def create_backend(
    spec: ModelSpec,
    *,
    base_dir: Optional[Path] = None,
) -> BaseBackend:
    """Instantiate the inference backend defined by ModelSpec."""
    btype = spec.backend.type
    if btype == "spectral_formula":
        return SpectralIndexBackend(spec)
    if btype == "onnx":
        return ONNXBackend(spec, base_dir=base_dir)
    if btype == "python_hook":
        return PythonHookBackend(spec, base_dir=base_dir)
    if btype == "custom" and spec.backend.entrypoint:
        return PythonHookBackend(spec, base_dir=base_dir)
    raise NotImplementedError(
        f"Backend type '{btype}' is not available without an injected backend instance."
    )
