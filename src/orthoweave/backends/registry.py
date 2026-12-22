"""Backend factory registry."""

from __future__ import annotations

from orthoweave.backends.base import BaseBackend
from orthoweave.backends.spectral import SpectralIndexBackend
from orthoweave.schemas.model_spec import ModelSpec


def create_backend(spec: ModelSpec) -> BaseBackend:
    """Instantiate the inference backend defined by ModelSpec."""
    if spec.backend.type == "spectral_formula":
        return SpectralIndexBackend(spec)
    raise NotImplementedError(
        f"Backend type '{spec.backend.type}' is not implemented in Phase 1 "
        "(planned for Phase 2)."
    )
