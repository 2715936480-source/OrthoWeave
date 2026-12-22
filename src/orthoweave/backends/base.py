"""Abstract inference backend interface for OrthoWeave BYOM execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from orthoweave.schemas.model_spec import ModelSpec


@dataclass
class TileBatch:
    """Batch of aligned, normalized tiles passed to a backend."""

    t1: np.ndarray  # (B, C, H, W) float32
    t2: Optional[np.ndarray]  # (B, C, H, W) float32 or None
    valid_mask: np.ndarray  # (B, H, W) bool


class BaseBackend(ABC):
    """Base interface for all OrthoWeave inference backends (spectral, ONNX, custom)."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @abstractmethod
    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        """Predict raw probability maps of shape (B, H, W) or (B, 1, H, W) in [0, 1]."""

    def infer_batch(self, batch: TileBatch) -> np.ndarray:
        """Run prediction and enforce dtype, shape, [0, 1] bounds, and NoData masking."""
        preds = np.asarray(self.predict_batch(batch), dtype=np.float32)
        if preds.ndim == 4 and preds.shape[1] == 1:
            preds = preds[:, 0, :, :]

        b, _, h, w = batch.t1.shape
        if preds.shape != (b, h, w):
            raise ValueError(
                f"Backend returned shape {preds.shape}, expected ({b}, {h}, {w})"
            )

        out = np.where(np.isfinite(preds), preds, 0.0).astype(np.float32, copy=False)
        np.clip(out, 0.0, 1.0, out=out)
        out = np.where(batch.valid_mask, out, 0.0).astype(np.float32, copy=False)
        return out

    def get_runtime_metadata(self) -> dict[str, Any]:
        """Return optional backend audit metadata (weights SHA-256, provider)."""
        return {}

    def close(self) -> None:
        """Optional resource cleanup hook."""

    def __enter__(self) -> BaseBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class CallableBackend(BaseBackend):
    """Lightweight adapter wrapping a Python callable as a BaseBackend."""

    def __init__(
        self,
        spec: ModelSpec,
        fn: Callable[[TileBatch], np.ndarray],
    ) -> None:
        super().__init__(spec)
        self._fn = fn

    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        return self._fn(batch)
