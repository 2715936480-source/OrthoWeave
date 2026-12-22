"""Minimal offline Python hook adapter example for OrthoWeave BYOM."""

from __future__ import annotations

import numpy as np

from orthoweave.backends.base import TileBatch


def predict_batch(batch: TileBatch) -> np.ndarray:
    """Compute a simple L1 spectral change probability map in [0, 1]."""
    if batch.t2 is None:
        # Single-temporal fallback: normalized mean intensity across channels.
        return np.clip(np.mean(batch.t1, axis=1), 0.0, 1.0).astype(np.float32)
    diff = np.mean(np.abs(batch.t2 - batch.t1), axis=1)
    return np.clip(diff / 0.5, 0.0, 1.0).astype(np.float32)
