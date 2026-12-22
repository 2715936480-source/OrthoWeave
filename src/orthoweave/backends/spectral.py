"""Physics-based spectral index and bi-temporal difference backend."""

from __future__ import annotations

import numpy as np

from orthoweave.backends.base import BaseBackend, TileBatch
from orthoweave.schemas.model_spec import ModelSpec

_DENOM_EPS = 1e-6


def _safe_nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute normalized difference (a - b) / (a + b) safely with zero-division guards."""
    num = a - b
    den = a + b
    out = np.zeros_like(num, dtype=np.float32)
    safe = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > _DENOM_EPS)
    if np.any(safe):
        np.divide(num, den, out=out, where=safe)
    return out


class SpectralIndexBackend(BaseBackend):
    """Computes single-temporal indices or bi-temporal change differences mapped to [0, 1]."""

    _SUPPORTED = frozenset({"ndvi", "ndwi", "mndwi", "nbr", "dndvi", "dnbr", "dmndwi"})

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        formula = (spec.backend.formula or "").strip().lower()
        if formula not in self._SUPPORTED:
            raise ValueError(
                f"Unsupported spectral formula '{formula}'. "
                f"Supported: {', '.join(sorted(self._SUPPORTED))}."
            )
        self.formula = formula
        self._order_map: dict[str, int] = {
            name.strip().lower(): idx for idx, name in enumerate(spec.input.input_order)
        }
        self._params = dict(spec.backend.params)
        self._is_bitemporal = formula.startswith("d")
        self._validate_required_channels()

    def _get_channel(self, *aliases: str) -> int:
        for alias in aliases:
            if alias in self._order_map:
                return self._order_map[alias]
        raise ValueError(
            f"Spectral formula '{self.formula}' requires one of bands {aliases}, "
            f"but input_order is {self.spec.input.input_order}"
        )

    def _validate_required_channels(self) -> None:
        if self.formula in ("ndvi", "dndvi"):
            self._c_a = self._get_channel("nir")
            self._c_b = self._get_channel("red")
        elif self.formula == "ndwi":
            self._c_a = self._get_channel("green")
            self._c_b = self._get_channel("nir")
        elif self.formula in ("mndwi", "dmndwi"):
            self._c_a = self._get_channel("green")
            self._c_b = self._get_channel("swir1", "swir")
        elif self.formula in ("nbr", "dnbr"):
            self._c_a = self._get_channel("nir")
            self._c_b = self._get_channel("swir2", "swir")

    def _compute_index(self, cube: np.ndarray) -> np.ndarray:
        return _safe_nd(cube[:, self._c_a, :, :], cube[:, self._c_b, :, :])

    def _map_to_prob(self, score: np.ndarray) -> np.ndarray:
        mapping = str(self._params.get("mapping", "linear")).strip().lower()
        if mapping == "linear":
            default_high = 0.8 if self._is_bitemporal else 1.0
            low = float(self._params.get("low", 0.0))
            high = float(self._params.get("high", default_high))
            if high <= low:
                raise ValueError(
                    f"spectral linear mapping requires high ({high}) > low ({low})"
                )
            prob = (score - low) / (high - low)
            return np.clip(prob, 0.0, 1.0).astype(np.float32, copy=False)

        if mapping == "sigmoid":
            center = float(self._params.get("center", 0.35 if self._is_bitemporal else 0.3))
            steepness = float(self._params.get("steepness", 10.0))
            z = np.clip(steepness * (score - center), -60.0, 60.0)
            return (1.0 / (1.0 + np.exp(-z))).astype(np.float32, copy=False)

        raise ValueError(
            f"Unsupported spectral mapping '{mapping}'. Expected 'linear' or 'sigmoid'."
        )

    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        idx1 = self._compute_index(batch.t1)
        if not self._is_bitemporal:
            return self._map_to_prob(idx1)

        if batch.t2 is None:
            raise ValueError(
                f"Bi-temporal spectral formula '{self.formula}' requires T2 input batch."
            )
        idx2 = self._compute_index(batch.t2)
        direction = str(self._params.get("direction", "abs")).strip().lower()
        if direction == "abs":
            score = np.abs(idx2 - idx1)
        elif direction == "increase":
            score = idx2 - idx1
        elif direction == "decrease":
            score = idx1 - idx2
        else:
            raise ValueError(
                f"Unsupported direction '{direction}'. Expected 'abs', 'increase', or 'decrease'."
            )
        return self._map_to_prob(score)
