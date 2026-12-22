"""Streaming categorical cloud/quality mask alignment (strictly Resampling.nearest)."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from orthoweave.schemas.model_spec import CloudMaskSpec
from orthoweave.sensors.profiles import SENTINEL2_SCL_DEFAULT_INVALID

SENTINEL2_SCL_CLASSES: dict[int, str] = {
    0: "No Data",
    1: "Saturated or Defective",
    2: "Dark Area Pixels",
    3: "Cloud Shadows",
    4: "Vegetation",
    5: "Not Vegetated",
    6: "Water",
    7: "Unclassified",
    8: "Cloud Medium Probability",
    9: "Cloud High Probability",
    10: "Thin Cirrus",
    11: "Snow / Ice",
}


def evaluate_cloud_mask(arr_2d: np.ndarray, spec: CloudMaskSpec) -> np.ndarray:
    """Return a 2D boolean mask where True indicates a cloudy/invalid pixel."""
    arr = np.asarray(arr_2d)
    nonfinite = ~np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else np.zeros(arr.shape, dtype=bool)
    if spec.mode == "nonzero_invalid":
        return (arr != 0) | nonfinite

    invalid_vals = spec.effective_invalid_values()
    if not invalid_vals:
        return nonfinite
    return np.isin(arr, np.asarray(invalid_vals, dtype=arr.dtype if np.issubdtype(arr.dtype, np.integer) else np.float64)) | nonfinite


def _exterior_fill_value(spec: CloudMaskSpec) -> float | int:
    if spec.mode == "nonzero_invalid":
        return 1
    vals = spec.effective_invalid_values()
    if vals:
        return vals[0]
    return SENTINEL2_SCL_DEFAULT_INVALID[0]


class AlignedCloudMask:
    """Context-managed WarpedVRT cloud/quality mask view locked to Resampling.nearest."""

    def __init__(
        self,
        spec: CloudMaskSpec,
        *,
        target_crs: rasterio.crs.CRS,
        target_transform: Affine,
        width: int,
        height: int,
        mask1_path: Optional[Path] = None,
        mask2_path: Optional[Path] = None,
    ) -> None:
        self.spec = spec
        self.mode = spec.mode
        self.resampling: str = Resampling.nearest.name
        self._band_index = int(spec.band_index)
        self._mask1_path = Path(mask1_path) if mask1_path is not None else None
        self._mask2_path = Path(mask2_path) if mask2_path is not None else None

        self._stack = ExitStack()
        self._vrt1: Optional[WarpedVRT] = None
        self._vrt2: Optional[WarpedVRT] = None
        self._target_crs = target_crs
        self._target_transform = target_transform
        self._width = int(width)
        self._height = int(height)

    def _open_one(self, path: Path) -> WarpedVRT:
        src = self._stack.enter_context(rasterio.open(path))
        if src.crs is None:
            raise ValueError(f"Cloud mask raster has no CRS defined: {path}")
        if self._band_index > src.count:
            raise ValueError(
                f"Cloud mask band_index {self._band_index} exceeds band count ({src.count}) in {path}"
            )

        # Hard redline: categorical quality/cloud masks MUST use nearest-neighbor resampling.
        if self.spec.mode == "nonzero_invalid":
            # Use float32 NaN fill so neither source value 0 (clear) nor 1 (cloud) is
            # ever remapped or inverted by GDAL even when the mask file tags nodata=0.
            vrt_kwargs: dict[str, Any] = {
                "crs": self._target_crs,
                "transform": self._target_transform,
                "width": self._width,
                "height": self._height,
                "resampling": Resampling.nearest,
                "dtype": "float32",
                "src_nodata": float("nan"),
                "nodata": float("nan"),
            }
        else:
            exterior_fill = _exterior_fill_value(self.spec)
            vrt_kwargs = {
                "crs": self._target_crs,
                "transform": self._target_transform,
                "width": self._width,
                "height": self._height,
                "resampling": Resampling.nearest,
                "nodata": exterior_fill,
            }
            if src.nodata is not None:
                vrt_kwargs["src_nodata"] = src.nodata

        return self._stack.enter_context(WarpedVRT(src, **vrt_kwargs))

    def __enter__(self) -> AlignedCloudMask:
        try:
            if self._mask1_path is not None:
                self._vrt1 = self._open_one(self._mask1_path)
            if self._mask2_path is not None:
                self._vrt2 = self._open_one(self._mask2_path)
        except Exception:
            self._stack.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()
        self._vrt1 = None
        self._vrt2 = None

    @property
    def applied(self) -> bool:
        return self._vrt1 is not None or self._vrt2 is not None

    def read_raw_window(
        self,
        which: str,
        col_off: int,
        row_off: int,
        win_h: int,
        win_w: int,
    ) -> np.ndarray:
        """Read raw nearest-neighbor aligned categorical mask values for inspection/testing."""
        vrt = self._vrt1 if which == "t1" else self._vrt2
        if vrt is None:
            raise ValueError(f"Cloud mask '{which}' is not attached.")
        win = Window(col_off, row_off, win_w, win_h)
        return np.asarray(vrt.read(self._band_index, window=win))

    def read_cloud_mask(
        self,
        col_off: int,
        row_off: int,
        win_h: int,
        win_w: int,
    ) -> np.ndarray:
        """Read combined boolean cloud/invalid mask (True = masked/cloudy)."""
        win = Window(col_off, row_off, win_w, win_h)
        combined = np.zeros((win_h, win_w), dtype=bool)
        if self._vrt1 is not None:
            raw1 = np.asarray(self._vrt1.read(self._band_index, window=win))
            combined |= evaluate_cloud_mask(raw1, self.spec)
        if self._vrt2 is not None:
            raw2 = np.asarray(self._vrt2.read(self._band_index, window=win))
            combined |= evaluate_cloud_mask(raw2, self.spec)
        return combined
