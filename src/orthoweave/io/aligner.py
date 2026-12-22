"""Zero-copy single/dual raster alignment using rasterio.vrt.WarpedVRT."""

from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyproj
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import transform as window_transform

from orthoweave.io.cloud_mask import AlignedCloudMask
from orthoweave.io.inspector import _densified_bbox_polygon, _format_crs
from orthoweave.schemas.inspect import BoundingBox
from orthoweave.schemas.model_spec import CloudMaskSpec

# Strictly disable PROJ network access for 100% offline-first operation.
pyproj.network.set_network_enabled(False)


class AlignmentError(RuntimeError):
    """Structured error raised when inputs cannot be aligned on a common grid."""

    def __init__(self, message: str, *, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = details or {}


class ZeroOverlapError(AlignmentError):
    """Raised when T1 and T2 have no overlapping spatial extent."""


def _compute_valid_mask(
    arr: np.ma.MaskedArray,
    nodata_policy: str,
) -> np.ndarray:
    """Compute a 2D boolean validity mask honoring nodata_policy and finiteness."""
    data = np.asarray(arr.data)
    mask = np.asarray(np.ma.getmaskarray(arr), dtype=bool)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if mask.ndim == 2:
        mask = mask[np.newaxis, ...]

    _, height, width = data.shape
    if nodata_policy == "ignore":
        if np.issubdtype(data.dtype, np.floating):
            return ~np.any(~np.isfinite(data), axis=0)
        return np.ones((height, width), dtype=bool)

    invalid = mask.copy()
    if np.issubdtype(data.dtype, np.floating):
        invalid = invalid | ~np.isfinite(data)

    if nodata_policy == "mask_all":
        return ~np.all(invalid, axis=0)
    # Default: mask_any
    return ~np.any(invalid, axis=0)


def _pad_tile_array(
    arr: np.ndarray,
    tile_size: int,
    pad_mode: str,
) -> np.ndarray:
    """Pad a (C, H, W) float32 array to (C, tile_size, tile_size)."""
    _, h, w = arr.shape
    pad_h = tile_size - h
    pad_w = tile_size - w
    if pad_h == 0 and pad_w == 0:
        return arr

    mode = pad_mode
    if mode == "reflect" and (h < 2 or w < 2):
        mode = "edge"

    pad_spec = ((0, 0), (0, pad_h), (0, pad_w))
    if mode == "constant":
        return np.pad(arr, pad_spec, mode="constant", constant_values=0.0).astype(
            np.float32, copy=False
        )
    return np.pad(arr, pad_spec, mode=mode).astype(np.float32, copy=False)


class AlignedRasterView:
    """Context-managed zero-copy view over one or two spatially aligned rasters."""

    def __init__(
        self,
        t1_path: str | Path,
        t2_path: Optional[str | Path] = None,
        *,
        mask1_path: Optional[str | Path] = None,
        mask2_path: Optional[str | Path] = None,
        cloud_mask_spec: Optional[CloudMaskSpec] = None,
    ) -> None:
        self.t1_path = Path(t1_path)
        self.t2_path = Path(t2_path) if t2_path is not None else None
        self.mode: str = "pair" if self.t2_path is not None else "single"
        self._mask1_path = Path(mask1_path) if mask1_path is not None else None
        self._mask2_path = Path(mask2_path) if mask2_path is not None else None
        self._cloud_mask_spec = cloud_mask_spec

        self._stack = ExitStack()
        self._src1: Optional[rasterio.DatasetReader] = None
        self._src2: Optional[rasterio.DatasetReader] = None
        self._vrt2: Optional[WarpedVRT] = None
        self._cloud_mask: Optional[AlignedCloudMask] = None

        self._crs: Optional[rasterio.crs.CRS] = None
        self._crs_str: str = ""
        self._transform: Affine = Affine.identity()
        self._width: int = 0
        self._height: int = 0
        self._t1_col_off: int = 0
        self._t1_row_off: int = 0
        self._t1_nodata: Optional[float] = None
        self._t2_nodata: Optional[float] = None
        self._resampling: Optional[str] = None
        self._bounds: Optional[BoundingBox] = None

    def __enter__(self) -> AlignedRasterView:
        try:
            self._open()
        except Exception:
            self._stack.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying datasets and WarpedVRT handle."""
        self._stack.close()
        self._src1 = None
        self._src2 = None
        self._vrt2 = None
        self._cloud_mask = None

    def _attach_cloud_mask(self) -> None:
        spec = self._cloud_mask_spec
        if spec is None or not spec.enabled:
            return
        if spec.source == "embedded_band":
            m1 = self.t1_path
            m2 = self.t2_path
        else:
            m1 = self._mask1_path
            m2 = self._mask2_path
        if m1 is None and m2 is None:
            return
        assert self._crs is not None
        cm = AlignedCloudMask(
            spec,
            target_crs=self._crs,
            target_transform=self._transform,
            width=self._width,
            height=self._height,
            mask1_path=m1,
            mask2_path=m2,
        )
        self._cloud_mask = self._stack.enter_context(cm)

    def _open(self) -> None:
        src1 = self._stack.enter_context(rasterio.open(self.t1_path))
        if src1.crs is None:
            raise AlignmentError(
                f"T1 raster has no CRS defined: {self.t1_path}",
                details={"t1_path": str(self.t1_path)},
            )

        crs1_str, _, crs1 = _format_crs(src1.crs)
        assert crs1_str is not None and crs1 is not None

        self._src1 = src1
        self._crs = src1.crs
        self._crs_str = crs1_str
        self._t1_nodata = None if src1.nodata is None else float(src1.nodata)

        if self.t2_path is None:
            self._t1_col_off = 0
            self._t1_row_off = 0
            self._width = int(src1.width)
            self._height = int(src1.height)
            self._transform = src1.transform
            self._bounds = BoundingBox(
                minx=float(src1.bounds.left),
                miny=float(src1.bounds.bottom),
                maxx=float(src1.bounds.right),
                maxy=float(src1.bounds.top),
                crs=crs1_str,
            )
            self._attach_cloud_mask()
            return

        src2 = self._stack.enter_context(rasterio.open(self.t2_path))
        if src2.crs is None:
            raise AlignmentError(
                f"T2 raster has no CRS defined: {self.t2_path}",
                details={"t2_path": str(self.t2_path)},
            )

        crs2_str, _, crs2 = _format_crs(src2.crs)
        assert crs2_str is not None and crs2 is not None
        self._src2 = src2
        self._t2_nodata = None if src2.nodata is None else float(src2.nodata)

        t1_bounds = BoundingBox(
            minx=float(src1.bounds.left),
            miny=float(src1.bounds.bottom),
            maxx=float(src1.bounds.right),
            maxy=float(src1.bounds.top),
            crs=crs1_str,
        )
        t2_bounds = BoundingBox(
            minx=float(src2.bounds.left),
            miny=float(src2.bounds.bottom),
            maxx=float(src2.bounds.right),
            maxy=float(src2.bounds.top),
            crs=crs2_str,
        )

        poly1 = _densified_bbox_polygon(t1_bounds)
        poly2_native = _densified_bbox_polygon(t2_bounds)
        if crs1.equals(crs2):
            poly2_in_ref = poly2_native
        else:
            transformer = pyproj.Transformer.from_crs(crs2, crs1, always_xy=True)
            poly2_in_ref = shapely.transform(
                poly2_native, transformer.transform, interleaved=False
            )

        inter = poly1.intersection(poly2_in_ref)
        if inter.is_empty or float(inter.area) <= 0.0:
            raise ZeroOverlapError(
                f"T1 ({crs1_str}) and T2 ({crs2_str}) have zero spatial overlap.",
                details={
                    "t1_path": str(self.t1_path),
                    "t2_path": str(self.t2_path),
                    "t1_crs": crs1_str,
                    "t2_crs": crs2_str,
                },
            )

        raw_win = window_from_bounds(*inter.bounds, transform=src1.transform)
        col_start = max(0, int(math.floor(raw_win.col_off)))
        row_start = max(0, int(math.floor(raw_win.row_off)))
        col_stop = min(int(src1.width), int(math.ceil(raw_win.col_off + raw_win.width)))
        row_stop = min(int(src1.height), int(math.ceil(raw_win.row_off + raw_win.height)))

        inter_w = col_stop - col_start
        inter_h = row_stop - row_start
        if inter_w <= 0 or inter_h <= 0:
            raise ZeroOverlapError(
                "T1 and T2 intersection collapses to zero pixels on the T1 grid.",
                details={
                    "t1_path": str(self.t1_path),
                    "t2_path": str(self.t2_path),
                    "intersection_bounds": list(inter.bounds),
                },
            )

        base_win = Window(col_start, row_start, inter_w, inter_h)
        inter_transform = window_transform(base_win, src1.transform)

        same_grid_res = (
            crs1.equals(crs2)
            and math.isclose(abs(src1.transform.a), abs(src2.transform.a), rel_tol=1e-6)
            and math.isclose(abs(src1.transform.e), abs(src2.transform.e), rel_tol=1e-6)
        )
        resampling = Resampling.nearest if same_grid_res else Resampling.bilinear
        self._resampling = resampling.name

        vrt_kwargs: dict[str, Any] = {
            "crs": src1.crs,
            "transform": inter_transform,
            "width": inter_w,
            "height": inter_h,
            "resampling": resampling,
        }
        if src2.nodata is not None:
            vrt_kwargs["src_nodata"] = src2.nodata
            vrt_kwargs["nodata"] = src2.nodata
        else:
            # Preserve valid 0 pixels in untagged integer rasters while masking warped exterior.
            vrt_kwargs["dtype"] = "float32"
            vrt_kwargs["nodata"] = float("nan")

        vrt2 = self._stack.enter_context(WarpedVRT(src2, **vrt_kwargs))
        self._vrt2 = vrt2
        self._t1_col_off = col_start
        self._t1_row_off = row_start
        self._width = inter_w
        self._height = inter_h
        self._transform = inter_transform

        left, top = inter_transform @ (0, 0)
        right, bottom = inter_transform @ (inter_w, inter_h)
        self._bounds = BoundingBox(
            minx=float(min(left, right)),
            miny=float(min(bottom, top)),
            maxx=float(max(left, right)),
            maxy=float(max(bottom, top)),
            crs=crs1_str,
        )
        self._attach_cloud_mask()

    @property
    def crs(self) -> rasterio.crs.CRS:
        assert self._crs is not None, "AlignedRasterView is not open"
        return self._crs

    @property
    def crs_str(self) -> str:
        return self._crs_str

    @property
    def transform(self) -> Affine:
        return self._transform

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def resolution(self) -> tuple[float, float]:
        return (abs(float(self._transform.a)), abs(float(self._transform.e)))

    @property
    def bounds(self) -> BoundingBox:
        assert self._bounds is not None, "AlignedRasterView is not open"
        return self._bounds

    @property
    def t1_nodata(self) -> Optional[float]:
        return self._t1_nodata

    @property
    def t2_nodata(self) -> Optional[float]:
        return self._t2_nodata

    @property
    def resampling(self) -> Optional[str]:
        return self._resampling

    @property
    def cloud_mask(self) -> Optional[AlignedCloudMask]:
        return self._cloud_mask

    @property
    def cloud_mask_applied(self) -> bool:
        return self._cloud_mask is not None and self._cloud_mask.applied

    @property
    def cloud_mask_mode(self) -> Optional[str]:
        if self._cloud_mask is None or not self._cloud_mask.applied:
            return None
        return self._cloud_mask.mode

    def compute_masked_cloud_ratio(
        self,
        band_indices: list[int],
        *,
        nodata_policy: str = "mask_any",
        chunk_size: int = 1024,
    ) -> float:
        """Stream-compute exact fraction of base valid pixels removed by cloud mask."""
        if not self.cloud_mask_applied or self._src1 is None or self._cloud_mask is None:
            return 0.0

        base_valid_total = 0
        cloud_on_valid_total = 0
        for r0 in range(0, self._height, chunk_size):
            win_h = min(chunk_size, self._height - r0)
            for c0 in range(0, self._width, chunk_size):
                win_w = min(chunk_size, self._width - c0)
                t1_win = Window(self._t1_col_off + c0, self._t1_row_off + r0, win_w, win_h)
                t1_ma = self._src1.read(band_indices, window=t1_win, masked=True)
                base_valid = _compute_valid_mask(t1_ma, nodata_policy)
                if self._vrt2 is not None:
                    t2_win = Window(c0, r0, win_w, win_h)
                    t2_ma = self._vrt2.read(band_indices, window=t2_win, masked=True)
                    base_valid = base_valid & _compute_valid_mask(t2_ma, nodata_policy)
                n_base = int(np.count_nonzero(base_valid))
                if n_base == 0:
                    continue
                cloud_2d = self._cloud_mask.read_cloud_mask(c0, r0, win_h, win_w)
                base_valid_total += n_base
                cloud_on_valid_total += int(np.count_nonzero(base_valid & cloud_2d))

        if base_valid_total == 0:
            return 0.0
        return float(min(max(cloud_on_valid_total / base_valid_total, 0.0), 1.0))

    def read_tile(
        self,
        col_off: int,
        row_off: int,
        tile_size: int,
        band_indices: list[int],
        *,
        pad_mode: str = "reflect",
        nodata_policy: str = "mask_any",
    ) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, int, int]:
        """Read one aligned tile window from T1 (and WarpedVRT T2 if pair mode)."""
        if self._src1 is None:
            raise RuntimeError("AlignedRasterView is not open")

        valid_w = max(0, min(tile_size, self._width - col_off))
        valid_h = max(0, min(tile_size, self._height - row_off))
        if valid_w <= 0 or valid_h <= 0:
            raise ValueError(
                f"Tile offset ({col_off}, {row_off}) lies outside aligned grid ({self._width}x{self._height})"
            )

        t1_win = Window(
            self._t1_col_off + col_off,
            self._t1_row_off + row_off,
            valid_w,
            valid_h,
        )
        t1_ma = self._src1.read(band_indices, window=t1_win, masked=True)
        valid_2d = _compute_valid_mask(t1_ma, nodata_policy)
        t1_data = np.asarray(t1_ma.data, dtype=np.float32)

        t2_data: Optional[np.ndarray] = None
        if self._vrt2 is not None:
            t2_win = Window(col_off, row_off, valid_w, valid_h)
            t2_ma = self._vrt2.read(band_indices, window=t2_win, masked=True)
            valid2_2d = _compute_valid_mask(t2_ma, nodata_policy)
            valid_2d = valid_2d & valid2_2d
            t2_data = np.asarray(t2_ma.data, dtype=np.float32)

        if self._cloud_mask is not None and self._cloud_mask.applied:
            cloud_2d = self._cloud_mask.read_cloud_mask(col_off, row_off, valid_h, valid_w)
            valid_2d = valid_2d & ~cloud_2d

        # Clean invalid sentinel values before padding so reflect never pulls NaN/-9999 inward.
        if not np.all(valid_2d):
            inv = ~valid_2d
            t1_data[:, inv] = 0.0
            if t2_data is not None:
                t2_data[:, inv] = 0.0

        t1_padded = _pad_tile_array(t1_data, tile_size, pad_mode)
        t2_padded = _pad_tile_array(t2_data, tile_size, pad_mode) if t2_data is not None else None

        full_valid = np.zeros((tile_size, tile_size), dtype=bool)
        full_valid[:valid_h, :valid_w] = valid_2d

        return t1_padded, t2_padded, full_valid, valid_h, valid_w


def open_aligned_view(
    t1_path: str | Path,
    t2_path: Optional[str | Path] = None,
    *,
    mask1_path: Optional[str | Path] = None,
    mask2_path: Optional[str | Path] = None,
    cloud_mask_spec: Optional[CloudMaskSpec] = None,
) -> AlignedRasterView:
    """Create a context-managed zero-copy AlignedRasterView."""
    return AlignedRasterView(
        t1_path=t1_path,
        t2_path=t2_path,
        mask1_path=mask1_path,
        mask2_path=mask2_path,
        cloud_mask_spec=cloud_mask_spec,
    )
