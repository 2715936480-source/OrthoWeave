"""Disk-backed streaming weighted probability weaver (zero full-image RAM allocation)."""

from __future__ import annotations

import gc
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window

from orthoweave.tiling.grid import TilePosition

PROB_NODATA: float = -1.0


def _choose_overview_factors(height: int, width: int) -> list[int]:
    min_dim = min(height, width)
    factors = [f for f in (2, 4, 8, 16) if min_dim >= f * 2]
    return factors


class StreamingWeaver:
    """Accumulates overlapping probability tiles into disk-backed np.memmap buffers."""

    def __init__(
        self,
        height: int,
        width: int,
        *,
        temp_root: Optional[Path] = None,
        init_chunk_rows: int = 256,
    ) -> None:
        if height < 1 or width < 1:
            raise ValueError(f"Weaver dimensions must be positive, got {height}x{width}")

        self.height = int(height)
        self.width = int(width)
        self._init_chunk_rows = max(1, int(init_chunk_rows))
        if temp_root is not None:
            Path(temp_root).mkdir(parents=True, exist_ok=True)

        self._temp_dir = Path(
            tempfile.mkdtemp(
                prefix="orthoweave_mm_",
                dir=str(temp_root) if temp_root is not None else None,
            )
        )
        self._num_path = self._temp_dir / "numerator.dat"
        self._den_path = self._temp_dir / "denominator.dat"

        try:
            self._num_mm: Optional[np.memmap] = np.memmap(
                self._num_path,
                dtype=np.float32,
                mode="w+",
                shape=(self.height, self.width),
            )
            self._den_mm: Optional[np.memmap] = np.memmap(
                self._den_path,
                dtype=np.float32,
                mode="w+",
                shape=(self.height, self.width),
            )
            # Zero-initialize in bounded row chunks to avoid full-image RAM spikes.
            for r0 in range(0, self.height, self._init_chunk_rows):
                r1 = min(self.height, r0 + self._init_chunk_rows)
                self._num_mm[r0:r1, :] = 0.0
                self._den_mm[r0:r1, :] = 0.0
            self._num_mm.flush()
            self._den_mm.flush()
        except Exception:
            self.close()
            raise

    @property
    def temp_dir(self) -> Path:
        return self._temp_dir

    def __enter__(self) -> StreamingWeaver:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def accumulate(
        self,
        tile: TilePosition,
        prob_tile: np.ndarray,
        valid_mask: np.ndarray,
        kernel: np.ndarray,
    ) -> None:
        """Accumulate one valid-masked probability tile into memmap buffers."""
        if self._num_mm is None or self._den_mm is None:
            raise RuntimeError("StreamingWeaver has been closed")

        vh = tile.valid_h
        vw = tile.valid_w
        v = np.asarray(valid_mask[:vh, :vw], dtype=bool)
        if not np.any(v):
            return

        r0 = tile.row_off
        c0 = tile.col_off
        eff_w = np.where(v, kernel[:vh, :vw], 0.0).astype(np.float32, copy=False)
        eff_p = np.where(
            v,
            np.clip(np.asarray(prob_tile[:vh, :vw], dtype=np.float32), 0.0, 1.0),
            0.0,
        ).astype(np.float32, copy=False)

        self._num_mm[r0 : r0 + vh, c0 : c0 + vw] += eff_p * eff_w
        self._den_mm[r0 : r0 + vh, c0 : c0 + vw] += eff_w

    def finalize_cog(
        self,
        out_path: str | Path,
        crs: rasterio.crs.CRS | str,
        transform: Affine,
        *,
        compress: str = "deflate",
        chunk_size: int = 512,
        nodata: float = PROB_NODATA,
    ) -> Path:
        """Normalize memmap numerator/denominator chunk-by-chunk into a COG-like GeoTIFF."""
        if self._num_mm is None or self._den_mm is None:
            raise RuntimeError("StreamingWeaver has been closed")

        self._num_mm.flush()
        self._den_mm.flush()

        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        block_x = 256 if self.width >= 256 else max(16, (self.width // 16) * 16)
        block_y = 256 if self.height >= 256 else max(16, (self.height // 16) * 16)
        # GDAL GTiff requires tiled block sizes to be multiples of 16; if tiny, keep 256x256.
        if self.width < 16 or self.height < 16:
            block_x, block_y = 256, 256

        profile: dict[str, Any] = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": 1,
            "width": self.width,
            "height": self.height,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
            "tiled": True,
            "blockxsize": block_x,
            "blockysize": block_y,
            "compress": compress,
        }

        with rasterio.open(target, "w", **profile) as dst:
            for r0 in range(0, self.height, chunk_size):
                win_h = min(chunk_size, self.height - r0)
                for c0 in range(0, self.width, chunk_size):
                    win_w = min(chunk_size, self.width - c0)
                    num_win = self._num_mm[r0 : r0 + win_h, c0 : c0 + win_w]
                    den_win = self._den_mm[r0 : r0 + win_h, c0 : c0 + win_w]
                    out_win = np.full((win_h, win_w), nodata, dtype=np.float32)
                    has_val = den_win > 0.0
                    if np.any(has_val):
                        np.divide(num_win, den_win, out=out_win, where=has_val)
                        np.clip(out_win, 0.0, 1.0, out=out_win, where=has_val)
                    dst.write(out_win, 1, window=Window(c0, r0, win_w, win_h))

            factors = _choose_overview_factors(self.height, self.width)
            if factors:
                dst.build_overviews(factors, Resampling.average)
                dst.update_tags(ns="rio_overview", resampling="average")

        return target

    def close(self) -> None:
        """Release Windows mmap file locks and delete temporary memmap files."""
        for attr in ("_num_mm", "_den_mm"):
            mm = getattr(self, attr, None)
            if mm is not None:
                try:
                    mm.flush()
                except Exception:
                    pass
                raw_mmap = getattr(mm, "_mmap", None)
                if raw_mmap is not None:
                    try:
                        raw_mmap.close()
                    except Exception:
                        pass
                setattr(self, attr, None)

        gc.collect()
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=False)
