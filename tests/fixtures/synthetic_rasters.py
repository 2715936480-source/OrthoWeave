"""Deterministic synthetic GeoTIFF factories for OrthoWeave tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin

# Keep fixture generation 100% offline.
pyproj.network.set_network_enabled(False)


def _make_base_array(
    rng: np.random.Generator,
    bands: int,
    height: int,
    width: int,
    low: int = 100,
    high: int = 4000,
) -> np.ndarray:
    return rng.integers(low, high, size=(bands, height, width), dtype=np.uint16)


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    *,
    nodata: float | None = 0,
    tiled: bool = True,
    block_size: int = 256,
    build_overviews: bool = True,
    compress: str = "deflate",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bands, height, width = data.shape
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": bands,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": compress,
        "tiled": tiled,
    }
    if tiled:
        profile["blockxsize"] = block_size
        profile["blockysize"] = block_size

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if build_overviews:
            dst.build_overviews([2, 4], Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
    return path


def create_aligned_utm_pair(out_dir: Path) -> tuple[Path, Path]:
    """(a) Well-aligned bi-temporal 4-band UTM (EPSG:32650) GeoTIFF pair."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    transform = from_origin(500000.0, 3405120.0, 10.0, 10.0)

    arr_t1 = _make_base_array(rng, 4, 512, 512)
    arr_t2 = arr_t1.copy()
    # Deterministic change patch in the center.
    arr_t2[:, 200:264, 200:264] = np.uint16(3500)

    t1 = _write_geotiff(
        out_dir / "aligned_t1_utm.tif",
        arr_t1,
        "EPSG:32650",
        transform,
        nodata=0,
        tiled=True,
        block_size=256,
        build_overviews=True,
    )
    t2 = _write_geotiff(
        out_dir / "aligned_t2_utm.tif",
        arr_t2,
        "EPSG:32650",
        transform,
        nodata=0,
        tiled=True,
        block_size=256,
        build_overviews=True,
    )
    return t1, t2


def create_mismatched_dirty_pair(out_dir: Path) -> tuple[Path, Path]:
    """(b) Mismatched CRS (EPSG:32650 vs EPSG:4326) + resolution + partial overlap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    # T1: 512x512, 10m resolution in EPSG:32650, tiled + overviews.
    minx, miny, maxx, maxy = 500000.0, 3400000.0, 505120.0, 3405120.0
    t1_transform = from_origin(minx, maxy, 10.0, 10.0)
    arr_t1 = _make_base_array(rng, 4, 512, 512)
    t1 = _write_geotiff(
        out_dir / "dirty_t1_utm.tif",
        arr_t1,
        "EPSG:32650",
        t1_transform,
        nodata=0,
        tiled=True,
        block_size=256,
        build_overviews=True,
    )

    # T2: Reproject bounds to EPSG:4326, shift east by 50% and north by 30%, coarser grid (200x200).
    transformer = pyproj.Transformer.from_crs("EPSG:32650", "EPSG:4326", always_xy=True)
    corners = [
        transformer.transform(minx, miny),
        transformer.transform(maxx, miny),
        transformer.transform(maxx, maxy),
        transformer.transform(minx, maxy),
    ]
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    wgs_minx, wgs_maxx = min(lons), max(lons)
    wgs_miny, wgs_maxy = min(lats), max(lats)
    lon_span = wgs_maxx - wgs_minx
    lat_span = wgs_maxy - wgs_miny

    shift_minx = wgs_minx + 0.5 * lon_span
    shift_maxx = wgs_maxx + 0.5 * lon_span
    shift_miny = wgs_miny + 0.3 * lat_span
    shift_maxy = wgs_maxy + 0.3 * lat_span

    t2_width, t2_height = 200, 200
    t2_transform = from_bounds(shift_minx, shift_miny, shift_maxx, shift_maxy, t2_width, t2_height)
    arr_t2 = _make_base_array(rng, 4, t2_height, t2_width)
    t2 = _write_geotiff(
        out_dir / "dirty_t2_wgs84.tif",
        arr_t2,
        "EPSG:4326",
        t2_transform,
        nodata=0,
        tiled=False,
        build_overviews=False,
    )
    return t1, t2


def create_slanted_nodata_raster(out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """(c) Raster with slanted NoData borders and fully empty (all-NoData) blocks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    height, width, bands = 512, 512, 4
    arr = _make_base_array(rng, bands, height, width)

    yy, xx = np.mgrid[0:height, 0:width]
    # Rotated/diamond swath leaving triangular NoData borders at all four corners.
    ny = (yy - height / 2.0) / (height / 2.0)
    nx = (xx - width / 2.0) / (width / 2.0)
    valid_mask = (np.abs(nx * 0.85 + ny * 0.52) < 0.72) & (
        np.abs(-nx * 0.52 + ny * 0.85) < 0.72
    )
    arr[:, ~valid_mask] = 0

    # Force top-left and bottom-right 128x128 blocks to be completely empty (NoData=0).
    arr[:, 0:128, 0:128] = 0
    arr[:, 384:512, 384:512] = 0

    final_valid_mask = np.all(arr != 0, axis=0)
    expected_valid_pixels = int(np.count_nonzero(final_valid_mask))
    total_pixels = height * width
    expected_valid_ratio = expected_valid_pixels / total_pixels

    transform = from_origin(510000.0, 3415120.0, 10.0, 10.0)
    path = _write_geotiff(
        out_dir / "slanted_nodata.tif",
        arr,
        "EPSG:32650",
        transform,
        nodata=0,
        tiled=True,
        block_size=128,
        build_overviews=False,
    )
    meta = {
        "expected_valid_pixels": expected_valid_pixels,
        "expected_total_pixels": total_pixels,
        "expected_valid_ratio": expected_valid_ratio,
        "expected_min_empty_blocks": 2,
    }
    return path, meta


def create_disjoint_pair(out_dir: Path) -> tuple[Path, Path]:
    """(d) Two valid rasters with zero spatial overlap (~50 km apart)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(999)

    arr1 = _make_base_array(rng, 4, 256, 256)
    arr2 = _make_base_array(rng, 4, 256, 256)

    t1 = _write_geotiff(
        out_dir / "disjoint_t1.tif",
        arr1,
        "EPSG:32650",
        from_origin(500000.0, 3402560.0, 10.0, 10.0),
        nodata=0,
        tiled=True,
        block_size=128,
        build_overviews=True,
    )
    t2 = _write_geotiff(
        out_dir / "disjoint_t2.tif",
        arr2,
        "EPSG:32650",
        from_origin(550000.0, 3452560.0, 10.0, 10.0),
        nodata=0,
        tiled=True,
        block_size=128,
        build_overviews=True,
    )
    return t1, t2


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tmp_synthetic")
    create_aligned_utm_pair(target)
    create_mismatched_dirty_pair(target)
    create_slanted_nodata_raster(target)
    create_disjoint_pair(target)
    print(f"Generated synthetic GeoTIFFs in {target}")
