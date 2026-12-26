"""Regression tests for Stage 3 high-fragmentation performance, accuracy, and cloud safety."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import rasterio.features
import shapely
from rasterio.transform import from_bounds, from_origin

from orthoweave.postprocess.vectorizer import extract_and_filter_patches
from orthoweave.schemas.model_spec import PostprocessSpec


def _write_prob(path: Path, arr: np.ndarray, crs: str, transform: rasterio.Affine) -> Path:
    h, w = arr.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-1.0,
        tiled=True,
        blockxsize=128,
        blockysize=128,
        compress="deflate",
    ) as dst:
        dst.write(arr, 1)
    return path


def _verify_cloud_and_stats(
    prob_path: Path,
    patches: list,
    *,
    expect_zero_overlap: bool = True,
) -> None:
    assert len(patches) >= 1
    for p in patches:
        assert shapely.is_valid(p.geometry)
        assert p.area_m2 > 0.0
        assert 0.0 <= p.mean_prob <= 1.0
        assert 0.0 <= p.max_prob <= 1.0
        assert p.max_prob >= p.mean_prob - 1e-6

    with rasterio.open(prob_path) as src:
        arr = src.read(1)
        nodata_mask = (~np.isfinite(arr)) | (arr < 0.0)
        labels = rasterio.features.rasterize(
            [(p.geometry, p.patch_id) for p in patches],
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            dtype=np.int32,
            all_touched=False,
        )
        if expect_zero_overlap:
            assert int(np.count_nonzero((labels > 0) & nodata_mask)) == 0

        # Cross-check per-patch mean_prob / max_prob against raw raster pixels.
        for p in patches:
            mask = (labels == p.patch_id) & (~nodata_mask)
            if np.any(mask):
                vals = arr[mask]
                assert abs(p.mean_prob - float(np.mean(vals))) < 1e-5
                assert abs(p.max_prob - float(np.max(vals))) < 1e-5


def test_high_frag_utm_fast_path_cloud_and_stats(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    size = 512
    prob = rng.uniform(0.0, 0.4, size=(size, size)).astype(np.float32)

    # Inject 800 tiny noise specks (1-9 px) well below min_area_m2=2000 (20 px at 10m/px)
    for _ in range(800):
        r = int(rng.integers(0, size - 4))
        c = int(rng.integers(0, size - 4))
        prob[r : r + int(rng.integers(1, 4)), c : c + int(rng.integers(1, 4))] = 0.9

    # Keep known patches isolated from random noise: clear a clean region around them
    prob[80:460, 80:460] = 0.1
    # Patch A: crosses chunk_size=128 vertical & horizontal seams (128, 128), with a -1.0 cloud hole inside
    prob[96:176, 96:176] = 0.85
    prob[120:144, 120:144] = -1.0
    # Patch B: completely interior medium patch (30x20 = 600 px = 60,000 m^2) with gradient probabilities
    prob[260:290, 200:220] = np.linspace(0.55, 0.95, 20, dtype=np.float32)[None, :]
    # Cloud strip adjacent to Patch B right edge
    prob[260:290, 220:230] = -1.0

    prob_path = _write_prob(
        tmp_path / "frag_utm.tif",
        prob,
        "EPSG:32650",
        from_origin(420000.0, 3240000.0, 10.0, 10.0),
    )
    spec = PostprocessSpec(threshold=0.5, min_area_m2=2000.0, simplify_tolerance_m=5.0)
    patches = extract_and_filter_patches(prob_path, spec, chunk_size=128)

    # All 800 noise specks must be filtered out; check Patch A & Patch B survive cleanly.
    _verify_cloud_and_stats(prob_path, patches)
    areas = sorted(p.area_m2 for p in patches)
    # Expected: Patch A = (80*80 - 24*24)*100 = 582,400 m^2; Patch B = 30*20*100 = 60,000 m^2
    assert any(abs(a - 582400.0) / 582400.0 < 0.02 for a in areas)
    assert any(abs(a - 60000.0) / 60000.0 < 0.02 for a in areas)


def test_high_frag_geographic_epsg4326_cached_transformer(tmp_path: Path) -> None:
    lon_c, lat_c = 116.28, 29.18
    geod = pyproj.Geod(ellps="WGS84")
    m_per_deg_lon = abs(geod.inv(lon_c - 0.5, lat_c, lon_c + 0.5, lat_c)[2])
    m_per_deg_lat = abs(geod.inv(lon_c, lat_c - 0.5, lon_c, lat_c + 0.5)[2])

    size = 384
    px_lon = 10.0 / m_per_deg_lon
    px_lat = 10.0 / m_per_deg_lat
    bounds = (
        lon_c - (size / 2.0) * px_lon,
        lat_c - (size / 2.0) * px_lat,
        lon_c + (size / 2.0) * px_lon,
        lat_c + (size / 2.0) * px_lat,
    )

    rng = np.random.default_rng(202)
    prob = rng.uniform(0.0, 0.35, size=(size, size)).astype(np.float32)
    # Scatter 400 tiny specks around edges
    for _ in range(400):
        r = int(rng.integers(0, 60))
        c = int(rng.integers(0, size - 4))
        prob[r : r + 2, c : c + 2] = 0.92

    # Clean center for exact known patches
    prob[80:340, 60:340] = 0.05
    # Patch 1: 40x40 px = ~160,000 m^2 spanning chunk_size=192 seam, with -1.0 hole
    prob[172:212, 172:212] = 0.78
    prob[186:198, 186:198] = -1.0
    # Patch 2: 20x15 px = ~30,000 m^2 interior patch
    prob[260:280, 100:115] = 0.91

    prob_path = _write_prob(
        tmp_path / "frag_wgs84.tif",
        prob,
        "EPSG:4326",
        from_bounds(*bounds, size, size),
    )
    spec = PostprocessSpec(threshold=0.5, min_area_m2=2000.0, simplify_tolerance_m=5.0)
    patches = extract_and_filter_patches(prob_path, spec, chunk_size=192)

    _verify_cloud_and_stats(prob_path, patches)
    # Expected ~145,600 m^2 and ~30,000 m^2; zero specks survive
    areas = sorted(p.area_m2 for p in patches)
    assert len(patches) == 2
    assert abs(areas[0] - 30000.0) / 30000.0 < 0.03
    assert abs(areas[1] - 145600.0) / 145600.0 < 0.03


def test_high_frag_2048_speed_and_validity(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    size = 2048
    prob = rng.uniform(0.0, 0.4, size=(size, size)).astype(np.float32)

    # 3,000 tiny 1-9 px noise specks
    for _ in range(3000):
        r = int(rng.integers(0, size - 4))
        c = int(rng.integers(0, size - 4))
        prob[r : r + int(rng.integers(1, 4)), c : c + int(rng.integers(1, 4))] = 0.95

    # 120 valid patches (10x10 = 10,000 m^2)
    for _ in range(120):
        r = int(rng.integers(10, size - 25))
        c = int(rng.integers(10, size - 25))
        prob[r : r + 10, c : c + 10] = 0.85

    # Cloud cutouts
    for _ in range(40):
        r = int(rng.integers(0, size - 30))
        c = int(rng.integers(0, size - 30))
        prob[r : r + 24, c : c + 24] = -1.0

    prob_path = _write_prob(
        tmp_path / "frag_2048.tif",
        prob,
        "EPSG:32650",
        from_origin(420000.0, 3240000.0, 10.0, 10.0),
    )
    spec = PostprocessSpec(threshold=0.5, min_area_m2=2000.0, simplify_tolerance_m=5.0)
    t0 = time.perf_counter()
    patches = extract_and_filter_patches(prob_path, spec, chunk_size=1024)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"2048x2048 high-fragmentation Stage 3 too slow: {elapsed:.2f}s"
    _verify_cloud_and_stats(prob_path, patches)
