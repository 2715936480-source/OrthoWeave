"""Standardized offline performance benchmark (`orthoweave bench`)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from orthoweave import __version__
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas.bench import BenchReport
from orthoweave.schemas.model_spec import ModelSpec


def _write_synthetic_bench_pair(
    out_dir: Path,
    size: int,
    tile_size: int,
) -> tuple[Path, Path]:
    """Stream-generate a deterministic bi-temporal uint16 GeoTIFF pair."""
    chunk = min(512, size)
    tf = from_origin(500000.0, 3400000.0 + size * 10.0, 10.0, 10.0)
    t1_path = out_dir / "bench_t1.tif"
    t2_path = out_dir / "bench_t2.tif"

    empty_side = min(tile_size, size // 2) if size >= tile_size * 2 else 0
    block_sz = 256 if size >= 256 else max(16, (size // 16) * 16)

    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 4,
        "dtype": "uint16",
        "crs": "EPSG:32650",
        "transform": tf,
        "nodata": 0,
        "tiled": True,
        "blockxsize": block_sz,
        "blockysize": block_sz,
        "compress": "deflate",
    }

    with rasterio.open(t1_path, "w", **profile) as d1, rasterio.open(
        t2_path, "w", **profile
    ) as d2:
        for r0 in range(0, size, chunk):
            rh = min(chunk, size - r0)
            for c0 in range(0, size, chunk):
                cw = min(chunk, size - c0)
                a1 = np.empty((4, rh, cw), dtype=np.uint16)
                a1[0] = 600   # red
                a1[1] = 850   # green
                a1[2] = 450   # blue
                a1[3] = 3400  # nir (healthy veg)
                a2 = a1.copy()

                # Inject an empty NoData corner region to exercise empty-tile skipping.
                if empty_side > 0 and r0 < empty_side and c0 < empty_side:
                    er = min(rh, empty_side - r0)
                    ec = min(cw, empty_side - c0)
                    a1[:, :er, :ec] = 0
                    a2[:, :er, :ec] = 0

                # Plant deterministic change squares in the interior.
                p1_r0, p1_r1 = size // 2, min(size, size // 2 + max(16, size // 16))
                p1_c0, p1_c1 = size // 2, min(size, size // 2 + max(16, size // 16))
                ir0 = max(0, p1_r0 - r0)
                ir1 = min(rh, p1_r1 - r0)
                ic0 = max(0, p1_c0 - c0)
                ic1 = min(cw, p1_c1 - c0)
                if ir1 > ir0 and ic1 > ic0:
                    a2[0, ir0:ir1, ic0:ic1] = 3200
                    a2[3, ir0:ir1, ic0:ic1] = 900

                win = Window(c0, r0, cw, rh)
                d1.write(a1, window=win)
                d2.write(a2, window=win)

    return t1_path, t2_path


def run_benchmark(
    *,
    size: int = 4096,
    tile_size: int = 512,
    overlap: int = 64,
    blend_mode: str = "hann",
    batch_size: int = 4,
) -> BenchReport:
    """Run a reproducible offline streaming benchmark and remove all temporary files."""
    if size < 64:
        raise ValueError(f"size must be >= 64, got {size}")
    if tile_size < 32 or tile_size > 8192:
        raise ValueError(f"tile_size must be in [32, 8192], got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size})")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    spec = ModelSpec.model_validate(
        {
            "name": "orthoweave_bench_dndvi",
            "task": "spectral_index",
            "backend": {
                "type": "spectral_formula",
                "formula": "dndvi",
                "params": {"direction": "abs", "mapping": "linear", "low": 0.0, "high": 0.8},
            },
            "input": {
                "temporal_inputs": 2,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "tiling": {
                "tile_size": tile_size,
                "overlap": overlap,
                "blend_mode": blend_mode,
                "pad_mode": "reflect",
                "batch_size": batch_size,
            },
            "postprocess": {
                "threshold": 0.5,
                "min_area_m2": 500.0,
                "simplify_tolerance_m": 1.0,
            },
        }
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="orthoweave_bench_"))
    try:
        t1, t2 = _write_synthetic_bench_pair(tmp_dir, size=size, tile_size=tile_size)
        out_dir = tmp_dir / "outputs"
        result = run_pipeline(spec, t1, out_dir, t2_path=t2, temp_dir=tmp_dir)
        m = result.manifest
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=False)

    total_pixels = int(size * size)
    total_sec = float(m.stage_timings_sec.get("total", 0.0))
    throughput = (total_pixels / 1e6) / total_sec if total_sec > 0.0 else 0.0

    return BenchReport(
        schema_version="0.1",
        engine_version=__version__,
        image_size=(size, size),
        total_pixels=total_pixels,
        tile_size=tile_size,
        overlap=overlap,
        blend_mode=blend_mode,
        batch_size=batch_size,
        total_tiles=m.total_tiles,
        processed_tiles=m.processed_tiles,
        skipped_empty_tiles=m.skipped_empty_tiles,
        detected_patches=m.detected_patches,
        stage_timings_sec=m.stage_timings_sec,
        throughput_mpix_per_sec=round(throughput, 3),
        peak_memory_mb=float(m.peak_memory_mb or 0.0),
        temp_cleaned=not tmp_dir.exists(),
    )
