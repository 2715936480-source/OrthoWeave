"""Large-raster (4096x4096) anti-OOM streaming & memmap cleanup test."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec


def _write_large_4096_raster(path: Path) -> Path:
    size = 4096
    chunk = 512
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=4,
        dtype="uint16",
        crs="EPSG:32650",
        transform=from_origin(500000.0, 3440960.0, 10.0, 10.0),
        nodata=0,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="lzw",
    ) as dst:
        # Write low-vegetation background chunk-by-chunk (zero full-image array in test too).
        bg = np.empty((4, chunk, chunk), dtype=np.uint16)
        bg[0] = 2000
        bg[1] = 1800
        bg[2] = 1500
        bg[3] = 2100

        fg = np.empty((4, chunk, chunk), dtype=np.uint16)
        fg[0] = 500
        fg[1] = 800
        fg[2] = 400
        fg[3] = 3500

        for r0 in range(0, size, chunk):
            for c0 in range(0, size, chunk):
                block = fg if (r0 == 1536 and c0 == 1536) else bg
                dst.write(block, window=Window(c0, r0, chunk, chunk))
    return path


def test_large_4096_low_memory_and_memmap_cleanup(tmp_path: Path) -> None:
    large_tif = _write_large_4096_raster(tmp_path / "large_4096.tif")
    out_dir = tmp_path / "out_4096"
    spec = ModelSpec.model_validate(
        {
            "name": "oom_guard_ndvi",
            "task": "spectral_index",
            "backend": {
                "type": "spectral_formula",
                "formula": "ndvi",
                "params": {"mapping": "linear", "low": 0.0, "high": 1.0},
            },
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "tiling": {
                "tile_size": 512,
                "overlap": 64,
                "blend_mode": "hann",
                "pad_mode": "reflect",
                "batch_size": 2,
            },
            "postprocess": {
                "threshold": 0.5,
                "min_area_m2": 5000.0,
                "simplify_tolerance_m": 2.0,
            },
        }
    )

    tracemalloc.start()
    try:
        res = run_pipeline(spec, large_tif, out_dir, temp_dir=out_dir)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mb = peak_bytes / (1024.0 * 1024.0)
    assert peak_mb < 150.0, f"Peak Python heap memory exceeded 150 MB: {peak_mb:.2f} MB"
    assert res.manifest.peak_memory_mb is not None and res.manifest.peak_memory_mb < 150.0

    # Verify temporary memmap directories/files are completely removed.
    assert list(out_dir.glob("orthoweave_mm_*")) == []
    assert list(out_dir.rglob("*.dat")) == []

    # Verify valid output artifacts.
    assert res.prob_map_path.exists()
    assert res.gpkg_path.exists()
    assert res.manifest_path.exists()
    assert res.manifest.detected_patches == 1
    with rasterio.open(res.prob_map_path) as dst:
        assert dst.width == 4096 and dst.height == 4096
        assert dst.profile.get("tiled") is True
        assert len(dst.overviews(1)) >= 2
