"""Seam-blending continuity tests for hann vs center_crop sliding-window weaving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from orthoweave.backends import CallableBackend, TileBatch
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec


def _make_smooth_test_raster(path: Path, size: int = 384) -> Path:
    yy, xx = np.mgrid[0:size, 0:size]
    # Smooth 2D ramp normalized to [0.1, 0.9] stored in band 1 as uint16 [100..900].
    ramp = 0.1 + 0.8 * (0.5 * (xx / (size - 1)) + 0.5 * (yy / (size - 1)))
    arr = np.zeros((4, size, size), dtype=np.uint16)
    arr[0] = np.round(ramp * 1000.0).astype(np.uint16)
    arr[1] = 500
    arr[2] = 500
    arr[3] = 500
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=4,
        dtype="uint16",
        crs="EPSG:32650",
        transform=from_origin(500000.0, 3400000.0 + size * 10.0, 10.0, 10.0),
        nodata=0,
        tiled=True,
        blockxsize=128,
        blockysize=128,
    ) as dst:
        dst.write(arr)
    return path


def _make_spec(blend_mode: str, tile_size: int = 128, overlap: int = 32) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "name": f"seam_test_{blend_mode}",
            "task": "segmentation",
            "backend": {"type": "custom"},
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "normalization": {"strategy": "scale", "scale_factor": 1000.0},
            "tiling": {
                "tile_size": tile_size,
                "overlap": overlap,
                "blend_mode": blend_mode,
                "pad_mode": "reflect",
                "batch_size": 1,
            },
            "postprocess": {"threshold": 0.5, "min_area_m2": 0.0},
        }
    )


def test_hann_reproduces_smooth_ramp_exactly(tmp_path: Path) -> None:
    src_tif = _make_smooth_test_raster(tmp_path / "ramp.tif", size=384)
    spec = _make_spec("hann", tile_size=128, overlap=32)

    backend = CallableBackend(spec, lambda batch: batch.t1[:, 0, :, :])
    result = run_pipeline(spec, src_tif, tmp_path / "out_exact", backend=backend)

    with rasterio.open(src_tif) as s_in, rasterio.open(result.prob_map_path) as s_out:
        expected = s_in.read(1).astype(np.float32) / 1000.0
        actual = s_out.read(1)

    max_err = float(np.max(np.abs(actual - expected)))
    assert max_err < 1e-5


def test_hann_eliminates_step_seams_vs_center_crop(tmp_path: Path) -> None:
    """Inject tile-alternating bias to prove hann blending suppresses seam jumps."""
    src_tif = _make_smooth_test_raster(tmp_path / "step_src.tif", size=384)

    def _run_with_mode(mode: str) -> np.ndarray:
        spec = _make_spec(mode, tile_size=128, overlap=32)
        call_counter = {"i": 0}

        def _step_fn(batch: TileBatch) -> np.ndarray:
            # Deterministic alternating bias per tile (+0.2 / -0.2) mimicking imperfect model tiles.
            b = batch.t1.shape[0]
            out = np.empty((b, batch.t1.shape[2], batch.t1.shape[3]), dtype=np.float32)
            for bi in range(b):
                idx = call_counter["i"]
                call_counter["i"] += 1
                bias = 0.2 if (idx % 2 == 0) else -0.2
                out[bi] = 0.5 + bias
            return out

        res = run_pipeline(
            spec,
            src_tif,
            tmp_path / f"out_{mode}",
            backend=CallableBackend(spec, _step_fn),
        )
        with rasterio.open(res.prob_map_path) as ds:
            return ds.read(1)

    arr_hann = _run_with_mode("hann")
    arr_crop = _run_with_mode("center_crop")

    # Measure maximum single-pixel horizontal/vertical gradient across the fused map.
    grad_hann = max(
        float(np.max(np.abs(np.diff(arr_hann, axis=1)))),
        float(np.max(np.abs(np.diff(arr_hann, axis=0)))),
    )
    grad_crop = max(
        float(np.max(np.abs(np.diff(arr_crop, axis=1)))),
        float(np.max(np.abs(np.diff(arr_crop, axis=0)))),
    )

    assert grad_crop > 0.35  # Hard crop exposes the ~0.40 step discontinuity.
    assert grad_hann < 0.05  # Hann cosine ramp makes transitions smooth across the 32px overlap.
    assert grad_hann < 0.3 * grad_crop
