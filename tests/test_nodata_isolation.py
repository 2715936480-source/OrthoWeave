"""Strict NoData black-border isolation test across inference and simplification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyogrio.raw
import rasterio
import shapely
from rasterio.features import shapes as raster_shapes
from rasterio.transform import from_origin
from shapely.geometry import shape

from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec
from orthoweave.tiling.weaver import PROB_NODATA


def test_slanted_nodata_zero_leakage(tmp_path: Path) -> None:
    height, width = 512, 512
    yy, xx = np.mgrid[0:height, 0:width]
    ny = (yy - height / 2.0) / (height / 2.0)
    nx = (xx - width / 2.0) / (width / 2.0)
    valid_mask = (np.abs(nx * 0.85 + ny * 0.52) < 0.72) & (
        np.abs(-nx * 0.52 + ny * 0.85) < 0.72
    )
    # Force at least two 128x128 blocks completely empty (skipped by engine).
    valid_mask[0:128, 0:128] = False
    valid_mask[384:512, 384:512] = False

    # High NDVI inside the entire valid diamond right up to the slanted NoData edge.
    arr = np.zeros((4, height, width), dtype=np.uint16)
    arr[0, valid_mask] = 400
    arr[1, valid_mask] = 700
    arr[2, valid_mask] = 350
    arr[3, valid_mask] = 3800

    src_path = tmp_path / "slanted_signal.tif"
    tf = from_origin(510000.0, 3415120.0, 10.0, 10.0)
    with rasterio.open(
        src_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype="uint16",
        crs="EPSG:32650",
        transform=tf,
        nodata=0,
        tiled=True,
        blockxsize=128,
        blockysize=128,
    ) as dst:
        dst.write(arr)

    spec = ModelSpec.model_validate(
        {
            "name": "slanted_ndvi_guard",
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
                "nodata_policy": "mask_any",
            },
            "tiling": {
                "tile_size": 128,
                "overlap": 0,
                "blend_mode": "hann",
                "pad_mode": "reflect",
                "batch_size": 4,
            },
            "postprocess": {
                "threshold": 0.5,
                "min_area_m2": 500.0,
                "simplify_tolerance_m": 15.0,  # Aggressive simplification tests NoData clip guard.
            },
        }
    )

    res = run_pipeline(spec, src_path, tmp_path / "out_slanted")
    assert res.manifest.skipped_empty_tiles >= 2

    with rasterio.open(res.prob_map_path) as dst:
        prob = dst.read(1)
        assert dst.nodata == PROB_NODATA

    # Every original NoData pixel must strictly remain PROB_NODATA.
    assert np.all(prob[~valid_mask] == PROB_NODATA)
    # Every valid pixel must be valid finite probability in [0, 1].
    assert np.all((prob[valid_mask] >= 0.0) & (prob[valid_mask] <= 1.0))

    # Build exact NoData geometry union and assert zero polygon overlap.
    nodata_u8 = (~valid_mask).astype(np.uint8)
    nodata_union = shapely.unary_union(
        [shape(gd) for gd, v in raster_shapes(nodata_u8, mask=(nodata_u8 == 1), transform=tf) if v == 1]
    )

    _, _, geoms_wkb, _ = pyogrio.raw.read(res.gpkg_path, layer="detections")
    assert len(geoms_wkb) >= 1
    for g in shapely.from_wkb(geoms_wkb):
        assert shapely.is_valid(g)
        overlap_area = float(g.intersection(nodata_union).area)
        assert overlap_area < 1e-6, f"Polygon leaked into NoData border by {overlap_area} m^2"
