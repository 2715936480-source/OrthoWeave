"""Regression tests for exact cross-chunk polygon merging and int64 patch_id."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pyogrio.raw
import pytest
import rasterio
import shapely
from rasterio.transform import Affine, from_origin

from orthoweave.io.exporter import GPKG_FIELDS, export_patches_gpkg, read_gpkg_features
from orthoweave.postprocess.vectorizer import extract_and_filter_patches
from orthoweave.schemas.model_spec import PostprocessSpec


@pytest.mark.parametrize(
    ("crs", "transform"),
    [
        ("EPSG:32650", from_origin(500000.0, 3402560.0, 10.0, 10.0)),
        # Irrational degree step that previously caused ULP gaps across chunk lines.
        (
            "EPSG:4326",
            Affine(
                0.0002675433100732505,
                0.0,
                117.02675433100733,
                0.0,
                -0.00023105838461621176,
                30.79295372038165,
            ),
        ),
    ],
)
def test_cross_chunk_merge_and_int64_patch_id(
    tmp_path: Path,
    crs: str,
    transform: Affine,
) -> None:
    size = 256
    prob = np.zeros((size, size), dtype=np.float32)
    # Single large connected patch crossing chunk lines at x=64,128,192 and y=64,128,192.
    prob[30:220, 30:220] = 0.9

    prob_path = tmp_path / f"cross_chunk_{crs.replace(':', '_')}.tif"
    with rasterio.open(
        prob_path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-1.0,
        tiled=True,
        blockxsize=64,
        blockysize=64,
    ) as dst:
        dst.write(prob, 1)

    post_spec = PostprocessSpec(threshold=0.5, min_area_m2=100.0, simplify_tolerance_m=0.0)
    patches = extract_and_filter_patches(prob_path, post_spec, chunk_size=64)

    # Must merge into strictly 1 unified polygon with zero grid-line splitting.
    assert len(patches) == 1
    assert patches[0].patch_id == 1
    assert isinstance(patches[0].patch_id, int)
    assert shapely.is_valid(patches[0].geometry)

    gpkg_path = tmp_path / f"result_{crs.replace(':', '_')}.gpkg"
    export_patches_gpkg(patches, gpkg_path, crs=crs)

    # Verify SQLite column type is INTEGER.
    con = sqlite3.connect(gpkg_path)
    try:
        cols = {row[1]: row[2] for row in con.execute("PRAGMA table_info(detections)").fetchall()}
    finally:
        con.close()
    assert cols["patch_id"].upper() == "INTEGER"

    # Verify pyogrio raw dtype is int64.
    meta, _, geoms_wkb, field_data = pyogrio.raw.read(gpkg_path, layer="detections")
    assert list(meta["fields"]) == GPKG_FIELDS
    assert len(geoms_wkb) == 1
    assert field_data[0].dtype == np.int64
    assert int(field_data[0][0]) == 1

    # Verify typed reader helper returns Python int (not float 1.0).
    _, geoms, records = read_gpkg_features(gpkg_path, layer="detections")
    assert len(geoms) == 1
    assert len(records) == 1
    assert type(records[0]["patch_id"]) is int
    assert records[0]["patch_id"] == 1
