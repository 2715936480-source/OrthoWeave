"""Tests for streaming cloud/quality masks (20m SCL -> 10m nearest & nonzero_invalid)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import box
from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.io.aligner import open_aligned_view
from orthoweave.io.exporter import read_gpkg_features
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import CloudMaskSpec, ModelSpec, RunManifest
from orthoweave.tiling.weaver import PROB_NODATA

REPO_ROOT = Path(__file__).resolve().parent.parent
S2_FIRE_YAML = REPO_ROOT / "configs" / "examples" / "sentinel2_fire_dnbr.yaml"

runner = CliRunner()


def test_sentinel2_20m_scl_nearest_and_full_isolation(tmp_path: Path) -> None:
    # 10m 256x256 bi-temporal 12-band Sentinel-2 L2A pair (NIR=8, SWIR2=12).
    h, w = 256, 256
    tf_10m = from_origin(500000.0, 3402560.0, 10.0, 10.0)
    arr1 = np.full((12, h, w), 1000, dtype=np.uint16)
    arr1[7] = 4500   # band 8 (NIR)
    arr1[11] = 1200  # band 12 (SWIR2) -> NBR ~ 0.58

    arr2 = arr1.copy()
    # Patch A (under cloud/shadow): rows [40:80], cols [40:80] (strong burn signal that MUST be masked!)
    arr2[7, 40:80, 40:80] = 900
    arr2[11, 40:80, 40:80] = 4800
    # Patch B (clear sky): rows [160:200], cols [160:200] (real burn scar that MUST be detected!)
    arr2[7, 160:200, 160:200] = 900
    arr2[11, 160:200, 160:200] = 4800

    t1 = tmp_path / "s2_t1_10m.tif"
    t2 = tmp_path / "s2_t2_10m.tif"
    for p, a in ((t1, arr1), (t2, arr2)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=12,
            dtype="uint16",
            crs="EPSG:32650",
            transform=tf_10m,
            nodata=0,
            tiled=True,
            blockxsize=128,
            blockysize=128,
        ) as dst:
            dst.write(a)

    # 20m 128x128 SCL mask containing ONLY {3, 4, 8, 9} (no 5/6/7 allowed after alignment!).
    tf_20m = from_origin(500000.0, 3402560.0, 20.0, 20.0)
    scl = np.full((128, 128), 4, dtype=np.uint8)  # 4 = Vegetation (clear)
    # Cover Patch A ([40:80, 40:80] in 10m == [20:40, 20:40] in 20m) + surrounding with classes 3, 8, 9.
    scl[16:28, 16:44] = 8  # Cloud Medium Prob
    scl[28:38, 16:44] = 9  # Cloud High Prob
    scl[38:44, 16:44] = 3  # Cloud Shadow
    scl_path = tmp_path / "s2_scl_20m.tif"
    with rasterio.open(
        scl_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype="uint8",
        crs="EPSG:32650",
        transform=tf_20m,
        nodata=0,
    ) as dst:
        dst.write(scl, 1)

    # (a) Assert nearest-neighbor alignment creates zero illegal intermediate classes.
    mask_spec = CloudMaskSpec(enabled=True, mode="sentinel2_scl", source="external")
    with open_aligned_view(t1, t2, mask1_path=scl_path, cloud_mask_spec=mask_spec) as view:
        assert view.cloud_mask is not None
        assert view.cloud_mask.resampling == "nearest"
        aligned_raw = view.cloud_mask.read_raw_window("t1", 0, 0, h, w)
        assert set(np.unique(aligned_raw).tolist()) == {3, 4, 8, 9}

    # (b)-(d) Run full CLI `orthoweave run --mask1`.
    out_dir = tmp_path / "s2_out"
    cli_res = runner.invoke(
        app,
        [
            "run",
            "--model",
            str(S2_FIRE_YAML),
            "--t1",
            str(t1),
            "--t2",
            str(t2),
            "--mask1",
            str(scl_path),
            "--out",
            str(out_dir),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output

    expected_cloud_2d = np.repeat(np.repeat(np.isin(scl, [0, 1, 3, 8, 9, 10]), 2, axis=0), 2, axis=1)
    expected_ratio = float(np.count_nonzero(expected_cloud_2d)) / float(h * w)

    with rasterio.open(out_dir / "prob_map.tif") as dst:
        prob = dst.read(1)
        assert np.all(prob[expected_cloud_2d] == PROB_NODATA)
        assert np.all(prob[~expected_cloud_2d] >= 0.0)

    _, geoms, recs = read_gpkg_features(out_dir / "result.gpkg", layer="detections")
    assert len(geoms) == 1
    assert type(recs[0]["patch_id"]) is int

    # Clear-sky Patch B should be detected; cloudy Patch A must have zero overlap.
    x0_a, y0_a = tf_10m @ (40, 40)
    x1_a, y1_a = tf_10m @ (80, 80)
    patch_a_box = box(min(x0_a, x1_a), min(y0_a, y1_a), max(x0_a, x1_a), max(y0_a, y1_a))
    x0_b, y0_b = tf_10m @ (160, 160)
    x1_b, y1_b = tf_10m @ (200, 200)
    patch_b_box = box(min(x0_b, x1_b), min(y0_b, y1_b), max(x0_b, x1_b), max(y0_b, y1_b))
    assert shapely.is_valid(geoms[0])
    assert geoms[0].intersection(patch_a_box).area == 0.0
    assert geoms[0].intersection(patch_b_box).area > 0.9 * patch_b_box.area

    manifest = RunManifest.model_validate_json((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest.cloud_mask_applied is True
    assert manifest.cloud_mask_mode == "sentinel2_scl"
    assert manifest.masked_cloud_ratio == pytest.approx(expected_ratio, abs=1e-4)
    assert "mask1" in manifest.input_sha256


def test_full_cloud_tile_skip_and_nonzero_invalid_mask(tmp_path: Path) -> None:
    h, w = 256, 256
    tf = from_origin(500000.0, 3402560.0, 10.0, 10.0)
    arr = np.full((4, h, w), 2000, dtype=np.uint16)
    arr[0] = 500
    arr[3] = 3500  # High NDVI everywhere

    t1 = tmp_path / "img.tif"
    with rasterio.open(
        t1,
        "w",
        driver="GTiff",
        height=h,
        width=w,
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

    # Generic nonzero_invalid mask where top-left 128x128 quadrant is completely cloudy (value 1).
    # Intentionally set nodata=0 on mask file to verify 0 stays clear (not masked as exterior!).
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[0:128, 0:128] = 1
    mask_path = tmp_path / "cloud_bin.tif"
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs="EPSG:32650",
        transform=tf,
        nodata=0,
    ) as dst:
        dst.write(mask, 1)

    spec = ModelSpec.model_validate(
        {
            "name": "nonzero_cloud_test",
            "task": "spectral_index",
            "backend": {"type": "spectral_formula", "formula": "ndvi"},
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "cloud_mask": {"enabled": True, "mode": "nonzero_invalid", "source": "external"},
            "tiling": {"tile_size": 128, "overlap": 0, "blend_mode": "hann", "batch_size": 2},
            "postprocess": {"threshold": 0.5, "min_area_m2": 500.0},
        }
    )

    res = run_pipeline(spec, t1, tmp_path / "out_bin", mask1_path=mask_path)
    m = res.manifest
    assert m.total_tiles == 4
    assert m.skipped_empty_tiles == 1
    assert m.processed_tiles == 3
    assert m.cloud_mask_applied is True
    assert m.cloud_mask_mode == "nonzero_invalid"
    assert m.masked_cloud_ratio == pytest.approx(0.25, abs=1e-4)

    with rasterio.open(res.prob_map_path) as dst:
        prob = dst.read(1)
        assert np.all(prob[0:128, 0:128] == PROB_NODATA)
        assert np.all(prob[128:256, :] > 0.5)
