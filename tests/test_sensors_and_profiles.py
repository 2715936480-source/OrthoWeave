"""Tests for built-in satellite sensor presets, symbolic bands, and `orthoweave profiles`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.io.exporter import read_gpkg_features
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec
from orthoweave.sensors import SENSOR_PROFILES, get_sensor_profile, list_sensor_profiles

REPO_ROOT = Path(__file__).resolve().parent.parent
S2_FIRE_YAML = REPO_ROOT / "configs" / "examples" / "sentinel2_fire_dnbr.yaml"
GF2_VEG_YAML = REPO_ROOT / "configs" / "examples" / "gf2_vegetation_dndvi.yaml"

runner = CliRunner()


def test_all_required_sensor_profiles_exist() -> None:
    required = {
        "sentinel2_l2a",
        "landsat8_9_oli",
        "gf1_wfv",
        "gf1_pms",
        "gf2_pms",
        "gf6_wfv",
        "zy3_mux",
        "jl1_kf",
    }
    names = {p.name for p in list_sensor_profiles()}
    assert required.issubset(names)
    assert len(SENSOR_PROFILES) >= 8

    s2 = get_sensor_profile("SENTINEL2_L2A")
    assert s2.band_mapping["RED"] == 4
    assert s2.band_mapping["NIR"] == 8
    assert s2.band_mapping["SWIR2"] == 12
    assert s2.default_scale_factor == 10000.0
    assert s2.has_cloud_mask_preset is True

    gf6 = get_sensor_profile("gf6_wfv")
    assert {"RE1", "RE2", "PURPLE", "YELLOW"}.issubset(gf6.band_mapping.keys())


def test_cli_profiles_outputs_and_errors() -> None:
    res_all = runner.invoke(app, ["profiles"])
    assert res_all.exit_code == 0, res_all.output
    for name in ("sentinel2_l2a", "landsat8_9_oli", "gf1_wfv", "gf2_pms", "gf6_wfv", "zy3_mux", "jl1_kf"):
        assert name in res_all.stdout

    res_one = runner.invoke(app, ["profiles", "--name", "gf6_wfv"])
    assert res_one.exit_code == 0
    assert "RE1" in res_one.stdout and "YELLOW" in res_one.stdout

    res_json = runner.invoke(app, ["profiles", "--json"])
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.stdout)
    assert isinstance(parsed, list)
    assert len(parsed) >= 8

    res_bad = runner.invoke(app, ["profiles", "--name", "nonexistent_sat"])
    assert res_bad.exit_code != 0


def test_example_configs_and_symbolic_resolution() -> None:
    s2_spec = ModelSpec.from_yaml(S2_FIRE_YAML)
    assert s2_spec.sensor == "sentinel2_l2a"
    assert s2_spec.input.band_mapping["NIR"] == 8
    assert s2_spec.input.band_mapping["SWIR2"] == 12
    assert s2_spec.input.input_order == ["NIR", "SWIR2"]
    assert s2_spec.normalization.scale_factor == 10000.0
    assert s2_spec.cloud_mask is not None
    assert s2_spec.cloud_mask.mode == "sentinel2_scl"

    gf2_spec = ModelSpec.from_yaml(GF2_VEG_YAML)
    assert gf2_spec.sensor == "gf2_pms"
    assert gf2_spec.input.band_mapping["BLUE"] == 1
    assert gf2_spec.input.band_mapping["RED"] == 3
    assert gf2_spec.input.band_mapping["NIR"] == 4
    assert gf2_spec.normalization.scale_factor == 1023.0


def test_manual_override_and_integer_bands_backward_compat() -> None:
    # Manual override wins over sensor preset defaults.
    overridden = ModelSpec.model_validate(
        {
            "name": "override_demo",
            "sensor": "gf2_pms",
            "task": "spectral_index",
            "backend": {"type": "spectral_formula", "formula": "ndvi"},
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"RED": 1},
                "bands": ["RED", "GREEN", "BLUE", "NIR"],
            },
            "normalization": {"strategy": "scale", "scale_factor": 2048.0},
        }
    )
    assert overridden.input.band_mapping["RED"] == 1
    assert overridden.input.band_mapping["NIR"] == 4
    assert overridden.normalization.scale_factor == 2048.0

    # Raw integer band list like [4, 3, 2, 8] stays 100% supported.
    legacy = ModelSpec.model_validate(
        {
            "name": "legacy_int_bands",
            "task": "segmentation",
            "backend": {"type": "custom"},
            "input": {
                "temporal_inputs": 1,
                "bands": [4, 3, 2, 8],
            },
        }
    )
    assert [legacy.input.band_mapping[k] for k in legacy.input.input_order] == [4, 3, 2, 8]


def test_gf2_profile_e2e_run(tmp_path: Path) -> None:
    # GF-2 MSS band order: 1=BLUE, 2=GREEN, 3=RED, 4=NIR (10-bit 0..1023)
    h, w = 256, 256
    arr1 = np.empty((4, h, w), dtype=np.uint16)
    arr1[0] = 100  # B
    arr1[1] = 180  # G
    arr1[2] = 120  # R
    arr1[3] = 750  # NIR (healthy veg NDVI ~ 0.72)

    arr2 = arr1.copy()
    arr2[2, 80:120, 80:120] = 620  # R up
    arr2[3, 80:120, 80:120] = 220  # NIR down (vegetation loss, dNDVI ~ 1.2)

    tf = from_origin(500000.0, 3401024.0, 4.0, 4.0)
    t1 = tmp_path / "gf2_t1.tif"
    t2 = tmp_path / "gf2_t2.tif"
    for p, a in ((t1, arr1), (t2, arr2)):
        with rasterio.open(
            p,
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
            dst.write(a)

    gf2_spec = ModelSpec.from_yaml(GF2_VEG_YAML)
    res = run_pipeline(gf2_spec, t1, tmp_path / "gf2_out", t2_path=t2)
    assert res.manifest.detected_patches == 1
    _, _, recs = read_gpkg_features(res.gpkg_path, layer="detections")
    assert type(recs[0]["patch_id"]) is int
    assert recs[0]["patch_id"] == 1
    assert recs[0]["area_m2"] == pytest.approx(40 * 40 * 16.0, rel=0.05)
