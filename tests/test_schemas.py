"""Validation boundary tests for Pydantic v2 config and report schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from orthoweave import __version__
from orthoweave.schemas import (
    BoundingBox,
    InspectReport,
    ModelSpec,
    RasterInspectSummary,
    RunManifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CHANGE_YAML = REPO_ROOT / "configs" / "examples" / "sample_change_model.yaml"


def _base_seg_dict() -> dict:
    return {
        "name": "seg_demo",
        "task": "segmentation",
        "backend": {"type": "onnx", "weights_path": "models/seg.onnx"},
        "input": {
            "temporal_inputs": 1,
            "band_mapping": {"red": 1, "green": 2, "blue": 3},
            "input_order": ["red", "green", "blue"],
        },
        "normalization": {"strategy": "scale", "scale_factor": 10000.0},
    }


def test_load_sample_change_model_yaml() -> None:
    spec = ModelSpec.from_yaml(SAMPLE_CHANGE_YAML)
    assert spec.task == "change_detection"
    assert spec.input.temporal_inputs == 2
    assert spec.input.input_order == ["red", "green", "blue", "nir"]
    assert spec.normalization.strategy == "zscore"
    assert spec.tiling.tile_size == 512
    assert spec.tiling.overlap == 64
    assert spec.tiling.stride == 448
    assert spec.postprocess.min_area_sqm == 50.0


def test_valid_segmentation_and_spectral_index() -> None:
    seg = ModelSpec.model_validate(_base_seg_dict())
    assert seg.task == "segmentation"

    ndvi = ModelSpec.model_validate(
        {
            "name": "ndvi_index",
            "task": "spectral_index",
            "backend": {"type": "spectral_formula", "formula": "(nir - red) / (nir + red)"},
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "nir": 4},
                "input_order": ["red", "nir"],
            },
        }
    )
    assert ndvi.task == "spectral_index"
    assert ndvi.backend.type == "spectral_formula"


def test_forbid_extra_fields() -> None:
    data = _base_seg_dict()
    data["unexpected_key"] = True
    with pytest.raises(ValidationError):
        ModelSpec.model_validate(data)


def test_temporal_count_mismatch() -> None:
    seg_data = _base_seg_dict()
    seg_data["input"]["temporal_inputs"] = 2
    with pytest.raises(ValidationError, match="temporal_inputs"):
        ModelSpec.model_validate(seg_data)

    cd_data = _base_seg_dict()
    cd_data["task"] = "change_detection"
    cd_data["input"]["temporal_inputs"] = 1
    with pytest.raises(ValidationError, match="temporal_inputs"):
        ModelSpec.model_validate(cd_data)


def test_band_mapping_and_order_errors() -> None:
    zero_band = _base_seg_dict()
    zero_band["input"]["band_mapping"]["red"] = 0
    with pytest.raises(ValidationError, match=">= 1"):
        ModelSpec.model_validate(zero_band)

    unmapped = _base_seg_dict()
    unmapped["input"]["input_order"] = ["red", "nir"]
    with pytest.raises(ValidationError, match="unmapped"):
        ModelSpec.model_validate(unmapped)


def test_normalization_zscore_validation() -> None:
    zero_std = _base_seg_dict()
    zero_std["normalization"] = {
        "strategy": "zscore",
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 0.0, 1.0],
    }
    with pytest.raises(ValidationError, match="std"):
        ModelSpec.model_validate(zero_std)

    bad_len = _base_seg_dict()
    bad_len["normalization"] = {
        "strategy": "zscore",
        "mean": [0.0, 0.0],
        "std": [1.0, 1.0],
    }
    with pytest.raises(ValidationError, match="length"):
        ModelSpec.model_validate(bad_len)


def test_tiling_and_postprocess_bounds() -> None:
    bad_overlap = _base_seg_dict()
    bad_overlap["tiling"] = {"tile_size": 256, "overlap": 256}
    with pytest.raises(ValidationError, match="overlap"):
        ModelSpec.model_validate(bad_overlap)

    neg_area = _base_seg_dict()
    neg_area["postprocess"] = {"min_area_sqm": -10.0}
    with pytest.raises(ValidationError):
        ModelSpec.model_validate(neg_area)

    bad_max_area = _base_seg_dict()
    bad_max_area["postprocess"] = {"min_area_sqm": 100.0, "max_area_sqm": 50.0}
    with pytest.raises(ValidationError, match="max_area_sqm"):
        ModelSpec.model_validate(bad_max_area)


def test_run_manifest_and_inspect_report_round_trip() -> None:
    summary = RasterInspectSummary(
        path="sample.tif",
        driver="GTiff",
        crs="EPSG:32650",
        epsg=32650,
        is_geographic=False,
        width=512,
        height=512,
        band_count=4,
        dtypes=["uint16"] * 4,
        dtype="uint16",
        resolution=(10.0, 10.0),
        resolution_units="metre",
        nodata=0.0,
        nodatavals=[0.0] * 4,
        bounds=BoundingBox(minx=0, miny=0, maxx=5120, maxy=5120, crs="EPSG:32650"),
        total_pixels=512 * 512,
        valid_pixels=512 * 512,
        valid_pixel_ratio=1.0,
        empty_block_count=0,
        total_block_count=4,
        is_tiled=True,
        block_shapes=[(256, 256)] * 4,
        has_overviews=True,
        overview_levels=[2, 4],
        is_cog_like=True,
    )
    report = InspectReport(mode="single", t1=summary)
    assert report.engine_version == "0.1.0-dev" == __version__

    manifest = RunManifest(
        run_id="run-001",
        status="inspected",
        inputs=["sample.tif"],
        inspect_report=report,
    )
    raw = manifest.model_dump_json()
    restored = RunManifest.model_validate_json(raw)
    assert restored.engine_version == "0.1.0-dev"
    assert restored.inspect_report is not None
    assert restored.inspect_report.t1.epsg == 32650
