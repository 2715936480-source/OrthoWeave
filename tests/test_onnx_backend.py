"""Real ONNX Runtime end-to-end tests using programmatically built .onnx graphs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import rasterio
import shapely
from onnx import TensorProto, helper, numpy_helper
from rasterio.transform import from_origin
from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.io.exporter import compute_sha256, read_gpkg_features
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec, RunManifest

runner = CliRunner()


def _save_onnx(graph: onnx.GraphProto, out_path: Path) -> Path:
    model = helper.make_model(
        graph,
        producer_name="orthoweave-test",
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def _build_single_seg_sigmoid_onnx(out_path: Path) -> Path:
    """Single-temporal NCHW -> logits (B,1,H,W) using band 0: logit = 8 * (x[:,0:1] - 0.5)."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 4, None, None])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 1, None, None])

    starts = numpy_helper.from_array(np.array([0], dtype=np.int64), name="starts")
    ends = numpy_helper.from_array(np.array([1], dtype=np.int64), name="ends")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")
    half = numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="half")
    gain = numpy_helper.from_array(np.array(8.0, dtype=np.float32), name="gain")

    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends", "axes"], ["ch0"]),
        helper.make_node("Sub", ["ch0", "half"], ["centered"]),
        helper.make_node("Mul", ["centered", "gain"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_seg_logits",
        [x],
        [y],
        initializer=[starts, ends, axes, half, gain],
    )
    return _save_onnx(graph, out_path)


def _build_dual_input_nhwc_softmax_onnx(out_path: Path) -> Path:
    """Bi-temporal NHWC dual_input (t1, t2) -> 2-class logits (B,H,W,2)."""
    t1 = helper.make_tensor_value_info("t1", TensorProto.FLOAT, [None, None, None, 4])
    t2 = helper.make_tensor_value_info("t2", TensorProto.FLOAT, [None, None, None, 4])
    y = helper.make_tensor_value_info("class_logits", TensorProto.FLOAT, [None, None, None, 2])

    axes_last = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes_last")
    scale_bg = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="scale_bg")
    bias_fg = numpy_helper.from_array(np.array(-2.0, dtype=np.float32), name="bias_fg")
    gain_fg = numpy_helper.from_array(np.array(4.0, dtype=np.float32), name="gain_fg")

    nodes = [
        helper.make_node("Sub", ["t2", "t1"], ["diff"]),
        helper.make_node("Abs", ["diff"], ["adiff"]),
        helper.make_node("ReduceMean", ["adiff"], ["score"], axes=[-1], keepdims=1),
        helper.make_node("Mul", ["score", "scale_bg"], ["bg_logit"]),
        helper.make_node("Mul", ["score", "gain_fg"], ["fg_scaled"]),
        helper.make_node("Add", ["fg_scaled", "bias_fg"], ["fg_logit"]),
        helper.make_node("Concat", ["bg_logit", "fg_logit"], ["class_logits"], axis=-1),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_dual_nhwc_cd",
        [t1, t2],
        [y],
        initializer=[axes_last, scale_bg, bias_fg, gain_fg],
    )
    return _save_onnx(graph, out_path)


def _build_concat_nchw_prob_onnx(out_path: Path) -> Path:
    """Bi-temporal NCHW concat (B,8,H,W) -> direct probability map (B,1,H,W) in [0,1]."""
    x = helper.make_tensor_value_info("t1_t2_concat", TensorProto.FLOAT, [None, 8, None, None])
    y = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [None, 1, None, None])

    s0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="s0")
    e0 = numpy_helper.from_array(np.array([4], dtype=np.int64), name="e0")
    s1 = numpy_helper.from_array(np.array([4], dtype=np.int64), name="s1")
    e1 = numpy_helper.from_array(np.array([8], dtype=np.int64), name="e1")
    ax = numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax")
    c_min = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="c_min")
    c_max = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="c_max")

    nodes = [
        helper.make_node("Slice", ["t1_t2_concat", "s0", "e0", "ax"], ["x1"]),
        helper.make_node("Slice", ["t1_t2_concat", "s1", "e1", "ax"], ["x2"]),
        helper.make_node("Sub", ["x2", "x1"], ["diff"]),
        helper.make_node("Abs", ["diff"], ["adiff"]),
        helper.make_node("ReduceMean", ["adiff"], ["score"], axes=[1], keepdims=1),
        helper.make_node("Clip", ["score", "c_min", "c_max"], ["prob"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_concat_nchw_cd",
        [x],
        [y],
        initializer=[s0, e0, s1, e1, ax, c_min, c_max],
    )
    return _save_onnx(graph, out_path)


def _write_raster(path: Path, data: np.ndarray) -> Path:
    _, h, w = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=data.shape[0],
        dtype=data.dtype,
        crs="EPSG:32650",
        transform=from_origin(500000.0, 3402560.0, 10.0, 10.0),
        nodata=0,
        tiled=True,
        blockxsize=128,
        blockysize=128,
        compress="deflate",
    ) as dst:
        dst.write(data)
    return path


def test_onnx_single_seg_sigmoid_and_scale_clip(tmp_path: Path) -> None:
    model_path = _build_single_seg_sigmoid_onnx(tmp_path / "seg.onnx")
    arr = np.full((4, 320, 320), 1000, dtype=np.uint16)
    arr[0, 60:120, 70:130] = 9000
    t1 = _write_raster(tmp_path / "t1.tif", arr)

    spec = ModelSpec.model_validate(
        {
            "name": "tiny_onnx_seg",
            "task": "segmentation",
            "backend": {
                "type": "onnx",
                "weights_path": str(model_path),
                "input_layout": "NCHW",
                "output_activation": "sigmoid",
            },
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "normalization": {
                "strategy": "scale_clip",
                "scale_factor": 10000.0,
                "clip_range": [0.0, 1.0],
            },
            "tiling": {"tile_size": 128, "overlap": 32, "blend_mode": "hann", "batch_size": 2},
            "postprocess": {"threshold": 0.5, "min_area_m2": 500.0},
        }
    )

    res = run_pipeline(spec, t1, tmp_path / "out_seg")
    assert res.manifest.model_weights_sha256 == compute_sha256(model_path)
    assert res.manifest.execution_provider == "CPUExecutionProvider"

    with rasterio.open(res.prob_map_path) as dst:
        prob = dst.read(1)
        assert dst.profile.get("tiled") is True
        assert len(dst.overviews(1)) >= 1
    # Check exact analytical sigmoid(8 * (0.9 - 0.5)) and sigmoid(8 * (0.1 - 0.5)).
    expected_fg = 1.0 / (1.0 + np.exp(-8.0 * (0.9 - 0.5)))
    expected_bg = 1.0 / (1.0 + np.exp(-8.0 * (0.1 - 0.5)))
    assert abs(float(prob[90, 100]) - expected_fg) < 1e-4
    assert abs(float(prob[10, 10]) - expected_bg) < 1e-4

    _, geoms, records = read_gpkg_features(res.gpkg_path, layer="detections")
    assert len(geoms) == 1
    assert shapely.is_valid(geoms[0])
    assert type(records[0]["patch_id"]) is int
    assert records[0]["patch_id"] == 1


def test_onnx_dual_input_nhwc_softmax_via_cli(tmp_path: Path) -> None:
    model_path = _build_dual_input_nhwc_softmax_onnx(tmp_path / "cd_dual.onnx")
    arr1 = np.full((4, 256, 256), 1000, dtype=np.uint16)
    arr2 = arr1.copy()
    arr2[:, 80:140, 80:140] = 3500
    t1 = _write_raster(tmp_path / "t1.tif", arr1)
    t2 = _write_raster(tmp_path / "t2.tif", arr2)

    yaml_path = tmp_path / "dual_nhwc.yaml"
    yaml_path.write_text(
        f"""
schema_version: "0.1"
name: "tiny_onnx_dual_nhwc"
task: "change_detection"
backend:
  type: "onnx"
  weights_path: "{model_path.name}"
  device: "cpu"
  input_layout: "NHWC"
  temporal_mode: "dual_input"
  output_activation: "softmax"
  foreground_class: 1
input:
  temporal_inputs: 2
  band_mapping: {{red: 1, green: 2, blue: 3, nir: 4}}
  input_order: [red, green, blue, nir]
normalization:
  strategy: "custom_mean_std"
  scale_factor: 1000.0
  mean: [1.0, 1.0, 1.0, 1.0]
  std: [1.0, 1.0, 1.0, 1.0]
tiling:
  tile_size: 128
  overlap: 32
  blend_mode: "hann"
  batch_size: 2
postprocess:
  threshold: 0.5
  min_area_m2: 500.0
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_dual"
    cli_res = runner.invoke(
        app,
        ["run", "--model", str(yaml_path), "--t1", str(t1), "--t2", str(t2), "--out", str(out_dir)],
    )
    assert cli_res.exit_code == 0, cli_res.output

    manifest = RunManifest.model_validate_json((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest.model_weights_sha256 == compute_sha256(model_path)
    assert manifest.execution_provider == "CPUExecutionProvider"
    assert manifest.detected_patches == 1

    _, _, records = read_gpkg_features(out_dir / "result.gpkg", layer="detections")
    assert type(records[0]["patch_id"]) is int
    assert records[0]["patch_id"] == 1


def test_onnx_concat_nchw_direct_prob_and_percentile(tmp_path: Path) -> None:
    model_path = _build_concat_nchw_prob_onnx(tmp_path / "cd_concat.onnx")
    arr1 = np.full((4, 256, 256), 1000, dtype=np.uint16)
    arr1[:, 0:10, 0:10] = 500
    arr2 = arr1.copy()
    arr2[:, 100:150, 100:150] = 3000
    t1 = _write_raster(tmp_path / "t1.tif", arr1)
    t2 = _write_raster(tmp_path / "t2.tif", arr2)

    spec = ModelSpec.model_validate(
        {
            "name": "tiny_onnx_concat",
            "task": "change_detection",
            "backend": {
                "type": "onnx",
                "weights_path": str(model_path),
                "input_layout": "NCHW",
                "temporal_mode": "concat",
                "output_activation": "none",
            },
            "input": {
                "temporal_inputs": 2,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "normalization": {"strategy": "percentile", "clip_percentiles": [1.0, 99.0]},
            "tiling": {"tile_size": 128, "overlap": 32, "blend_mode": "hann", "batch_size": 1},
            "postprocess": {"threshold": 0.5, "min_area_m2": 500.0},
        }
    )

    res = run_pipeline(spec, t1, tmp_path / "out_concat", t2_path=t2)
    assert res.manifest.model_weights_sha256 == compute_sha256(model_path)
    assert res.manifest.execution_provider == "CPUExecutionProvider"
    assert res.manifest.detected_patches == 1
