"""End-to-end tests for pluggable local Python hook backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.io.exporter import compute_sha256, read_gpkg_features
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec, RunManifest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_HOOK_YAML = REPO_ROOT / "configs" / "examples" / "sample_python_hook.yaml"
SAMPLE_HOOK_PY = REPO_ROOT / "configs" / "examples" / "sample_hook_adapter.py"

runner = CliRunner()


def _make_change_pair(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr1 = np.full((4, 256, 256), 1000, dtype=np.uint16)
    arr2 = arr1.copy()
    arr2[:, 64:128, 64:128] = 3500
    tf = from_origin(500000.0, 3402560.0, 10.0, 10.0)
    t1 = out_dir / "t1.tif"
    t2 = out_dir / "t2.tif"
    for p, a in ((t1, arr1), (t2, arr2)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=256,
            width=256,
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
    return t1, t2


def test_sample_python_hook_yaml_cli_e2e(tmp_path: Path) -> None:
    t1, t2 = _make_change_pair(tmp_path / "inputs")
    out_dir = tmp_path / "outputs"

    cli_res = runner.invoke(
        app,
        [
            "run",
            "--model",
            str(SAMPLE_HOOK_YAML),
            "--t1",
            str(t1),
            "--t2",
            str(t2),
            "--out",
            str(out_dir),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output

    manifest = RunManifest.model_validate_json(
        (out_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.execution_provider == "PythonHook"
    assert manifest.model_weights_sha256 == compute_sha256(SAMPLE_HOOK_PY)
    assert manifest.detected_patches == 1

    _, _, records = read_gpkg_features(out_dir / "result.gpkg", layer="detections")
    assert type(records[0]["patch_id"]) is int
    assert records[0]["patch_id"] == 1


def test_class_subclass_python_hook(tmp_path: Path) -> None:
    t1, _ = _make_change_pair(tmp_path / "inputs")
    hook_file = tmp_path / "my_class_hook.py"
    hook_file.write_text(
        """
import numpy as np
from orthoweave.backends.base import BaseBackend, TileBatch

class CustomClassBackend(BaseBackend):
    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        return np.full((batch.t1.shape[0], batch.t1.shape[2], batch.t1.shape[3]), 0.85, dtype=np.float32)
""",
        encoding="utf-8",
    )

    spec = ModelSpec.model_validate(
        {
            "name": "class_hook_test",
            "task": "segmentation",
            "backend": {
                "type": "python_hook",
                "entrypoint": f"{hook_file}:CustomClassBackend",
            },
            "input": {
                "temporal_inputs": 1,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "tiling": {"tile_size": 128, "overlap": 32, "blend_mode": "hann"},
            "postprocess": {"threshold": 0.5, "min_area_m2": 500.0},
        }
    )

    res = run_pipeline(spec, t1, tmp_path / "out_cls")
    assert res.manifest.execution_provider == "PythonHook"
    assert res.manifest.model_weights_sha256 == compute_sha256(hook_file)
    assert res.manifest.detected_patches == 1
