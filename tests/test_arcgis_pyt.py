"""Static Py2.7/Py3.x AST checks and real CLI subprocess tests for OrthoWeave.pyt."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import json
import shutil
import sys
import sysconfig
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyogrio.raw
import pytest
import rasterio
import shapely
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parent.parent
PYT_PATH = REPO_ROOT / "integrations" / "arcgis" / "OrthoWeave.pyt"
SAMPLE_YAML = REPO_ROOT / "configs" / "examples" / "sample_spectral_dndvi.yaml"


class _DummyFilter:
    def __init__(self) -> None:
        self.list: list[str] = []


class _DummyParameter:
    def __init__(
        self,
        displayName: str = "",
        name: str = "",
        datatype: Any = "",
        parameterType: str = "Required",
        direction: str = "Input",
    ) -> None:
        self.displayName = displayName
        self.name = name
        self.datatype = datatype
        self.parameterType = parameterType
        self.direction = direction
        self.value: Any = None
        self.filter = _DummyFilter()

    @property
    def valueAsText(self) -> str:
        if self.value is None:
            return ""
        return str(self.value)


class _DummyMessages:
    def __init__(self) -> None:
        self.info: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def addMessage(self, msg: str) -> None:
        self.info.append(str(msg))

    def addWarningMessage(self, msg: str) -> None:
        self.warnings.append(str(msg))

    def addErrorMessage(self, msg: str) -> None:
        self.errors.append(str(msg))


def _load_pyt_module(module_name: str = "orthoweave_arcgis_pyt_test") -> types.ModuleType:
    loader = importlib.machinery.SourceFileLoader(module_name, str(PYT_PATH))
    spec = importlib.util.spec_from_loader(module_name, loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_arcpy_stub(
    *,
    describe_map: dict[str, str] | None = None,
    set_output_recorder: dict[int, str] | None = None,
    fail_derived_indices: set[int] | None = None,
) -> types.SimpleNamespace:
    desc_map = describe_map or {}
    rec = set_output_recorder if set_output_recorder is not None else {}
    fail_idxs = fail_derived_indices or set()

    def _describe(val: Any) -> types.SimpleNamespace:
        key = str(val)
        if key in desc_map:
            return types.SimpleNamespace(catalogPath=desc_map[key])
        raise ValueError(f"Unknown layer: {key}")

    def _set_param(idx: int, value: str) -> None:
        if idx in fail_idxs:
            raise RuntimeError("Simulated ArcMap 10.x GPKG binding error")
        rec[idx] = value

    return types.SimpleNamespace(
        Parameter=_DummyParameter,
        Describe=_describe,
        SetParameterAsText=_set_param,
    )


def _real_orthoweave_exe() -> Path:
    for name in ("orthoweave", "orthoweave.exe"):
        found = shutil.which(name)
        if found and Path(found).is_file():
            return Path(found).resolve()

    candidates: list[Path] = []
    scripts_path = sysconfig.get_path("scripts")
    if scripts_path:
        scripts_cfg_dir = Path(scripts_path)
        candidates.extend([
            scripts_cfg_dir / "orthoweave.exe",
            scripts_cfg_dir / "orthoweave",
        ])

    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend([
        exe_dir / "Scripts" / "orthoweave.exe",
        exe_dir / "orthoweave.exe",
        exe_dir / "orthoweave",
        REPO_ROOT / ".venv" / "Scripts" / "orthoweave.exe",
        REPO_ROOT / ".venv" / "bin" / "orthoweave",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise AssertionError(f"Could not find real orthoweave executable in {candidates}")


def test_pyt_strict_py27_ast_compatibility() -> None:
    assert PYT_PATH.is_file(), f"Missing toolbox file: {PYT_PATH}"
    source = PYT_PATH.read_text(encoding="utf-8")
    for lineno, line in enumerate(source.splitlines(), start=1):
        for ch in line:
            assert ord(ch) < 128, (
                f"Non-ASCII character {ch!r} (U+{ord(ch):04X}) found in OrthoWeave.pyt "
                f"at line {lineno}: {line!r}"
            )
    assert all(ord(ch) < 128 for ch in source), "OrthoWeave.pyt must be strictly pure ASCII"
    first_lines = "\n".join(source.splitlines()[:3])
    assert "coding: utf-8" in first_lines

    tree = ast.parse(source, filename=str(PYT_PATH))

    has_future_import = any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        for node in ast.walk(tree)
    )
    assert has_future_import, "Missing `from __future__ import ...` header"

    py3_only_modules = {"pathlib", "typing", "dataclasses", "enum", "secrets"}
    py3_only_exceptions = {
        "FileNotFoundError",
        "PermissionError",
        "NotADirectoryError",
        "IsADirectoryError",
        "ModuleNotFoundError",
    }

    for node in ast.walk(tree):
        # 1. No f-strings
        assert not isinstance(node, ast.JoinedStr), f"f-string forbidden at line {node.lineno}"
        # 2. No walrus operator
        assert not isinstance(node, ast.NamedExpr), f"Walrus operator forbidden at line {node.lineno}"
        # 3. No variable type annotations
        assert not isinstance(node, ast.AnnAssign), f"AnnAssign forbidden at line {node.lineno}"
        # 4. No function argument/return annotations
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.returns is None, f"Return annotation forbidden on {node.name}"
            all_args = list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                assert arg.annotation is None, f"Arg annotation forbidden on {node.name}.{arg.arg}"
        # 5. No Py3-only stdlib imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in py3_only_modules, f"Forbidden Py3 import '{top}'"
        if isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            assert top not in py3_only_modules, f"Forbidden Py3 from-import '{top}'"
        # 6. No Py3-only exception names
        if isinstance(node, ast.Name) and node.id in py3_only_exceptions:
            raise AssertionError(f"Forbidden Py3-only exception '{node.id}' at line {node.lineno}")
        # 7. No subprocess.run, no shutil.which, no open(..., encoding=...), no os.makedirs(..., exist_ok=...)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "run"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                ):
                    raise AssertionError(f"subprocess.run forbidden at line {node.lineno}")
                if (
                    node.func.attr == "which"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "shutil"
                ):
                    raise AssertionError(f"shutil.which forbidden at line {node.lineno}")
                if (
                    node.func.attr == "makedirs"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                ):
                    kw_names = [kw.arg for kw in node.keywords]
                    assert "exist_ok" not in kw_names, f"makedirs(exist_ok=...) forbidden at line {node.lineno}"
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                kw_names = [kw.arg for kw in node.keywords]
                assert "encoding" not in kw_names, (
                    f"Built-in open(..., encoding=...) forbidden at line {node.lineno}; use io.open"
                )


def test_pyt_toolbox_structure_and_params() -> None:
    mod = _load_pyt_module("orthoweave_pyt_struct")
    mod.arcpy = _make_arcpy_stub()

    tb = mod.Toolbox()
    assert len(tb.tools) == 5
    expected_names = {
        "DoctorTool",
        "InspectTool",
        "RunTool",
        "EvalTool",
        "LaunchWorkbenchTool",
    }
    assert {cls.__name__ for cls in tb.tools} == expected_names

    expected_labels = [
        "01 Environment Doctor",
        "02 Inspect Imagery",
        "03 Run Inference & Weaving",
        "04 Evaluate QA Report",
        "05 Launch Offline Workbench",
    ]
    assert [cls().label for cls in tb.tools] == expected_labels

    for tool_cls in tb.tools:
        tool = tool_cls()
        assert tool.label
        assert all(ord(ch) < 128 for ch in tool.label)
        assert tool.isLicensed() is True
        params = tool.getParameterInfo()
        assert isinstance(params, list) and len(params) >= 1
        for p in params:
            assert p.name
            assert p.displayName
            assert all(ord(ch) < 128 for ch in p.displayName)
            assert p.direction in ("Input", "Output")


def test_pyt_exe_discovery_and_path_sanitization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_pyt_module("orthoweave_pyt_paths")

    # Prepare local files & fake remembered config dir
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("ORTHOWEAVE_EXE", raising=False)

    exe_a = tmp_path / "exe_a" / "orthoweave.exe"
    exe_b = tmp_path / "exe_b" / "orthoweave.exe"
    exe_a.parent.mkdir()
    exe_b.parent.mkdir()
    exe_a.write_bytes(b"a")
    exe_b.write_bytes(b"b")

    # Explicit overrides everything
    assert mod.resolve_orthoweave_exe(str(exe_a)) == str(exe_a.resolve())

    # Remembering persists JSON
    mod.save_remembered_exe(str(exe_b))
    cfg = fake_home / ".orthoweave" / "arcgis_bridge.json"
    assert cfg.is_file()
    assert json.loads(cfg.read_text(encoding="utf-8"))["orthoweave_exe"] == str(exe_b.resolve())
    assert mod.load_remembered_exe() == str(exe_b.resolve())

    # Env override takes precedence over relative .venv
    monkeypatch.setenv("ORTHOWEAVE_EXE", str(exe_a))
    assert mod.resolve_orthoweave_exe(None) == str(exe_a.resolve())

    # Layer path sanitization & blocking remote / in-memory URIs
    tif_file = tmp_path / "scene.tif"
    tif_file.write_bytes(b"tif")
    gpkg_file = tmp_path / "result.gpkg"
    gpkg_file.write_bytes(b"gpkg")

    mod.arcpy = _make_arcpy_stub(
        describe_map={
            "Layer_T1": str(tif_file),
            "Layer_GPKG": f"{gpkg_file}\\main.detections",
            "Layer_Web": "https://example.com/arcgis/rest/services/demo/MapServer",
            "Layer_Mem": r"in_memory\temp_fc",
        }
    )

    assert mod.resolve_input_path("Layer_T1") == str(tif_file.resolve())
    assert mod.resolve_input_path("Layer_GPKG") == str(gpkg_file.resolve())
    assert mod.resolve_input_path(f"{gpkg_file}|layername=detections") == str(gpkg_file.resolve())

    for bad in (
        "Layer_Web",
        "http://example.com/data.tif",
        "https://example.com/data.tif",
        "Layer_Mem",
        r"in_memory\scratch",
        "memory/temp_out",
    ):
        with pytest.raises(ValueError, match="Only local disk files"):
            mod.resolve_input_path(bad)


def test_pyt_real_cli_bridge_e2e(
    aligned_utm_pair: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    t1, t2 = aligned_utm_pair
    real_exe = _real_orthoweave_exe()
    derived: dict[int, str] = {}

    mod = _load_pyt_module("orthoweave_pyt_e2e")
    # Simulate ArcMap 10.x refusing to bind derived GPKG (index 8) while succeeding on prob_map (index 7).
    mod.arcpy = _make_arcpy_stub(
        set_output_recorder=derived,
        fail_derived_indices={8},
    )

    # 1. DoctorTool
    doc_tool = mod.DoctorTool()
    doc_params = doc_tool.getParameterInfo()
    doc_params[0].value = str(real_exe)
    doc_msgs = _DummyMessages()
    doc_tool.execute(doc_params, doc_msgs)
    assert any("[HEALTHY]" in m for m in doc_msgs.info)
    assert any("PROJ Net Enabled : False" in m for m in doc_msgs.info)

    # 2. InspectTool
    ins_tool = mod.InspectTool()
    ins_params = ins_tool.getParameterInfo()
    ins_params[0].value = str(t1)
    ins_params[1].value = str(t2)
    ins_params[2].value = str(real_exe)
    ins_msgs = _DummyMessages()
    ins_tool.execute(ins_params, ins_msgs)
    assert any("PAIR COMPARISON" in m for m in ins_msgs.info)
    assert any("Overlap Ratios" in m for m in ins_msgs.info)

    # 3. RunTool (with graceful derived GPKG fallback warning)
    run_out = tmp_path / "pyt_run_out"
    run_tool = mod.RunTool()
    run_params = run_tool.getParameterInfo()
    run_params[0].value = str(SAMPLE_YAML)
    run_params[1].value = str(t1)
    run_params[2].value = str(t2)
    run_params[5].value = str(run_out)
    run_params[6].value = str(real_exe)
    run_msgs = _DummyMessages()
    run_tool.execute(run_params, run_msgs)

    assert (run_out / "prob_map.tif").is_file()
    assert (run_out / "result.gpkg").is_file()
    assert (run_out / "run_manifest.json").is_file()
    assert derived[7] == str((run_out / "prob_map.tif").resolve())
    assert any("Manifest summary:" in m for m in run_msgs.info)
    assert any("out_result_gpkg" in w for w in run_msgs.warnings)

    # 4. EvalTool
    with rasterio.open(t1) as src:
        tf = src.transform
        crs = src.crs.to_string()
    x0, y0 = tf @ (200, 200)
    x1, y1 = tf @ (264, 264)
    gt_gpkg = tmp_path / "gt.gpkg"
    pyogrio.raw.write(
        gt_gpkg,
        shapely.to_wkb(np.array([box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))], dtype=object)),
        [np.array([1], dtype=np.int64)],
        ["id"],
        layer="gt",
        driver="GPKG",
        geometry_type="MultiPolygon",
        crs=crs,
        promote_to_multi=True,
    )

    eval_out = tmp_path / "pyt_eval_out"
    eval_derived: dict[int, str] = {}
    mod.arcpy = _make_arcpy_stub(set_output_recorder=eval_derived)
    eval_tool = mod.EvalTool()
    eval_params = eval_tool.getParameterInfo()
    eval_params[0].value = str(run_out / "result.gpkg")
    eval_params[1].value = str(gt_gpkg)
    eval_params[2].value = str(t1)
    eval_params[3].value = str(t2)
    eval_params[4].value = str(eval_out)
    eval_params[5].value = 4
    eval_params[6].value = 0.5
    eval_params[7].value = str(real_exe)
    eval_msgs = _DummyMessages()
    eval_tool.execute(eval_params, eval_msgs)

    assert (eval_out / "qa_metrics.json").is_file()
    assert (eval_out / "qa_report.html").is_file()
    assert eval_derived[8] == str((eval_out / "qa_report.html").resolve())
    assert any("QA Summary:" in m for m in eval_msgs.info)
