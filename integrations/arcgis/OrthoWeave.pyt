# -*- coding: utf-8 -*-
"""OrthoWeave ArcGIS-compatible Python Toolbox (Python 2.7 & 3.x dual compatible).

Independent open-source subprocess bridge for calling the offline OrthoWeave CLI
from ArcMap 10.x (Python 2.7) and ArcGIS Pro (Python 3.x) without any DLL,
GDAL, PROJ, or Python dependency conflicts.

ArcGIS, ArcMap, and ArcGIS Pro are registered trademarks of Esri.
OrthoWeave is an independent open-source project and is not affiliated with
or endorsed by Esri.
"""

from __future__ import absolute_import, division, print_function, unicode_literals

import io
import json
import os
import re
import subprocess
import sys

try:
    import arcpy
except ImportError:
    arcpy = None

try:
    _TEXT_TYPE = unicode  # pylint: disable=undefined-variable
    _STR_TYPES = (basestring,)  # pylint: disable=undefined-variable
except NameError:
    _TEXT_TYPE = str
    _STR_TYPES = (str,)

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

_BRIDGE_VERSION = "0.2.0"
_ENV_OVERRIDE_KEY = "ORTHOWEAVE_EXE"
_REMOTE_PREFIXES = (
    "http://",
    "https://",
    "ftp://",
    "ftps://",
    "s3://",
    "gs://",
    "az://",
    "/vsicurl/",
    "/vsis3/",
    "/vsigs/",
)
_MEMORY_PREFIXES = (
    "in_memory\\",
    "in_memory/",
    "memory\\",
    "memory/",
)
_GPKG_SUFFIX_RE = re.compile(r"^(.*\.gpkg)[\\/].+$", re.IGNORECASE)
_HOSTILE_ENV_KEYS = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PROJ_LIB",
    "PROJ_DATA",
    "GDAL_DATA",
    "GDAL_DRIVER_PATH",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
)


def _to_text(value):
    """Decode bytes or stringify any value safely into unicode text."""
    if value is None:
        return ""
    if isinstance(value, _TEXT_TYPE):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    try:
        return _TEXT_TYPE(value)
    except Exception:
        return _TEXT_TYPE(repr(value))


def _native_env_str(value):
    """Convert env keys/values to native str (bytes on Py2, unicode on Py3)."""
    if sys.version_info[0] < 3:
        if isinstance(value, _TEXT_TYPE):
            encoding = sys.getfilesystemencoding() or "mbcs"
            return value.encode(encoding, "replace")
        return bytes(value)
    return _to_text(value)


def _ensure_dir(path):
    """Py2.7/Py3 compatible recursive directory creator without exist_ok."""
    if path and not os.path.isdir(path):
        try:
            os.makedirs(path)
        except OSError:
            if not os.path.isdir(path):
                raise


def _bridge_config_path():
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or os.path.expanduser("~")
    return os.path.join(home, ".orthoweave", "arcgis_bridge.json")


def load_remembered_exe():
    """Read previously validated orthoweave executable path from user config."""
    cfg_path = _bridge_config_path()
    if not os.path.isfile(cfg_path):
        return None
    try:
        fh = io.open(cfg_path, "r", encoding="utf-8")
        try:
            data = json.load(fh)
        finally:
            fh.close()
        if isinstance(data, dict):
            candidate = _to_text(data.get("orthoweave_exe", "")).strip()
            if candidate and os.path.isfile(candidate):
                return os.path.abspath(candidate)
    except Exception:
        return None
    return None


def save_remembered_exe(exe_path):
    """Persist validated orthoweave executable path for future ArcGIS sessions."""
    if not exe_path:
        return
    abs_path = os.path.abspath(_to_text(exe_path).strip())
    if not os.path.isfile(abs_path):
        return
    cfg_path = _bridge_config_path()
    try:
        _ensure_dir(os.path.dirname(cfg_path))
        payload = json.dumps(
            {"orthoweave_exe": abs_path, "bridge_version": _BRIDGE_VERSION},
            indent=2,
            ensure_ascii=False,
        )
        fh = io.open(cfg_path, "w", encoding="utf-8")
        try:
            fh.write(_to_text(payload))
        finally:
            fh.close()
    except Exception:
        pass


def _which_executable(names):
    """Py2.7/Py3 compatible PATH executable lookup (no shutil.which dependency)."""
    path_env = os.environ.get("PATH", "")
    if not path_env:
        return None
    for directory in path_env.split(os.pathsep):
        directory = directory.strip().strip('"')
        if not directory:
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return os.path.abspath(candidate)
    return None


def _pyt_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except Exception:
        return os.path.abspath(os.getcwd())


def _candidate_venv_exes(base_dir):
    rel_paths = (
        os.path.join(".venv", "Scripts", "orthoweave.exe"),
        os.path.join(".venv", "bin", "orthoweave"),
    )
    candidates = []
    cur = os.path.abspath(base_dir)
    for _ in range(3):
        for rel in rel_paths:
            candidates.append(os.path.join(cur, rel))
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return candidates


def resolve_orthoweave_exe(explicit_path=None):
    """Locate orthoweave executable following the documented precedence chain.

    Precedence:
      1. Explicit tool parameter `explicit_path`
      2. Environment variable `ORTHOWEAVE_EXE`
      3. Sibling or ancestor `.venv\\Scripts\\orthoweave.exe` (offline bundle / repo)
      4. Remembered path from `%USERPROFILE%\\.orthoweave\\arcgis_bridge.json`
      5. System PATH (`orthoweave.exe` / `orthoweave`)
    """
    # 1. Explicit tool parameter
    if explicit_path is not None:
        exp = _to_text(explicit_path).strip().strip('"')
        if exp:
            if not os.path.isfile(exp):
                raise ValueError(
                    "Specified orthoweave executable not found: {0}".format(exp)
                )
            return os.path.abspath(exp)

    # 2. Environment variable override
    env_exe = _to_text(os.environ.get(_ENV_OVERRIDE_KEY, "")).strip().strip('"')
    if env_exe and os.path.isfile(env_exe):
        return os.path.abspath(env_exe)

    # 3. Relative .venv next to .pyt or up to two parent directories
    for cand in _candidate_venv_exes(_pyt_dir()):
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    # 4. Remembered executable from prior successful run
    remembered = load_remembered_exe()
    if remembered:
        return remembered

    # 5. System PATH lookup
    names = ("orthoweave.exe", "orthoweave") if os.name == "nt" else ("orthoweave",)
    found = _which_executable(names)
    if found:
        return found

    raise RuntimeError(
        "Unable to locate orthoweave executable. "
        "Please pass the full path to .venv\\Scripts\\orthoweave.exe in the "
        "'OrthoWeave Executable' parameter, set ORTHOWEAVE_EXE, or place this .pyt "
        "inside the OrthoWeave offline bundle folder."
    )


def _strip_subdataset_suffix(path_text):
    """Strip GDAL `|layername=` and ArcGIS `.gpkg\\main.layer` suffixes."""
    cleaned = _to_text(path_text).strip().strip('"')
    if "|" in cleaned:
        cleaned = cleaned.split("|", 1)[0].strip()
    match = _GPKG_SUFFIX_RE.match(cleaned)
    if match:
        cleaned = match.group(1)
    return cleaned


def resolve_input_path(raw_value, label="input", must_exist=True):
    """Convert an ArcGIS layer/path parameter into a validated local disk path."""
    if raw_value is None:
        return None
    text = _to_text(raw_value).strip()
    if not text:
        return None

    candidate = text
    # Resolve loaded ArcMap / ArcGIS Pro layer names to catalogPath when arcpy is available.
    if arcpy is not None and hasattr(arcpy, "Describe"):
        try:
            desc = arcpy.Describe(raw_value)
            cat_path = getattr(desc, "catalogPath", None)
            if cat_path:
                candidate = _to_text(cat_path).strip()
        except Exception:
            candidate = text

    candidate = _strip_subdataset_suffix(candidate)
    lowered = candidate.lower()

    for prefix in _REMOTE_PREFIXES:
        if lowered.startswith(prefix):
            raise ValueError(
                "Only local disk files are supported for {0}; "
                "online/remote URI is not allowed: {1}".format(label, candidate)
            )

    for prefix in _MEMORY_PREFIXES:
        if lowered.startswith(prefix):
            raise ValueError(
                "Only local disk files are supported for {0}; "
                "in-memory layer is not allowed: {1}".format(label, candidate)
            )

    abs_path = os.path.abspath(candidate)
    if must_exist and not os.path.exists(abs_path):
        raise ValueError("Local {0} path does not exist: {1}".format(label, abs_path))
    return abs_path


def _param_text(param):
    if param is None:
        return ""
    if hasattr(param, "valueAsText"):
        val = param.valueAsText
        if val is not None:
            return _to_text(val).strip()
    val = getattr(param, "value", None)
    return _to_text(val).strip() if val is not None else ""


def _build_clean_env():
    """Isolate subprocess env from ArcMap/Pro host Python, GDAL, and PROJ variables."""
    env = {}
    for key, val in os.environ.items():
        if _to_text(key).upper() in _HOSTILE_ENV_KEYS:
            continue
        env[_native_env_str(key)] = _native_env_str(val)
    env[_native_env_str("PYTHONUTF8")] = _native_env_str("1")
    env[_native_env_str("PYTHONIOENCODING")] = _native_env_str("utf-8")
    env[_native_env_str("PYTHONUNBUFFERED")] = _native_env_str("1")
    env[_native_env_str("NO_COLOR")] = _native_env_str("1")
    return env


def _creation_flags(detached=False):
    if os.name != "nt":
        return 0
    flags = CREATE_NO_WINDOW
    if detached:
        flags = flags | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    return flags


def run_cli_command(exe_path, args, messages=None):
    """Execute orthoweave CLI via subprocess.Popen and stream UTF-8 logs live."""
    cmd = [_native_env_str(exe_path)] + [_native_env_str(a) for a in args]
    env = _build_clean_env()
    flags = _creation_flags(detached=False)

    if messages is not None:
        messages.addMessage("[OrthoWeave] Executing: {0}".format(" ".join([exe_path] + list(args))))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=flags,
        bufsize=-1,
    )

    lines = []
    try:
        if proc.stdout is not None:
            for raw_line in iter(proc.stdout.readline, b""):
                text_line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                lines.append(text_line)
                if messages is not None:
                    messages.addMessage(text_line)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()

    exit_code = proc.wait()
    if exit_code != 0:
        err_msg = "OrthoWeave CLI exited with code {0}.".format(exit_code)
        if messages is not None:
            messages.addErrorMessage(err_msg)
        raise RuntimeError(err_msg)

    return exit_code, lines


def launch_ui_background(exe_path, host="127.0.0.1", port=8765, open_browser=True):
    """Launch `orthoweave ui` as a non-blocking detached background process."""
    args = ["ui", "--host", _to_text(host), "--port", _to_text(int(port))]
    if not open_browser:
        args.append("--no-browser")
    cmd = [_native_env_str(exe_path)] + [_native_env_str(a) for a in args]
    env = _build_clean_env()
    flags = _creation_flags(detached=True)

    devnull = io.open(os.devnull, "wb")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=devnull,
            stdout=devnull,
            stderr=devnull,
            env=env,
            creationflags=flags,
            close_fds=False if os.name == "nt" else True,
        )
    finally:
        devnull.close()
    return proc.pid


def _read_json_file(path):
    if not os.path.isfile(path):
        return None
    fh = io.open(path, "r", encoding="utf-8")
    try:
        return json.load(fh)
    finally:
        fh.close()


def _safe_set_derived_output(index, value, label, messages):
    """Assign derived GP output safely without failing on ArcMap GPKG quirks."""
    if arcpy is None or not hasattr(arcpy, "SetParameterAsText"):
        return
    try:
        arcpy.SetParameterAsText(index, value)
    except Exception as exc:
        if messages is not None:
            messages.addWarningMessage(
                "[OrthoWeave] Could not bind derived output '{0}' to ArcGIS map "
                "automatically ({1}). Output file is saved at: {2}".format(
                    label, _to_text(exc), value
                )
            )


def _make_exe_parameter(name="orthoweave_exe"):
    return arcpy.Parameter(
        displayName="OrthoWeave Executable (optional orthoweave.exe path)",
        name=name,
        datatype="DEFile",
        parameterType="Optional",
        direction="Input",
    )


def _remember_if_explicit(explicit_exe, resolved_exe):
    if explicit_exe and _to_text(explicit_exe).strip():
        save_remembered_exe(resolved_exe)


class Toolbox(object):
    """ArcGIS Python Toolbox entry point exposing 5 OrthoWeave GP tools."""

    def __init__(self):
        self.label = "OrthoWeave Offline Engine"
        self.alias = "orthoweave"
        self.tools = [
            DoctorTool,
            InspectTool,
            RunTool,
            EvalTool,
            LaunchWorkbenchTool,
        ]


class DoctorTool(object):
    """01 Environment Doctor."""

    def __init__(self):
        self.label = "01 Environment Doctor"
        self.description = (
            "Verify external OrthoWeave Python environment, GDAL/PROJ/GEOS/ORT versions, "
            "PROJ offline network lock, and run a 64x64 end-to-end smoke test."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        return [_make_exe_parameter()]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        return

    def execute(self, parameters, messages):
        explicit_exe = _param_text(parameters[0]) if parameters else ""
        exe_path = resolve_orthoweave_exe(explicit_exe or None)
        messages.addMessage("[OrthoWeave] Using executable: {0}".format(exe_path))
        run_cli_command(exe_path, ["doctor"], messages=messages)
        _remember_if_explicit(explicit_exe, exe_path)


class InspectTool(object):
    """02 Inspect Imagery."""

    def __init__(self):
        self.label = "02 Inspect Imagery"
        self.description = (
            "Stream-inspect single or bi-temporal GeoTIFF rasters (CRS, resolution, "
            "valid pixel ratio, overlap, and tiered alerts)."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_t1 = arcpy.Parameter(
            displayName="T1 Primary Raster (GeoTIFF)",
            name="t1_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Required",
            direction="Input",
        )
        p_t2 = arcpy.Parameter(
            displayName="T2 Secondary Raster (optional GeoTIFF)",
            name="t2_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Optional",
            direction="Input",
        )
        p_exe = _make_exe_parameter()
        return [p_t1, p_t2, p_exe]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        return

    def execute(self, parameters, messages):
        t1_path = resolve_input_path(_param_text(parameters[0]), label="T1 raster", must_exist=True)
        t2_raw = _param_text(parameters[1])
        t2_path = resolve_input_path(t2_raw, label="T2 raster", must_exist=True) if t2_raw else None
        explicit_exe = _param_text(parameters[2])

        exe_path = resolve_orthoweave_exe(explicit_exe or None)
        args = ["inspect", t1_path]
        if t2_path:
            args.extend(["--t2", t2_path])

        run_cli_command(exe_path, args, messages=messages)
        _remember_if_explicit(explicit_exe, exe_path)


class RunTool(object):
    """03 Run Inference & Weaving."""

    def __init__(self):
        self.label = "03 Run Inference & Weaving"
        self.description = (
            "Execute offline streaming alignment, model inference, Hann-window memmap "
            "weaving, UTM area filtering, and GPKG/COG/Manifest export."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_model = arcpy.Parameter(
            displayName="Model Config YAML (model.yaml)",
            name="model_yaml",
            datatype="DEFile",
            parameterType="Required",
            direction="Input",
        )
        p_model.filter.list = ["yaml", "yml"]

        p_t1 = arcpy.Parameter(
            displayName="T1 Primary Raster (GeoTIFF)",
            name="t1_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Required",
            direction="Input",
        )
        p_t2 = arcpy.Parameter(
            displayName="T2 Secondary Raster (optional bi-temporal GeoTIFF)",
            name="t2_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Optional",
            direction="Input",
        )
        p_mask1 = arcpy.Parameter(
            displayName="T1 Cloud Mask (optional, e.g. Sentinel-2 20m SCL)",
            name="mask1_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Optional",
            direction="Input",
        )
        p_mask2 = arcpy.Parameter(
            displayName="T2 Cloud Mask (optional, e.g. Sentinel-2 20m SCL)",
            name="mask2_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Optional",
            direction="Input",
        )
        p_out = arcpy.Parameter(
            displayName="Output Folder",
            name="out_dir",
            datatype="DEFolder",
            parameterType="Required",
            direction="Input",
        )
        p_exe = _make_exe_parameter()

        p_prob_out = arcpy.Parameter(
            displayName="Output Probability Map (prob_map.tif)",
            name="out_prob_map",
            datatype="DERasterDataset",
            parameterType="Derived",
            direction="Output",
        )
        p_gpkg_out = arcpy.Parameter(
            displayName="Output Detections GeoPackage (result.gpkg)",
            name="out_result_gpkg",
            datatype="DEFile",
            parameterType="Derived",
            direction="Output",
        )
        return [p_model, p_t1, p_t2, p_mask1, p_mask2, p_out, p_exe, p_prob_out, p_gpkg_out]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        return

    def execute(self, parameters, messages):
        model_path = resolve_input_path(_param_text(parameters[0]), label="model YAML", must_exist=True)
        t1_path = resolve_input_path(_param_text(parameters[1]), label="T1 raster", must_exist=True)
        t2_raw = _param_text(parameters[2])
        t2_path = resolve_input_path(t2_raw, label="T2 raster", must_exist=True) if t2_raw else None
        m1_raw = _param_text(parameters[3])
        m1_path = resolve_input_path(m1_raw, label="T1 cloud mask", must_exist=True) if m1_raw else None
        m2_raw = _param_text(parameters[4])
        m2_path = resolve_input_path(m2_raw, label="T2 cloud mask", must_exist=True) if m2_raw else None
        out_dir = resolve_input_path(_param_text(parameters[5]), label="output folder", must_exist=False)
        explicit_exe = _param_text(parameters[6])

        _ensure_dir(out_dir)
        exe_path = resolve_orthoweave_exe(explicit_exe or None)

        args = [
            "run",
            "--model", model_path,
            "--t1", t1_path,
            "--out", out_dir,
        ]
        if t2_path:
            args.extend(["--t2", t2_path])
        if m1_path:
            args.extend(["--mask1", m1_path])
        if m2_path:
            args.extend(["--mask2", m2_path])

        run_cli_command(exe_path, args, messages=messages)
        _remember_if_explicit(explicit_exe, exe_path)

        prob_map_path = os.path.join(out_dir, "prob_map.tif")
        result_gpkg_path = os.path.join(out_dir, "result.gpkg")
        manifest_path = os.path.join(out_dir, "run_manifest.json")

        manifest = _read_json_file(manifest_path)
        if isinstance(manifest, dict):
            timings = manifest.get("stage_timings_sec") or {}
            messages.addMessage(
                "[OrthoWeave] Manifest summary: run_id={0}, patches={1}, "
                "total_area_m2={2:.2f}, peak_mem_mb={3}, elapsed_s={4}".format(
                    manifest.get("run_id"),
                    manifest.get("detected_patches"),
                    float(manifest.get("total_change_area_m2", 0.0)),
                    manifest.get("peak_memory_mb"),
                    timings.get("total"),
                )
            )
            if manifest.get("cloud_mask_applied"):
                messages.addMessage(
                    "[OrthoWeave] Cloud mask applied: mode={0}, masked_ratio={1:.2f}%".format(
                        manifest.get("cloud_mask_mode"),
                        float(manifest.get("masked_cloud_ratio", 0.0)) * 100.0,
                    )
                )

        if os.path.isfile(prob_map_path):
            _safe_set_derived_output(7, prob_map_path, "out_prob_map", messages)
        if os.path.isfile(result_gpkg_path):
            _safe_set_derived_output(8, result_gpkg_path, "out_result_gpkg", messages)
            messages.addMessage(
                "[OrthoWeave] GeoPackage saved at: {0} "
                "(Note: In ArcMap 10.x, expand the .gpkg node in Catalog to view 'main.detections'.)".format(
                    result_gpkg_path
                )
            )


class EvalTool(object):
    """04 Evaluate QA Report."""

    def __init__(self):
        self.label = "04 Evaluate QA Report"
        self.description = (
            "Evaluate predicted detections GeoPackage against ground-truth polygons "
            "offline, generating qa_metrics.json and single-file qa_report.html."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_pred = arcpy.Parameter(
            displayName="Predicted Detections GPKG (result.gpkg)",
            name="pred_gpkg",
            datatype=["DEFile", "DEFeatureClass", "GPFeatureLayer"],
            parameterType="Required",
            direction="Input",
        )
        p_gt = arcpy.Parameter(
            displayName="Ground Truth GPKG (gt.gpkg)",
            name="gt_gpkg",
            datatype=["DEFile", "DEFeatureClass", "GPFeatureLayer"],
            parameterType="Required",
            direction="Input",
        )
        p_t1 = arcpy.Parameter(
            displayName="T1 Reference Raster (GeoTIFF)",
            name="t1_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Required",
            direction="Input",
        )
        p_t2 = arcpy.Parameter(
            displayName="T2 Reference Raster (optional GeoTIFF)",
            name="t2_raster",
            datatype=["DERasterDataset", "DEFile"],
            parameterType="Optional",
            direction="Input",
        )
        p_out = arcpy.Parameter(
            displayName="Output QA Folder",
            name="out_dir",
            datatype="DEFolder",
            parameterType="Required",
            direction="Input",
        )
        p_topk = arcpy.Parameter(
            displayName="Top-K Error Chips",
            name="top_k",
            datatype="GPLong",
            parameterType="Optional",
            direction="Input",
        )
        p_topk.value = 6

        p_iou = arcpy.Parameter(
            displayName="Object Matching IoU Threshold",
            name="iou_threshold",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input",
        )
        p_iou.value = 0.5

        p_exe = _make_exe_parameter()

        p_html_out = arcpy.Parameter(
            displayName="Output QA Report HTML (qa_report.html)",
            name="out_qa_report",
            datatype="DEFile",
            parameterType="Derived",
            direction="Output",
        )
        return [p_pred, p_gt, p_t1, p_t2, p_out, p_topk, p_iou, p_exe, p_html_out]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        return

    def execute(self, parameters, messages):
        pred_path = resolve_input_path(_param_text(parameters[0]), label="pred GPKG", must_exist=True)
        gt_path = resolve_input_path(_param_text(parameters[1]), label="GT GPKG", must_exist=True)
        t1_path = resolve_input_path(_param_text(parameters[2]), label="T1 raster", must_exist=True)
        t2_raw = _param_text(parameters[3])
        t2_path = resolve_input_path(t2_raw, label="T2 raster", must_exist=True) if t2_raw else None
        out_dir = resolve_input_path(_param_text(parameters[4]), label="output folder", must_exist=False)

        top_k_raw = _param_text(parameters[5])
        top_k = int(top_k_raw) if top_k_raw else 6
        iou_raw = _param_text(parameters[6])
        iou_thr = float(iou_raw) if iou_raw else 0.5
        explicit_exe = _param_text(parameters[7])

        _ensure_dir(out_dir)
        exe_path = resolve_orthoweave_exe(explicit_exe or None)

        args = [
            "eval",
            "--pred", pred_path,
            "--gt", gt_path,
            "--t1", t1_path,
            "--out", out_dir,
            "--top-k", _TEXT_TYPE(top_k),
            "--iou-threshold", _TEXT_TYPE(iou_thr),
        ]
        if t2_path:
            args.extend(["--t2", t2_path])

        run_cli_command(exe_path, args, messages=messages)
        _remember_if_explicit(explicit_exe, exe_path)

        metrics_path = os.path.join(out_dir, "qa_metrics.json")
        html_path = os.path.join(out_dir, "qa_report.html")
        metrics = _read_json_file(metrics_path)
        if isinstance(metrics, dict):
            pm = metrics.get("pixel_metrics") or {}
            om = metrics.get("object_metrics") or {}
            messages.addMessage(
                "[OrthoWeave] QA Summary: Pixel IoU={0:.4f}, F1={1:.4f}, OA={2:.4f}, "
                "Kappa={3:.4f} | Object TP={4}, FP={5}, FN={6}, F1={7:.4f}".format(
                    float(pm.get("iou", 0.0)),
                    float(pm.get("f1_score", 0.0)),
                    float(pm.get("overall_accuracy", 0.0)),
                    float(pm.get("kappa", 0.0)),
                    om.get("matched_tp", 0),
                    om.get("fp_count", 0),
                    om.get("fn_count", 0),
                    float(om.get("f1_score", 0.0)),
                )
            )
        if os.path.isfile(html_path):
            _safe_set_derived_output(8, html_path, "out_qa_report", messages)
            messages.addMessage("[OrthoWeave] Offline HTML QA report: {0}".format(html_path))


class LaunchWorkbenchTool(object):
    """05 Launch Offline Workbench."""

    def __init__(self):
        self.label = "05 Launch Offline Workbench"
        self.description = (
            "Start the offline OrthoWeave browser workbench (`orthoweave ui`) in a "
            "detached background process for interactive swipe comparison and QA viewing."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        p_host = arcpy.Parameter(
            displayName="Bind Host",
            name="host",
            datatype="GPString",
            parameterType="Optional",
            direction="Input",
        )
        p_host.value = "127.0.0.1"

        p_port = arcpy.Parameter(
            displayName="Port (auto-increments if 8765 is busy)",
            name="port",
            datatype="GPLong",
            parameterType="Optional",
            direction="Input",
        )
        p_port.value = 8765

        p_open = arcpy.Parameter(
            displayName="Open Browser Automatically",
            name="open_browser",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
        )
        p_open.value = True

        p_exe = _make_exe_parameter()
        return [p_host, p_port, p_open, p_exe]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        return

    def execute(self, parameters, messages):
        host = _param_text(parameters[0]) or "127.0.0.1"
        port_raw = _param_text(parameters[1])
        port = int(port_raw) if port_raw else 8765
        open_raw = _param_text(parameters[2]).lower()
        if not open_raw:
            open_browser = True
        else:
            open_browser = open_raw in ("true", "1", "yes")
        explicit_exe = _param_text(parameters[3])

        exe_path = resolve_orthoweave_exe(explicit_exe or None)
        pid = launch_ui_background(
            exe_path,
            host=host,
            port=port,
            open_browser=open_browser,
        )
        _remember_if_explicit(explicit_exe, exe_path)

        messages.addMessage(
            "[OrthoWeave] Offline workbench launched (PID={0}).".format(pid)
        )
        messages.addMessage(
            "[OrthoWeave] URL: http://{0}:{1} (if port {1} was busy, check active browser tab).".format(
                host, port
            )
        )
