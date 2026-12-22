"""Offline environment diagnostics and micro end-to-end smoke test (`orthoweave doctor`)."""

from __future__ import annotations

import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from orthoweave import __version__
from orthoweave.schemas.doctor import DoctorCheck, DoctorReport


def _probe_libraries() -> tuple[dict[str, dict[str, Any]], list[DoctorCheck], bool]:
    libs: dict[str, dict[str, Any]] = {}
    checks: list[DoctorCheck] = []
    proj_net_enabled = True

    def _safe_import(key: str, fn: Any) -> None:
        try:
            info, detail = fn()
            libs[key] = info
            checks.append(DoctorCheck(name=f"lib:{key}", ok=True, detail=detail))
        except Exception as exc:
            libs[key] = {"error": str(exc)}
            checks.append(DoctorCheck(name=f"lib:{key}", ok=False, detail=f"{type(exc).__name__}: {exc}"))

    def _check_rasterio() -> tuple[dict[str, Any], str]:
        import rasterio

        info = {"version": rasterio.__version__, "gdal_version": rasterio.__gdal_version__}
        return info, f"rasterio {info['version']} (GDAL {info['gdal_version']})"

    def _check_pyproj() -> tuple[dict[str, Any], str]:
        nonlocal proj_net_enabled
        import pyproj
        # Import aligner to ensure OrthoWeave's offline PROJ lock is initialized.
        import orthoweave.io.aligner  # noqa: F401

        proj_net_enabled = bool(pyproj.network.is_network_enabled())
        info = {
            "version": pyproj.__version__,
            "proj_version": pyproj.__proj_version__,
            "network_enabled": proj_net_enabled,
        }
        return info, f"pyproj {info['version']} (PROJ {info['proj_version']}, net={proj_net_enabled})"

    def _check_shapely() -> tuple[dict[str, Any], str]:
        import shapely

        info = {"version": shapely.__version__, "geos_version": shapely.geos_version_string}
        return info, f"shapely {info['version']} (GEOS {info['geos_version']})"

    def _check_pyogrio() -> tuple[dict[str, Any], str]:
        import pyogrio

        info = {"version": pyogrio.__version__, "gdal_version": pyogrio.__gdal_version_string__}
        return info, f"pyogrio {info['version']} (GDAL {info['gdal_version']})"

    def _check_ort() -> tuple[dict[str, Any], str]:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        info = {"version": ort.__version__, "available_providers": providers}
        return info, f"onnxruntime {info['version']} (providers={providers})"

    def _check_pillow() -> tuple[dict[str, Any], str]:
        import PIL

        info = {"version": PIL.__version__}
        return info, f"pillow {info['version']}"

    def _check_numpy() -> tuple[dict[str, Any], str]:
        info = {"version": np.__version__}
        return info, f"numpy {info['version']}"

    def _check_pydantic() -> tuple[dict[str, Any], str]:
        import pydantic

        info = {"version": pydantic.__version__}
        return info, f"pydantic {info['version']}"

    for name, fn in (
        ("rasterio", _check_rasterio),
        ("pyproj", _check_pyproj),
        ("shapely", _check_shapely),
        ("pyogrio", _check_pyogrio),
        ("onnxruntime", _check_ort),
        ("pillow", _check_pillow),
        ("numpy", _check_numpy),
        ("pydantic", _check_pydantic),
    ):
        _safe_import(name, fn)

    checks.append(
        DoctorCheck(
            name="proj_offline_lock",
            ok=(not proj_net_enabled),
            detail=(
                "pyproj network access is disabled (offline-safe)"
                if not proj_net_enabled
                else "pyproj network access is ENABLED (expected False)"
            ),
        )
    )
    return libs, checks, proj_net_enabled


def _run_smoke_test() -> tuple[bool, bool, float, DoctorCheck]:
    """Run a zero-external-data 64x64 GeoTIFF -> window weave -> GPKG round-trip test."""
    t0 = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="orthoweave_doctor_"))
    passed = False
    detail = ""
    try:
        import rasterio
        import shapely
        from rasterio.transform import from_origin

        from orthoweave.io.aligner import open_aligned_view
        from orthoweave.io.exporter import export_patches_gpkg, read_gpkg_features
        from orthoweave.postprocess.vectorizer import extract_and_filter_patches
        from orthoweave.schemas.model_spec import PostprocessSpec
        from orthoweave.tiling.grid import TileGrid
        from orthoweave.tiling.kernels import build_blend_kernel
        from orthoweave.tiling.weaver import StreamingWeaver

        size = 64
        tif_path = tmp_dir / "smoke_in.tif"
        prob_path = tmp_dir / "smoke_prob.tif"
        gpkg_path = tmp_dir / "smoke.gpkg"

        arr = np.full((4, size, size), 100, dtype=np.uint16)
        arr[0, 16:48, 16:48] = 900
        tf = from_origin(500000.0, 3400640.0, 10.0, 10.0)
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=4,
            dtype="uint16",
            crs="EPSG:32650",
            transform=tf,
            nodata=0,
            tiled=True,
            blockxsize=64,
            blockysize=64,
        ) as dst:
            dst.write(arr)

        with open_aligned_view(tif_path) as view:
            grid = TileGrid(height=view.height, width=view.width, tile_size=32, overlap=0)
            kernel = build_blend_kernel(32, 0, "hann")
            with StreamingWeaver(view.height, view.width, temp_root=tmp_dir) as weaver:
                for pos in grid.iter_tiles():
                    t1_tile, _, valid_mask, _, _ = view.read_tile(
                        pos.col_off, pos.row_off, pos.tile_size, [1, 2, 3, 4]
                    )
                    prob_tile = np.clip(t1_tile[0] / 1000.0, 0.0, 1.0).astype(np.float32)
                    weaver.accumulate(pos, prob_tile, valid_mask, kernel)
                weaver.finalize_cog(prob_path, crs=view.crs, transform=view.transform)

        patches = extract_and_filter_patches(
            prob_path, PostprocessSpec(threshold=0.5, min_area_m2=100.0)
        )
        export_patches_gpkg(patches, gpkg_path, crs="EPSG:32650")
        _, geoms, records = read_gpkg_features(gpkg_path, layer="detections")

        if len(geoms) != 1:
            raise RuntimeError(f"Expected 1 smoke patch, got {len(geoms)}")
        if not shapely.is_valid(geoms[0]):
            raise RuntimeError("Smoke patch geometry failed shapely.is_valid")
        if type(records[0]["patch_id"]) is not int or records[0]["patch_id"] != 1:
            raise RuntimeError(f"Expected int patch_id=1, got {records[0]['patch_id']!r}")

        passed = True
        detail = "64x64 GeoTIFF -> StreamingWeaver -> GPKG round-trip OK (1 valid patch, int patch_id)"
    except Exception as exc:
        passed = False
        detail = f"Smoke test failed: {type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=False)

    cleaned = not tmp_dir.exists()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    check = DoctorCheck(
        name="smoke_test_e2e",
        ok=(passed and cleaned),
        detail=f"{detail} ({elapsed_ms:.1f} ms, temp_cleaned={cleaned})",
    )
    return passed, cleaned, elapsed_ms, check


def run_doctor() -> DoctorReport:
    """Execute full offline environment diagnostics and smoke test."""
    py_ok = sys.version_info >= (3, 10)
    py_ver = platform.python_version()
    checks: list[DoctorCheck] = [
        DoctorCheck(
            name="python_version",
            ok=py_ok,
            detail=f"Python {py_ver} ({'OK' if py_ok else 'requires >= 3.10'})",
        )
    ]

    libs, lib_checks, proj_net_enabled = _probe_libraries()
    checks.extend(lib_checks)

    smoke_ok, temp_cleaned, elapsed_ms, smoke_check = _run_smoke_test()
    checks.append(smoke_check)

    healthy = all(c.ok for c in checks)
    return DoctorReport(
        schema_version="0.1",
        engine_version=__version__,
        healthy=healthy,
        python_version=py_ver,
        python_executable=sys.executable,
        platform_system=platform.system(),
        platform_release=platform.release(),
        architecture=platform.machine(),
        proj_network_enabled=proj_net_enabled,
        libraries=libs,
        smoke_test_passed=smoke_ok,
        smoke_test_temp_cleaned=temp_cleaned,
        smoke_test_elapsed_ms=elapsed_ms,
        checks=checks,
    )
