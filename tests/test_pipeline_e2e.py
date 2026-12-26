"""End-to-end heterogeneous CRS pipeline and CLI `orthoweave run` tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyogrio.raw
import pyproj
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin
from typer.testing import CliRunner

from orthoweave import __version__
from orthoweave.cli import app
from orthoweave.io.aligner import ZeroOverlapError, open_aligned_view
from orthoweave.io.exporter import GPKG_FIELDS
from orthoweave.schemas import ModelSpec, RunManifest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DNDVI_YAML = REPO_ROOT / "configs" / "examples" / "sample_spectral_dndvi.yaml"

runner = CliRunner()


def _create_dirty_veg_change_pair(out_dir: Path) -> tuple[Path, Path]:
    """Create EPSG:32650 T1 vs EPSG:4326 T2 dirty pair with a strong NDVI loss patch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    minx, miny, maxx, maxy = 500000.0, 3400000.0, 505120.0, 3405120.0
    t1_tf = from_origin(minx, maxy, 10.0, 10.0)

    # Healthy vegetation baseline across all of T1: red=500, green=800, blue=400, nir=3500 (NDVI ~ 0.75)
    arr_t1 = np.empty((4, 512, 512), dtype=np.uint16)
    arr_t1[0] = 500
    arr_t1[1] = 800
    arr_t1[2] = 400
    arr_t1[3] = 3500

    t1_path = out_dir / "dirty_t1_utm.tif"
    with rasterio.open(
        t1_path,
        "w",
        driver="GTiff",
        height=512,
        width=512,
        count=4,
        dtype="uint16",
        crs="EPSG:32650",
        transform=t1_tf,
        nodata=0,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(arr_t1)
        dst.build_overviews([2, 4], Resampling.nearest)
        dst.update_tags(ns="rio_overview", resampling="nearest")

    # T2 in EPSG:4326, shifted east 50% and north 30%, coarser 200x200 grid, untiled, no overviews.
    tr = pyproj.Transformer.from_crs("EPSG:32650", "EPSG:4326", always_xy=True)
    tr_inv = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)
    corners = [
        tr.transform(minx, miny),
        tr.transform(maxx, miny),
        tr.transform(maxx, maxy),
        tr.transform(minx, maxy),
    ]
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    lon_span = max(lons) - min(lons)
    lat_span = max(lats) - min(lats)
    shift_minx = min(lons) + 0.5 * lon_span
    shift_maxx = max(lons) + 0.5 * lon_span
    shift_miny = min(lats) + 0.3 * lat_span
    shift_maxy = max(lats) + 0.3 * lat_span

    w2, h2 = 200, 200
    t2_tf = from_bounds(shift_minx, shift_miny, shift_maxx, shift_maxy, w2, h2)
    arr_t2 = np.empty((4, h2, w2), dtype=np.uint16)
    arr_t2[0] = 500
    arr_t2[1] = 800
    arr_t2[2] = 400
    arr_t2[3] = 3500

    # Plant bare-soil patch strictly inside the overlap zone (red=3000, nir=1000 => NDVI = -0.5, |dNDVI| ~ 1.25).
    p_lon, p_lat = tr.transform(503800.0, 3403300.0)
    col_c = int((p_lon - shift_minx) / (shift_maxx - shift_minx) * w2)
    row_c = int((shift_maxy - p_lat) / (shift_maxy - shift_miny) * h2)
    r0, r1 = max(0, row_c - 8), min(h2, row_c + 8)
    c0, c1 = max(0, col_c - 8), min(w2, col_c + 8)
    arr_t2[0, r0:r1, c0:c1] = 3000
    arr_t2[3, r0:r1, c0:c1] = 1000

    # Sanity check center is inside T1 bounds.
    cx, cy = tr_inv.transform(p_lon, p_lat)
    assert minx < cx < maxx and miny < cy < maxy

    t2_path = out_dir / "dirty_t2_wgs84.tif"
    with rasterio.open(
        t2_path,
        "w",
        driver="GTiff",
        height=h2,
        width=w2,
        count=4,
        dtype="uint16",
        crs="EPSG:4326",
        transform=t2_tf,
        nodata=0,
        tiled=False,
        compress="deflate",
    ) as dst:
        dst.write(arr_t2)

    return t1_path, t2_path


def test_e2e_heterogeneous_crs_cli_run(tmp_path: Path) -> None:
    t1, t2 = _create_dirty_veg_change_pair(tmp_path / "inputs")
    out_dir = tmp_path / "outputs"

    # Also verify sample config loads cleanly.
    spec = ModelSpec.from_yaml(SAMPLE_DNDVI_YAML)
    assert spec.backend.formula == "dndvi"

    res = runner.invoke(
        app,
        [
            "run",
            "--model",
            str(SAMPLE_DNDVI_YAML),
            "--t1",
            str(t1),
            "--t2",
            str(t2),
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output

    prob_path = out_dir / "prob_map.tif"
    gpkg_path = out_dir / "result.gpkg"
    manifest_path = out_dir / "run_manifest.json"
    assert prob_path.exists()
    assert gpkg_path.exists()
    assert manifest_path.exists()

    # Check COG-like prob_map.tif properties.
    with rasterio.open(prob_path) as src:
        assert src.crs.to_epsg() == 32650
        assert src.profile.get("tiled") is True
        assert src.block_shapes[0] == (256, 256)
        assert len(src.overviews(1)) >= 1
        assert src.nodata == -1.0
        assert src.width < 512  # Strictly cropped to intersection grid.

    # Check GeoPackage attributes & valid geometries.
    meta, _, geoms_wkb, field_data = pyogrio.raw.read(gpkg_path, layer="detections")
    assert list(meta["fields"]) == GPKG_FIELDS
    assert len(geoms_wkb) >= 1
    geoms = shapely.from_wkb(geoms_wkb)
    assert all(shapely.is_valid(g) for g in geoms)
    area_idx = GPKG_FIELDS.index("area_m2")
    assert np.all(field_data[area_idx] >= 500.0)

    # Check RunManifest contract.
    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert manifest.engine_version == __version__
    assert manifest.status == "completed"
    assert "t1" in manifest.input_sha256 and "t2" in manifest.input_sha256
    assert manifest.working_crs == "EPSG:32650"
    assert manifest.detected_patches == len(geoms_wkb)
    assert manifest.peak_memory_mb is not None and manifest.peak_memory_mb > 0.0
    assert {"align", "inference_weave", "postprocess_export", "total"}.issubset(
        manifest.stage_timings_sec.keys()
    )

    # Ensure zero leftover memmap directories.
    leftover_mm = list(out_dir.glob("orthoweave_mm_*"))
    assert leftover_mm == []


def test_disjoint_pair_raises_and_cli_fails(disjoint_pair: tuple[Path, Path], tmp_path: Path) -> None:
    t1, t2 = disjoint_pair
    try:
        with open_aligned_view(t1, t2):
            raise AssertionError("Expected ZeroOverlapError")
    except ZeroOverlapError:
        pass

    res = runner.invoke(
        app,
        [
            "run",
            "--model",
            str(SAMPLE_DNDVI_YAML),
            "--t1",
            str(t1),
            "--t2",
            str(t2),
            "--out",
            str(tmp_path / "disjoint_out"),
        ],
    )
    assert res.exit_code != 0
    assert "zero spatial overlap" in res.output.lower()
