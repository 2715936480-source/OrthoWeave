"""True metric-area calculation and filtering tests in EPSG:32650 and EPSG:4326."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyogrio.raw
import pyproj
import rasterio
import shapely
from rasterio.transform import from_bounds, from_origin

from orthoweave.io.exporter import GPKG_FIELDS
from orthoweave.pipeline import run_pipeline
from orthoweave.schemas import ModelSpec


def _make_dndvi_spec(min_area_m2: float = 500.0) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "name": "metric_area_test",
            "task": "spectral_index",
            "backend": {
                "type": "spectral_formula",
                "formula": "dndvi",
                "params": {"direction": "abs", "mapping": "linear", "low": 0.0, "high": 0.8},
            },
            "input": {
                "temporal_inputs": 2,
                "band_mapping": {"red": 1, "green": 2, "blue": 3, "nir": 4},
                "input_order": ["red", "green", "blue", "nir"],
            },
            "tiling": {
                "tile_size": 128,
                "overlap": 32,
                "blend_mode": "hann",
                "pad_mode": "reflect",
                "batch_size": 2,
            },
            "postprocess": {
                "threshold": 0.5,
                "min_area_m2": min_area_m2,
                "simplify_tolerance_m": 0.0,
            },
        }
    )


def _write_pair(
    out_dir: Path,
    t1_arr: np.ndarray,
    t2_arr: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = t1_arr.shape[1], t1_arr.shape[2]
    t1 = out_dir / "t1.tif"
    t2 = out_dir / "t2.tif"
    for path, arr in ((t1, t1_arr), (t2, t2_arr)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=4,
            dtype="uint16",
            crs=crs,
            transform=transform,
            nodata=0,
            tiled=True,
            blockxsize=128,
            blockysize=128,
        ) as dst:
            dst.write(arr)
    return t1, t2


def _veg_and_change_cubes(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    t1 = np.empty((4, h, w), dtype=np.uint16)
    t1[0] = 500   # red
    t1[1] = 800   # green
    t1[2] = 400   # blue
    t1[3] = 3500  # nir -> NDVI = 0.75
    return t1, t1.copy()


def _paint_change(arr_t2: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> None:
    arr_t2[0, r0:r1, c0:c1] = 3000  # red
    arr_t2[3, r0:r1, c0:c1] = 1000  # nir -> NDVI = -0.50 (|dNDVI| = 1.25 -> prob=1.0)


def test_metric_area_filtering_utm_epsg32650(tmp_path: Path) -> None:
    # 2m/px grid: 50x50 px = 100m x 100m = 10,000 m^2; 5x5 px = 10m x 10m = 100 m^2 noise.
    t1_arr, t2_arr = _veg_and_change_cubes(256, 256)
    _paint_change(t2_arr, 50, 100, 60, 110)   # 10,000 m^2
    _paint_change(t2_arr, 180, 185, 180, 185) # 100 m^2 noise

    t1, t2 = _write_pair(
        tmp_path / "utm_in",
        t1_arr,
        t2_arr,
        "EPSG:32650",
        from_origin(500000.0, 3400512.0, 2.0, 2.0),
    )
    res = run_pipeline(_make_dndvi_spec(500.0), t1, tmp_path / "utm_out", t2_path=t2)

    _, _, geoms_wkb, fields = pyogrio.raw.read(res.gpkg_path, layer="detections")
    assert len(geoms_wkb) == 1
    geom = shapely.from_wkb(geoms_wkb[0])
    assert shapely.is_valid(geom)

    area_m2 = float(fields[GPKG_FIELDS.index("area_m2")][0])
    assert abs(area_m2 - 10000.0) / 10000.0 < 0.03


def test_metric_area_filtering_geographic_epsg4326(tmp_path: Path) -> None:
    # Construct a 256x256 EPSG:4326 grid centered near (117.0E, 30.7N) with ~2m pixel spacing.
    lon_c, lat_c = 117.0, 30.7
    geod = pyproj.Geod(ellps="WGS84")
    # Exact 100m spans in degrees around lat_c using geodesic distance.
    m_per_deg_lon = abs(geod.inv(lon_c - 0.5, lat_c, lon_c + 0.5, lat_c)[2])
    m_per_deg_lat = abs(geod.inv(lon_c, lat_c - 0.5, lon_c, lat_c + 0.5)[2])

    px_lon = 2.0 / m_per_deg_lon
    px_lat = 2.0 / m_per_deg_lat
    h, w = 256, 256
    minx = lon_c - (w / 2.0) * px_lon
    maxx = lon_c + (w / 2.0) * px_lon
    miny = lat_c - (h / 2.0) * px_lat
    maxy = lat_c + (h / 2.0) * px_lat

    t1_arr, t2_arr = _veg_and_change_cubes(h, w)
    _paint_change(t2_arr, 60, 110, 70, 120)   # ~100m x 100m = 10,000 m^2
    _paint_change(t2_arr, 190, 195, 190, 195) # ~10m x 10m = 100 m^2 noise

    t1, t2 = _write_pair(
        tmp_path / "wgs_in",
        t1_arr,
        t2_arr,
        "EPSG:4326",
        from_bounds(minx, miny, maxx, maxy, w, h),
    )
    res = run_pipeline(_make_dndvi_spec(500.0), t1, tmp_path / "wgs_out", t2_path=t2)

    meta, _, geoms_wkb, fields = pyogrio.raw.read(res.gpkg_path, layer="detections")
    assert "4326" in str(meta["crs"])
    assert len(geoms_wkb) == 1
    geom = shapely.from_wkb(geoms_wkb[0])
    assert shapely.is_valid(geom)

    area_m2 = float(fields[GPKG_FIELDS.index("area_m2")][0])
    c_lon = float(fields[GPKG_FIELDS.index("centroid_lon")][0])
    c_lat = float(fields[GPKG_FIELDS.index("centroid_lat")][0])
    assert abs(area_m2 - 10000.0) / 10000.0 < 0.03
    assert math.isclose(c_lon, lon_c, abs_tol=0.01)
    assert math.isclose(c_lat, lat_c, abs_tol=0.01)
