"""Downsampled streaming preview renderer and normalized vector overlay extractor."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyproj
import rasterio
import shapely
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from shapely.geometry import MultiPolygon, Polygon

from orthoweave.io.exporter import read_gpkg_features

# Strictly disable PROJ network access for 100% offline-first operation.
pyproj.network.set_network_enabled(False)

_RASTER_EXTS = frozenset({".tif", ".tiff"})
_VECTOR_EXTS = frozenset({".gpkg"})
_MAX_PREVIEW_PATCHES = 500
_MIN_MAX_SIZE = 128
_MAX_MAX_SIZE = 2048

_CLOUD_GRAY_RGBA = (108, 120, 138, 225)


def _validate_path(raw: Optional[str], label: str, allowed_exts: frozenset[str]) -> Optional[Path]:
    if raw is None or not str(raw).strip():
        return None
    p = Path(str(raw).strip()).expanduser().resolve()
    if p.suffix.lower() not in allowed_exts:
        raise ValueError(
            f"Unsupported file extension for {label}: '{p.suffix}'. "
            f"Allowed: {', '.join(sorted(allowed_exts))}."
        )
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")
    return p


def resolve_result_dir(result_dir: str | Path) -> dict[str, Optional[Path]]:
    """Resolve t1/t2/prob_map/gpkg paths from a result directory containing run_manifest.json."""
    out_dir = Path(str(result_dir)).expanduser().resolve()
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {out_dir}")

    t1: Optional[Path] = None
    t2: Optional[Path] = None
    prob_map: Optional[Path] = out_dir / "prob_map.tif"
    gpkg: Optional[Path] = out_dir / "result.gpkg"
    if not prob_map.is_file():
        prob_map = None
    if not gpkg.is_file():
        gpkg = None

    manifest_path = out_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse {manifest_path}: {exc}") from exc
        if isinstance(manifest, dict):
            inputs = manifest.get("inputs") or []
            if isinstance(inputs, list):
                if len(inputs) >= 1 and inputs[0]:
                    cand = Path(str(inputs[0])).expanduser()
                    if cand.is_file():
                        t1 = cand.resolve()
                if len(inputs) >= 2 and inputs[1]:
                    cand2 = Path(str(inputs[1])).expanduser()
                    if cand2.is_file():
                        t2 = cand2.resolve()
            outputs = manifest.get("outputs") or {}
            if isinstance(outputs, dict):
                if prob_map is None and outputs.get("prob_map"):
                    cand_p = Path(str(outputs["prob_map"]))
                    if cand_p.is_file():
                        prob_map = cand_p.resolve()
                if gpkg is None and outputs.get("result_gpkg"):
                    cand_g = Path(str(outputs["result_gpkg"]))
                    if cand_g.is_file():
                        gpkg = cand_g.resolve()

    if t1 is None and prob_map is None:
        raise FileNotFoundError(
            f"No usable raster found in {out_dir} (expected run_manifest.json with valid inputs or prob_map.tif)."
        )
    return {"t1": t1, "t2": t2, "prob_map": prob_map, "gpkg": gpkg}


def _choose_rgb_bands(src: rasterio.DatasetReader) -> tuple[list[int], bool]:
    """Select 1-based band indices for RGB (or single-band grayscale) rendering."""
    count = int(src.count)
    descs = [str(d or "").strip().upper() for d in (src.descriptions or ())]
    if len(descs) == count and any(descs):
        by_name: dict[str, int] = {}
        for idx, name in enumerate(descs, start=1):
            if name and name not in by_name:
                by_name[name] = idx
        if all(k in by_name for k in ("RED", "GREEN", "BLUE")):
            return [by_name["RED"], by_name["GREEN"], by_name["BLUE"]], False

    if count == 1:
        return [1], True
    if count == 2:
        return [1, 2, 1], False
    if count == 3:
        return [1, 2, 3], False
    if count == 12:
        # Sentinel-2 L2A full 12-band stack: B4/B3/B2
        return [4, 3, 2], False
    # Typical 4-band EO stack (BLUE, GREEN, RED, NIR) -> natural color (3, 2, 1)
    return [3, 2, 1], False


def _encode_png_data_uri(rgba: np.ndarray) -> str:
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True, compress_level=6)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_rgb_preview(
    raster_path: Path,
    ref_crs: rasterio.crs.CRS,
    preview_transform: Affine,
    out_w: int,
    out_h: int,
) -> str:
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster has no CRS defined: {raster_path}")
        band_indices, is_gray = _choose_rgb_bands(src)

        vrt_kwargs: dict[str, Any] = {
            "crs": ref_crs,
            "transform": preview_transform,
            "width": out_w,
            "height": out_h,
            "resampling": Resampling.bilinear,
        }
        if src.nodata is not None:
            vrt_kwargs["src_nodata"] = src.nodata
            vrt_kwargs["nodata"] = src.nodata
        else:
            vrt_kwargs["dtype"] = "float32"
            vrt_kwargs["nodata"] = float("nan")

        with WarpedVRT(src, **vrt_kwargs) as vrt:
            ma = vrt.read(band_indices, masked=True)
            data = np.asarray(ma.data, dtype=np.float32)
            mask = np.asarray(np.ma.getmaskarray(ma), dtype=bool)
            if data.ndim == 2:
                data = data[np.newaxis, ...]
            if mask.ndim == 2:
                mask = mask[np.newaxis, ...]
            invalid = np.any(mask, axis=0) | np.any(~np.isfinite(data), axis=0)
            valid = ~invalid

        rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        if np.any(valid):
            if is_gray:
                vals = data[0][valid]
                lo = float(np.percentile(vals, 2))
                hi = float(np.percentile(vals, 98))
                if hi <= lo:
                    hi = lo + 1.0
                norm = np.clip((data[0] - lo) / (hi - lo), 0.0, 1.0)
                gray = (np.power(norm, 0.92) * 255.0).astype(np.uint8)
                rgba[..., 0] = gray
                rgba[..., 1] = gray
                rgba[..., 2] = gray
            else:
                for ch in range(3):
                    vals = data[ch][valid]
                    lo = float(np.percentile(vals, 2))
                    hi = float(np.percentile(vals, 98))
                    if hi <= lo:
                        hi = lo + 1.0
                    norm = np.clip((data[ch] - lo) / (hi - lo), 0.0, 1.0)
                    rgba[..., ch] = (np.power(norm, 0.92) * 255.0).astype(np.uint8)
            rgba[..., 3] = np.where(valid, 255, 0).astype(np.uint8)

    return _encode_png_data_uri(rgba)


def _render_prob_preview(
    prob_path: Path,
    ref_crs: rasterio.crs.CRS,
    preview_transform: Affine,
    out_w: int,
    out_h: int,
) -> tuple[str, dict[str, float]]:
    with rasterio.open(prob_path) as src:
        if src.crs is None:
            raise ValueError(f"Probability map has no CRS defined: {prob_path}")
        nodata_val = src.nodata if src.nodata is not None else -1.0
        with WarpedVRT(
            src,
            crs=ref_crs,
            transform=preview_transform,
            width=out_w,
            height=out_h,
            resampling=Resampling.nearest,
            src_nodata=nodata_val,
            nodata=-1.0,
        ) as vrt:
            arr = np.asarray(vrt.read(1), dtype=np.float32)

    is_nodata = (~np.isfinite(arr)) | (arr < 0.0)
    valid = ~is_nodata
    p = np.clip(np.where(valid, arr, 0.0), 0.0, 1.0)

    # Perceptually ordered scientific heatmap (slate-blue -> teal -> amber -> orange-yellow)
    stops_x = np.array([0.0, 0.25, 0.50, 0.72, 0.88, 1.0], dtype=np.float32)
    stops_r = np.array([15, 29, 22, 245, 249, 254], dtype=np.float32)
    stops_g = np.array([23, 78, 163, 158, 82, 240], dtype=np.float32)
    stops_b = np.array([42, 138, 124, 11, 22, 138], dtype=np.float32)

    rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    rgba[..., 0] = np.interp(p, stops_x, stops_r).astype(np.uint8)
    rgba[..., 1] = np.interp(p, stops_x, stops_g).astype(np.uint8)
    rgba[..., 2] = np.interp(p, stops_x, stops_b).astype(np.uint8)
    rgba[..., 3] = 230
    rgba[is_nodata] = _CLOUD_GRAY_RGBA

    stats = {
        "valid_ratio": round(float(np.mean(valid)), 6),
        "nodata_ratio": round(float(np.mean(is_nodata)), 6),
        "mean_prob": round(float(np.mean(arr[valid])), 4) if np.any(valid) else 0.0,
        "max_prob": round(float(np.max(arr[valid])), 4) if np.any(valid) else 0.0,
    }
    return _encode_png_data_uri(rgba), stats


def _extract_normalized_patches(
    gpkg_path: Path,
    ref_crs: rasterio.crs.CRS,
    preview_transform: Affine,
    out_w: int,
    out_h: int,
) -> tuple[int, float, bool, list[dict[str, Any]]]:
    meta, geoms_raw, records = read_gpkg_features(gpkg_path)
    total_patches = len(geoms_raw)
    if total_patches == 0:
        return 0, 0.0, False, []

    ref_pyproj = pyproj.CRS.from_wkt(ref_crs.to_wkt())
    src_crs_raw = meta.get("crs")
    transformer: Optional[pyproj.Transformer] = None
    if src_crs_raw:
        src_pyproj = pyproj.CRS.from_user_input(src_crs_raw)
        if not src_pyproj.equals(ref_pyproj):
            transformer = pyproj.Transformer.from_crs(src_pyproj, ref_pyproj, always_xy=True)

    rows: list[tuple[float, int, dict[str, Any], Any]] = []
    total_area_m2 = 0.0
    for idx, (geom, rec) in enumerate(zip(geoms_raw, records)):
        if geom is None or geom.is_empty:
            continue
        area_val = rec.get("area_m2")
        if area_val is None or not np.isfinite(float(area_val)):
            area_num = float(geom.area)
        else:
            area_num = float(area_val)
        total_area_m2 += area_num
        rows.append((area_num, idx, rec, geom))

    rows.sort(key=lambda item: -item[0])
    truncated = len(rows) > _MAX_PREVIEW_PATCHES
    top_rows = rows[:_MAX_PREVIEW_PATCHES]

    inv_tf = ~preview_transform
    pixel_span = max(abs(float(preview_transform.a)), abs(float(preview_transform.e)))
    simplify_tol = pixel_span * 1.25

    def _ring_to_norm(coords_seq: Any) -> list[list[float]]:
        arr = np.asarray(coords_seq, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3:
            return []
        cols = inv_tf.a * arr[:, 0] + inv_tf.b * arr[:, 1] + inv_tf.c
        rws = inv_tf.d * arr[:, 0] + inv_tf.e * arr[:, 1] + inv_tf.f
        nx = np.clip(cols / float(out_w), 0.0, 1.0)
        ny = np.clip(rws / float(out_h), 0.0, 1.0)
        pts = np.stack([nx, ny], axis=1)
        # Drop consecutive duplicate rounded coordinates to shrink JSON payload.
        pts_r = np.round(pts, 4)
        if pts_r.shape[0] >= 2:
            keep = np.ones(pts_r.shape[0], dtype=bool)
            keep[1:] = np.any(pts_r[1:] != pts_r[:-1], axis=1)
            pts_r = pts_r[keep]
        if pts_r.shape[0] < 3:
            return []
        return pts_r.tolist()

    patches_out: list[dict[str, Any]] = []
    for area_num, idx, rec, raw_geom in top_rows:
        g = raw_geom
        if transformer is not None:
            g = shapely.transform(g, transformer.transform, interleaved=False)
        if simplify_tol > 0.0:
            try:
                g = g.simplify(simplify_tol, preserve_topology=True)
            except Exception:
                pass
        if g.is_empty:
            continue

        if isinstance(g, Polygon):
            polys = [g]
        elif isinstance(g, MultiPolygon):
            polys = list(g.geoms)
        else:
            continue

        rings_norm: list[list[list[float]]] = []
        min_nx, min_ny = 1.0, 1.0
        max_nx, max_ny = 0.0, 0.0
        for poly in polys:
            ext_pts = _ring_to_norm(poly.exterior.coords)
            if not ext_pts:
                continue
            rings_norm.append(ext_pts)
            for px, py in ext_pts:
                if px < min_nx:
                    min_nx = px
                if py < min_ny:
                    min_ny = py
                if px > max_nx:
                    max_nx = px
                if py > max_ny:
                    max_ny = py
            for interior in poly.interiors:
                int_pts = _ring_to_norm(interior.coords)
                if int_pts:
                    rings_norm.append(int_pts)

        if not rings_norm:
            continue

        pid = rec.get("patch_id")
        patch_id = int(pid) if isinstance(pid, (int, np.integer)) else (idx + 1)
        mean_prob = rec.get("mean_prob")
        max_prob = rec.get("max_prob")
        c_lon = rec.get("centroid_lon")
        c_lat = rec.get("centroid_lat")
        patches_out.append(
            {
                "id": patch_id,
                "area_m2": round(area_num, 2),
                "mean_prob": round(float(mean_prob), 4) if mean_prob is not None else None,
                "max_prob": round(float(max_prob), 4) if max_prob is not None else None,
                "centroid_lon": round(float(c_lon), 6) if c_lon is not None else None,
                "centroid_lat": round(float(c_lat), 6) if c_lat is not None else None,
                "bbox_norm": [round(min_nx, 4), round(min_ny, 4), round(max_nx, 4), round(max_ny, 4)],
                "rings_norm": rings_norm,
            }
        )

    return total_patches, round(total_area_m2, 2), truncated, patches_out


def render_preview(
    *,
    t1_path: Optional[str] = None,
    t2_path: Optional[str] = None,
    prob_map_path: Optional[str] = None,
    gpkg_path: Optional[str] = None,
    max_size: int = 1024,
) -> dict[str, Any]:
    """Render downsampled PNG data URIs and normalized vector rings for the UI viewer."""
    t1 = _validate_path(t1_path, "T1 raster", _RASTER_EXTS)
    t2 = _validate_path(t2_path, "T2 raster", _RASTER_EXTS)
    prob = _validate_path(prob_map_path, "probability map", _RASTER_EXTS)
    gpkg = _validate_path(gpkg_path, "vector GeoPackage", _VECTOR_EXTS)

    if t1 is None and prob is None:
        raise ValueError("Provide at least 't1' or 'prob_map' to render a preview.")

    safe_max = max(_MIN_MAX_SIZE, min(_MAX_MAX_SIZE, int(max_size)))

    # Anchor reference grid to prob_map when present (exact aligned intersection grid).
    ref_path = prob if prob is not None else t1
    assert ref_path is not None
    with rasterio.open(ref_path) as ref_ds:
        if ref_ds.crs is None:
            raise ValueError(f"Reference raster has no CRS defined: {ref_path}")
        ref_crs = ref_ds.crs
        ref_crs_str = ref_crs.to_string()
        ref_w = int(ref_ds.width)
        ref_h = int(ref_ds.height)
        ref_tf = ref_ds.transform
        ref_bounds = [
            float(ref_ds.bounds.left),
            float(ref_ds.bounds.bottom),
            float(ref_ds.bounds.right),
            float(ref_ds.bounds.top),
        ]

    scale = min(1.0, float(safe_max) / float(max(ref_w, ref_h)))
    out_w = max(1, int(round(ref_w * scale)))
    out_h = max(1, int(round(ref_h * scale)))
    preview_tf = ref_tf @ Affine.scale(float(ref_w) / float(out_w), float(ref_h) / float(out_h))

    t1_png = _render_rgb_preview(t1, ref_crs, preview_tf, out_w, out_h) if t1 is not None else None
    t2_png = _render_rgb_preview(t2, ref_crs, preview_tf, out_w, out_h) if t2 is not None else None
    prob_png: Optional[str] = None
    prob_stats: Optional[dict[str, float]] = None
    if prob is not None:
        prob_png, prob_stats = _render_prob_preview(prob, ref_crs, preview_tf, out_w, out_h)

    total_patches = 0
    total_area_m2 = 0.0
    truncated = False
    patches: list[dict[str, Any]] = []
    if gpkg is not None:
        total_patches, total_area_m2, truncated, patches = _extract_normalized_patches(
            gpkg, ref_crs, preview_tf, out_w, out_h
        )

    return {
        "width": out_w,
        "height": out_h,
        "source_width": ref_w,
        "source_height": ref_h,
        "crs": ref_crs_str,
        "bounds": ref_bounds,
        "sources": {
            "t1": str(t1) if t1 is not None else None,
            "t2": str(t2) if t2 is not None else None,
            "prob_map": str(prob) if prob is not None else None,
            "gpkg": str(gpkg) if gpkg is not None else None,
        },
        "t1_png": t1_png,
        "t2_png": t2_png,
        "prob_png": prob_png,
        "prob_stats": prob_stats,
        "total_patches": total_patches,
        "total_area_m2": total_area_m2,
        "patches_truncated": truncated,
        "max_preview_patches": _MAX_PREVIEW_PATCHES,
        "patches": patches,
    }
