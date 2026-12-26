"""Metric-area vectorization, topology repair, and attribute extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyproj
import rasterio
import shapely
from rasterio.features import geometry_mask, rasterize, shapes as raster_shapes, sieve as raster_sieve
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import transform as window_transform
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

from orthoweave.schemas.model_spec import PostprocessSpec
from orthoweave.tiling.weaver import PROB_NODATA

# Strictly disable PROJ network access for 100% offline-first operation.
pyproj.network.set_network_enabled(False)


@dataclass(frozen=True)
class DetectedPatch:
    """Validated vector detection patch in the output CRS with metric attributes."""

    patch_id: int
    geometry: BaseGeometry
    area_m2: float
    centroid_lon: float
    centroid_lat: float
    mean_prob: float
    max_prob: float


def _derive_utm_epsg(lon: float, lat: float) -> int:
    """Derive the local WGS84 UTM (or polar UPS) EPSG code from (lon, lat)."""
    if lat >= 84.0:
        return 32661
    if lat <= -80.0:
        return 32761
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 if lat >= 0.0 else 32700) + zone


def derive_utm_crs(lon: float, lat: float) -> pyproj.CRS:
    """Derive the local WGS84 UTM (or polar UPS) CRS from (lon, lat)."""
    return pyproj.CRS.from_epsg(_derive_utm_epsg(lon, lat))


def _extract_polygonal(geom: BaseGeometry) -> Optional[BaseGeometry]:
    """Repair invalid topology and keep only non-empty Polygon/MultiPolygon parts."""
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.is_empty:
        return None

    polys: list[Polygon] = []

    def _collect(g: BaseGeometry) -> None:
        if g.is_empty:
            return
        gtype = g.geom_type
        if gtype == "Polygon":
            if g.area > 0.0:
                polys.append(g)
        elif gtype in ("MultiPolygon", "GeometryCollection"):
            for part in g.geoms:
                _collect(part)

    _collect(geom)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    return MultiPolygon(polys)


def _split_polygons(geom: BaseGeometry) -> list[Polygon]:
    repaired = _extract_polygonal(geom)
    if repaired is None:
        return []
    if repaired.geom_type == "Polygon":
        return [repaired]
    return list(repaired.geoms)


def _split_valid_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Split an already-validated geometry into positive-area Polygons."""
    if geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        return [geom] if geom.area > 0.0 else []
    polys: list[Polygon] = []
    if gtype in ("MultiPolygon", "GeometryCollection"):
        for part in geom.geoms:
            if part.is_empty:
                continue
            ptype = part.geom_type
            if ptype == "Polygon":
                if part.area > 0.0:
                    polys.append(part)
            elif ptype in ("MultiPolygon", "GeometryCollection"):
                polys.extend(_split_valid_polygons(part))
    return polys


def _fill_small_holes(geom: BaseGeometry, min_hole_area_m2: float) -> BaseGeometry:
    if min_hole_area_m2 <= 0.0:
        return geom

    def _clean_poly(p: Polygon) -> Polygon:
        kept_interiors = [
            ring for ring in p.interiors if Polygon(ring).area >= min_hole_area_m2
        ]
        return Polygon(p.exterior, kept_interiors)

    if geom.geom_type == "Polygon":
        return _clean_poly(geom)
    if geom.geom_type == "MultiPolygon":
        return MultiPolygon([_clean_poly(p) for p in geom.geoms])
    return geom


def _is_valid_prob_mask(chunk: np.ndarray, nodata: float) -> np.ndarray:
    finite = np.isfinite(chunk)
    if np.isnan(nodata):
        return finite
    return finite & (chunk != nodata)


def _ring_bbox_and_area(ring: list[tuple[float, float]] | list[list[float]]) -> tuple[float, float, float, float, float]:
    """Compute (minx, miny, maxx, maxy, shoelace_area) directly from a GeoJSON ring."""
    n = len(ring)
    if n < 3:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    x0, y0 = ring[0]
    minx = maxx = x0
    miny = maxy = y0
    acc = 0.0
    px, py = x0, y0
    for i in range(1, n):
        cx, cy = ring[i]
        if cx < minx:
            minx = cx
        elif cx > maxx:
            maxx = cx
        if cy < miny:
            miny = cy
        elif cy > maxy:
            maxy = cy
        acc += px * cy - cx * py
        px, py = cx, cy
    if px != x0 or py != y0:
        acc += px * y0 - x0 * py
    return (minx, miny, maxx, maxy, 0.5 * abs(acc))


def _estimate_max_pixel_area_m2(
    src: rasterio.DatasetReader,
    raster_crs: pyproj.CRS,
    raster_epsg: Optional[int],
    to_wgs84: Optional[pyproj.Transformer],
) -> Optional[float]:
    """Return a conservative upper bound for single-pixel area in square meters.

    Used strictly for early rejection of tiny interior specks; surviving patches
    always compute exact UTM metric area.
    """
    a, b, c, d, e, f = src.transform[:6]
    plane_area = abs(a * e - b * d)
    if plane_area <= 0.0 or not math.isfinite(plane_area):
        return None

    h = float(src.height)
    w = float(src.width)
    # Sample center + corners to detect UTM-same-zone fast bound.
    sample_px = [(0.5 * w, 0.5 * h), (0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
    sx = np.array([a * px + b * py + c for px, py in sample_px], dtype=np.float64)
    sy = np.array([d * px + e * py + f for px, py in sample_px], dtype=np.float64)
    if to_wgs84 is not None:
        lons, lats = to_wgs84.transform(sx, sy)
    else:
        lons, lats = sx, sy

    epsgs = [_derive_utm_epsg(float(lo), float(la)) for lo, la in zip(lons, lats)]
    if not all(np.isfinite(lons)) or not all(np.isfinite(lats)):
        return None

    if raster_epsg is not None and all(ep == raster_epsg for ep in epsgs):
        # Exact metric grid in the matching WGS84 UTM zone; tiny slack for float rounding.
        return plane_area * 1.001

    # Non-matching or geographic CRS: project unit pixel quads at each sample point.
    max_area = 0.0
    for (px, py), ep in zip(sample_px, epsgs):
        utm_crs = pyproj.CRS.from_epsg(ep)
        tr = pyproj.Transformer.from_crs(raster_crs, utm_crs, always_xy=True)
        cx_arr = np.array([px, px + 1.0, px + 1.0, px], dtype=np.float64)
        cy_arr = np.array([py, py, py + 1.0, py + 1.0], dtype=np.float64)
        wx = a * cx_arr + b * cy_arr + c
        wy = d * cx_arr + e * cy_arr + f
        ux, uy = tr.transform(wx, wy)
        if not (np.all(np.isfinite(ux)) and np.all(np.isfinite(uy))):
            return None
        quad = Polygon(zip(ux.tolist(), uy.tolist()))
        qa = float(quad.area)
        if qa > max_area:
            max_area = qa

    if max_area <= 0.0:
        return None
    # Conservative 15% safety margin for geographic/cross-CRS distortion.
    return max_area * 1.15


def _read_clamped_window(
    src: rasterio.DatasetReader,
    bounds: tuple[float, float, float, float],
    pad_pixels: int = 1,
) -> Optional[tuple[Window, np.ndarray, rasterio.Affine]]:
    raw = window_from_bounds(*bounds, transform=src.transform)
    c0 = max(0, int(math.floor(raw.col_off)) - pad_pixels)
    r0 = max(0, int(math.floor(raw.row_off)) - pad_pixels)
    c1 = min(int(src.width), int(math.ceil(raw.col_off + raw.width)) + pad_pixels)
    r1 = min(int(src.height), int(math.ceil(raw.row_off + raw.height)) + pad_pixels)
    if c1 <= c0 or r1 <= r0:
        return None
    win = Window(c0, r0, c1 - c0, r1 - r0)
    data = src.read(1, window=win)
    win_tf = window_transform(win, src.transform)
    return win, np.asarray(data, dtype=np.float32), win_tf


def _compute_prob_stats(
    geom: BaseGeometry,
    data: np.ndarray,
    win_tf: rasterio.Affine,
    nodata: float,
) -> Optional[tuple[float, float]]:
    inside = geometry_mask(
        [geom],
        out_shape=data.shape,
        transform=win_tf,
        invert=True,
        all_touched=False,
    )
    valid = _is_valid_prob_mask(data, nodata) & inside
    if not np.any(valid):
        # Fallback to all_touched for sub-pixel sliver polygons produced by simplification.
        inside = geometry_mask(
            [geom],
            out_shape=data.shape,
            transform=win_tf,
            invert=True,
            all_touched=True,
        )
        valid = _is_valid_prob_mask(data, nodata) & inside
    if not np.any(valid):
        return None
    vals = data[valid]
    return float(np.mean(vals)), float(np.max(vals))


def _choose_label_dtype(count: int):
    if count < 32767:
        return np.int16
    if count < 2_000_000:
        return np.int32
    return np.int64


def _compute_batch_prob_stats(
    src: rasterio.DatasetReader,
    geoms: list[BaseGeometry],
    nodata: float,
    chunk_size: int,
    *,
    geo_dicts: Optional[list[dict]] = None,
    single_rasterize: bool = False,
) -> list[Optional[tuple[float, float]]]:
    """Compute exact (mean_prob, max_prob) for all patches in one chunked raster pass."""
    n = len(geoms)
    if n == 0:
        return []

    stats_chunk = max(64, min(chunk_size, 1024))
    label_dtype = _choose_label_dtype(n)
    counts = np.zeros(n + 1, dtype=np.int64)
    sums = np.zeros(n + 1, dtype=np.float64)
    maxs = np.full(n + 1, -np.inf, dtype=np.float32)

    height, width = int(src.height), int(src.width)
    tf = src.transform
    # Pre-serialize GeoJSON dicts once so multi-tile rasterize avoids repeated conversion.
    dicts = geo_dicts if geo_dicts is not None else [g.__geo_interface__ for g in geoms]

    if single_rasterize:
        labels_full = rasterize(
            [(d, i + 1) for i, d in enumerate(dicts)],
            out_shape=(height, width),
            transform=tf,
            fill=0,
            dtype=label_dtype,
            all_touched=False,
        )
        for r0 in range(0, height, stats_chunk):
            win_h = min(stats_chunk, height - r0)
            for c0 in range(0, width, stats_chunk):
                win_w = min(stats_chunk, width - c0)
                lab_win = labels_full[r0 : r0 + win_h, c0 : c0 + win_w]
                if not np.any(lab_win):
                    continue
                win = Window(c0, r0, win_w, win_h)
                chunk = np.asarray(src.read(1, window=win), dtype=np.float32)
                active = _is_valid_prob_mask(chunk, nodata) & (lab_win > 0)
                if not np.any(active):
                    del chunk, active
                    continue
                act_labels = lab_win[active]
                act_vals = chunk[active]
                counts += np.bincount(act_labels, minlength=n + 1)
                sums += np.bincount(act_labels, weights=act_vals, minlength=n + 1)
                np.maximum.at(maxs, act_labels, act_vals)
                del chunk, active, act_labels, act_vals
        del labels_full
    else:
        tree = shapely.STRtree(geoms)
        for r0 in range(0, height, stats_chunk):
            win_h = min(stats_chunk, height - r0)
            for c0 in range(0, width, stats_chunk):
                win_w = min(stats_chunk, width - c0)
                win = Window(c0, r0, win_w, win_h)
                win_tf = window_transform(win, tf)
                x0, y0 = win_tf @ (0, 0)
                x1, y1 = win_tf @ (win_w, win_h)
                win_box = shapely.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

                hit_indices = tree.query(win_box, predicate="intersects")
                if len(hit_indices) == 0:
                    continue

                chunk = np.asarray(src.read(1, window=win), dtype=np.float32)
                valid_mask = _is_valid_prob_mask(chunk, nodata)
                if not np.any(valid_mask):
                    del chunk, valid_mask
                    continue

                shapes_iter = [(dicts[int(i)], int(i) + 1) for i in hit_indices]
                labels = rasterize(
                    shapes_iter,
                    out_shape=(win_h, win_w),
                    transform=win_tf,
                    fill=0,
                    dtype=label_dtype,
                    all_touched=False,
                )

                active = valid_mask & (labels > 0)
                if not np.any(active):
                    del chunk, valid_mask, labels, active
                    continue

                act_labels = labels[active]
                act_vals = chunk[active]
                counts += np.bincount(act_labels, minlength=n + 1)
                sums += np.bincount(act_labels, weights=act_vals, minlength=n + 1)
                np.maximum.at(maxs, act_labels, act_vals)
                del chunk, valid_mask, labels, active, act_labels, act_vals

    results: list[Optional[tuple[float, float]]] = [None] * n
    for i in range(n):
        cnt = int(counts[i + 1])
        if cnt > 0:
            results[i] = (float(sums[i + 1] / cnt), float(maxs[i + 1]))
        else:
            # Fallback to all_touched for sub-pixel sliver polygons produced by simplification.
            win_pack = _read_clamped_window(src, geoms[i].bounds, pad_pixels=1)
            if win_pack is not None:
                _, local_data, local_tf = win_pack
                results[i] = _compute_prob_stats(geoms[i], local_data, local_tf, nodata)
    return results


def _polygonize_chunk_fast(
    fg: np.ndarray,
    pixel_tf: rasterio.Affine,
    *,
    c0: int,
    r0: int,
    chunk_size: int,
    height: int,
    width: int,
    min_pixels_conservative: float,
) -> tuple[list[Polygon], list[Polygon]]:
    """Extract interior survivors (skipping union) and seam-touching polygons."""
    interior_polys: list[Polygon] = []
    seam_polys: list[Polygon] = []
    check_top = r0 > 0
    check_bottom = r0 + chunk_size < height
    check_left = c0 > 0
    check_right = c0 + chunk_size < width
    top_edge = float(r0 + 1)
    bottom_edge = float(r0 + chunk_size)
    left_edge = float(c0 + 1)
    right_edge = float(c0 + chunk_size)

    for geom_dict, val in raster_shapes(fg, mask=(fg == 1), transform=pixel_tf):
        if val != 1:
            continue
        coords = geom_dict["coordinates"]
        minx, miny, maxx, maxy, ext_area_px = _ring_bbox_and_area(coords[0])
        touches_seam = (
            (check_top and miny <= top_edge)
            or (check_bottom and maxy >= bottom_edge)
            or (check_left and minx <= left_edge)
            or (check_right and maxx >= right_edge)
        )

        # Zero-false-drop pre-filter for interior polygons completely inside one chunk.
        if not touches_seam and min_pixels_conservative > 0.0:
            bbox_area = (maxx - minx) * (maxy - miny)
            if bbox_area < min_pixels_conservative or ext_area_px < min_pixels_conservative:
                continue

        geom = shape(geom_dict)
        if not geom.is_valid:
            repaired = _extract_polygonal(geom)
            if repaired is None:
                continue
            parts = _split_valid_polygons(repaired)
        else:
            parts = _split_valid_polygons(geom)

        if touches_seam:
            seam_polys.extend(parts)
        else:
            interior_polys.extend(parts)

    return interior_polys, seam_polys


def extract_and_filter_patches(
    prob_map_path: str | Path,
    post_spec: PostprocessSpec,
    *,
    chunk_size: int = 2048,
) -> list[DetectedPatch]:
    """Stream-vectorize prob_map.tif, repair topology, filter by true UTM area_m2."""
    path = Path(prob_map_path)
    threshold = float(post_spec.threshold)
    min_area = float(post_spec.min_area_sqm)
    max_area = float(post_spec.max_area_sqm) if post_spec.max_area_sqm is not None else None
    simplify_m = float(post_spec.simplify_tolerance_m)
    hole_fill_m2 = float(post_spec.hole_fill_area_sqm)

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"Probability map has no CRS: {path}")

        nodata = float(src.nodata) if src.nodata is not None else PROB_NODATA
        raster_crs = pyproj.CRS.from_wkt(src.crs.to_wkt())
        raster_epsg = raster_crs.to_epsg()
        wgs84_crs = pyproj.CRS.from_epsg(4326)
        to_wgs84 = (
            None
            if raster_crs.equals(wgs84_crs)
            else pyproj.Transformer.from_crs(raster_crs, wgs84_crs, always_xy=True)
        )

        # Conservative minimum pixel count for safe early rejection of interior specks.
        min_pixels_conservative = 0.0
        if min_area > 0.0:
            max_px_area = _estimate_max_pixel_area_m2(src, raster_crs, raster_epsg, to_wgs84)
            if max_px_area is not None and max_px_area > 0.0:
                min_pixels_conservative = (min_area / max_px_area) * 0.999

        # Stage 3a: Integer-pixel vectorization + noise elimination + invalid-region index.
        # For bounded scenes (<= 8M px, uint8 bitmap <= 8 MB) with hole_fill disabled,
        # stream-build only the 1-byte fg mask in bounded chunks and run GDAL C++ sieve
        # (`fg &= sieve(fg)`) so tiny specks disappear without touching holes or chunk seams.
        # Larger scenes stream strictly chunk-by-chunk and union only seam-touching polygons.
        interior_pixel_polys: list[Polygon] = []
        seam_pixel_polys: list[Polygon] = []
        invalid_pixel_polys: list[Polygon] = []
        inv_full: Optional[np.ndarray] = None
        candidates: list[Polygon] = []
        height, width = int(src.height), int(src.width)
        sieve_size = int(math.floor(min_pixels_conservative)) if min_pixels_conservative >= 2.0 else 0
        use_sieve_bitmap = (
            hole_fill_m2 == 0.0
            and sieve_size >= 2
            and (height * width) <= 8_000_000
        )

        if use_sieve_bitmap:
            read_step = max(64, min(chunk_size, 1024))
            fg_full = np.zeros((height, width), dtype=np.uint8)
            if simplify_m > 0.0:
                inv_full = np.zeros((height, width), dtype=np.uint8)
            for r0 in range(0, height, read_step):
                core_h = min(read_step, height - r0)
                for c0 in range(0, width, read_step):
                    core_w = min(read_step, width - c0)
                    win = Window(c0, r0, core_w, core_h)
                    chunk = np.asarray(src.read(1, window=win), dtype=np.float32)
                    valid_mask = _is_valid_prob_mask(chunk, nodata)
                    fg_full[r0 : r0 + core_h, c0 : c0 + core_w] = (
                        valid_mask & (chunk >= threshold)
                    )
                    if inv_full is not None:
                        inv_full[r0 : r0 + core_h, c0 : c0 + core_w] = ~valid_mask
                    del chunk, valid_mask

            if np.any(fg_full):
                # Bitwise AND guarantees sieve never fills any background/cloud hole.
                sieved = raster_sieve(fg_full, size=sieve_size, connectivity=4)
                fg_full &= sieved
                del sieved
                if np.any(fg_full):
                    # Polygonize directly in world coordinates to avoid redundant transform pass.
                    for gd, v in raster_shapes(
                        fg_full,
                        mask=(fg_full == 1),
                        transform=src.transform,
                    ):
                        if v != 1:
                            continue
                        geom = shape(gd)
                        if not geom.is_valid:
                            repaired = _extract_polygonal(geom)
                            if repaired is not None:
                                candidates.extend(_split_valid_polygons(repaired))
                        else:
                            candidates.extend(_split_valid_polygons(geom))
            del fg_full
            if not candidates:
                del inv_full
                return []
        else:
            for r0 in range(0, height, chunk_size):
                core_h = min(chunk_size, height - r0)
                win_h = min(chunk_size + 1, height - r0)
                for c0 in range(0, width, chunk_size):
                    core_w = min(chunk_size, width - c0)
                    win_w = min(chunk_size + 1, width - c0)
                    win = Window(c0, r0, win_w, win_h)
                    chunk = np.asarray(src.read(1, window=win), dtype=np.float32)
                    valid_mask = _is_valid_prob_mask(chunk, nodata)
                    pixel_tf = rasterio.Affine(1.0, 0.0, float(c0), 0.0, 1.0, float(r0))

                    fg = (valid_mask & (chunk >= threshold)).astype(np.uint8)
                    if np.any(fg):
                        inter_p, seam_p = _polygonize_chunk_fast(
                            fg,
                            pixel_tf,
                            c0=c0,
                            r0=r0,
                            chunk_size=chunk_size,
                            height=height,
                            width=width,
                            min_pixels_conservative=min_pixels_conservative,
                        )
                        interior_pixel_polys.extend(inter_p)
                        seam_pixel_polys.extend(seam_p)

                    # Collect invalid/cloud polygons once on non-overlapping core chunks when simplifying.
                    if simplify_m > 0.0:
                        valid_core = valid_mask[:core_h, :core_w]
                        if not np.all(valid_core):
                            inv_u8 = (~valid_core).astype(np.uint8)
                            for gd, v in raster_shapes(inv_u8, mask=(inv_u8 == 1), transform=pixel_tf):
                                if v == 1:
                                    ig = shape(gd)
                                    invalid_pixel_polys.extend(
                                        _split_polygons(ig) if not ig.is_valid else _split_valid_polygons(ig)
                                    )
                            del inv_u8
                    del chunk, valid_mask, fg

            # Merge only seam-touching polygons across chunk boundaries.
            pixel_candidates: list[Polygon] = interior_pixel_polys
            if seam_pixel_polys:
                merged_seam = shapely.unary_union(seam_pixel_polys)
                for sp in _split_polygons(merged_seam):
                    if min_pixels_conservative > 0.0 and float(sp.area) < min_pixels_conservative:
                        continue
                    pixel_candidates.append(sp)
                del merged_seam
            seam_pixel_polys.clear()

            if not pixel_candidates:
                return []

            a, b, c, d, e, f = src.transform[:6]

            def _pix_to_world(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return (a * x + b * y + c, d * x + e * y + f)

            # Vectorized batch affine transformation from pixel coords to world CRS.
            cand_arr = shapely.transform(
                np.array(pixel_candidates, dtype=object),
                _pix_to_world,
                interleaved=False,
            )
            pixel_candidates.clear()
            for wg in cand_arr:
                if wg.is_empty:
                    continue
                if not wg.is_valid:
                    candidates.extend(_split_polygons(wg))
                else:
                    candidates.extend(_split_valid_polygons(wg))
            del cand_arr
            if not candidates:
                return []

        # Build STRtree for chunked invalid/cloud polygons (used only on non-sieve path).
        invalid_world_polys: list[Polygon] = []
        invalid_tree: Optional[shapely.STRtree] = None
        if not use_sieve_bitmap and simplify_m > 0.0 and invalid_pixel_polys:
            a, b, c, d, e, f = src.transform[:6]

            def _inv_to_world(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return (a * x + b * y + c, d * x + e * y + f)

            inv_arr = shapely.transform(
                np.array(invalid_pixel_polys, dtype=object),
                _inv_to_world,
                interleaved=False,
            )
            invalid_pixel_polys.clear()
            for ig in inv_arr:
                if ig.is_empty:
                    continue
                if not ig.is_valid:
                    invalid_world_polys.extend(_split_polygons(ig))
                else:
                    invalid_world_polys.extend(_split_valid_polygons(ig))
            del inv_arr
            if invalid_world_polys:
                invalid_tree = shapely.STRtree(invalid_world_polys)

        # Batch-derive local UTM EPSG for every surviving candidate.
        centroids = shapely.centroid(np.array(candidates, dtype=object))
        cx_arr = shapely.get_x(centroids)
        cy_arr = shapely.get_y(centroids)
        if to_wgs84 is not None:
            lons_arr, lats_arr = to_wgs84.transform(cx_arr, cy_arr)
        else:
            lons_arr, lats_arr = cx_arr, cy_arr

        to_utm_cache: dict[int, pyproj.Transformer] = {}
        from_utm_cache: dict[int, pyproj.Transformer] = {}
        utm_to_wgs84_cache: dict[int, pyproj.Transformer] = {}

        def _get_utm_transformers(
            utm_epsg: int,
        ) -> tuple[pyproj.Transformer, pyproj.Transformer, pyproj.Transformer]:
            if utm_epsg not in to_utm_cache:
                utm_crs = pyproj.CRS.from_epsg(utm_epsg)
                to_utm_cache[utm_epsg] = pyproj.Transformer.from_crs(
                    raster_crs, utm_crs, always_xy=True
                )
                from_utm_cache[utm_epsg] = pyproj.Transformer.from_crs(
                    utm_crs, raster_crs, always_xy=True
                )
                utm_to_wgs84_cache[utm_epsg] = pyproj.Transformer.from_crs(
                    utm_crs, wgs84_crs, always_xy=True
                )
            return (
                to_utm_cache[utm_epsg],
                from_utm_cache[utm_epsg],
                utm_to_wgs84_cache[utm_epsg],
            )

        # Stage 3b: Exact UTM area filtering, simplification, and zero-leakage NoData clipping.
        # Keep (out_geom, utm_geom, area_m2, utm_epsg, is_utm_fast).
        pre_clip: list[tuple[BaseGeometry, BaseGeometry, float, int, bool]] = []
        for idx, poly in enumerate(candidates):
            utm_epsg = _derive_utm_epsg(float(lons_arr[idx]), float(lats_arr[idx]))
            is_utm_fast = raster_epsg is not None and raster_epsg == utm_epsg

            if is_utm_fast:
                utm_geom: Optional[BaseGeometry] = poly
                to_utm = None
                from_utm = None
            else:
                to_utm, from_utm, _ = _get_utm_transformers(utm_epsg)
                utm_geom = _extract_polygonal(
                    shapely.transform(poly, to_utm.transform, interleaved=False)
                )
            if utm_geom is None:
                continue

            if hole_fill_m2 > 0.0:
                utm_geom = _extract_polygonal(_fill_small_holes(utm_geom, hole_fill_m2))
                if utm_geom is None:
                    continue

            area_m2 = float(utm_geom.area)
            if area_m2 < min_area or (max_area is not None and area_m2 > max_area):
                continue

            if simplify_m > 0.0:
                utm_geom = _extract_polygonal(
                    utm_geom.simplify(simplify_m, preserve_topology=True)
                )
                if utm_geom is None:
                    continue
                area_m2 = float(utm_geom.area)
                if area_m2 < min_area or (max_area is not None and area_m2 > max_area):
                    continue

            if is_utm_fast:
                out_geom: Optional[BaseGeometry] = utm_geom
            else:
                assert from_utm is not None
                out_geom = _extract_polygonal(
                    shapely.transform(utm_geom, from_utm.transform, interleaved=False)
                )
            if out_geom is None:
                continue

            # Guard against simplified edges intruding into adjacent NoData/cloud pixels
            # (chunked path clips inline; bitmap path batch-discovers touched cloud pixels below).
            if invalid_tree is not None:
                hit_inv = invalid_tree.query(out_geom, predicate="intersects")
                if len(hit_inv) > 0:
                    hit_arr = np.array([invalid_world_polys[int(j)] for j in hit_inv], dtype=object)
                    overlap_mask = shapely.relate_pattern(out_geom, hit_arr, "2********")
                    if np.any(overlap_mask):
                        intruding = hit_arr[overlap_mask]
                        inv_union = (
                            intruding[0]
                            if len(intruding) == 1
                            else shapely.union_all(intruding)
                        )
                        clipped = _extract_polygonal(out_geom.difference(inv_union))
                        if clipped is None:
                            continue
                        out_geom = clipped
                        if is_utm_fast:
                            utm_geom = out_geom
                        else:
                            assert to_utm is not None
                            utm_geom = _extract_polygonal(
                                shapely.transform(out_geom, to_utm.transform, interleaved=False)
                            )
                            if utm_geom is None:
                                continue
                        area_m2 = float(utm_geom.area)
                        if area_m2 < min_area or (max_area is not None and area_m2 > max_area):
                            continue

            if not out_geom.is_valid:
                out_geom = _extract_polygonal(out_geom)
                if out_geom is None:
                    continue

            pre_clip.append((out_geom, utm_geom, area_m2, utm_epsg, is_utm_fast))

        if not pre_clip:
            del inv_full
            return []

        cached_geo_dicts: Optional[list[dict]] = None
        if use_sieve_bitmap:
            cached_geo_dicts = [item[0].__geo_interface__ for item in pre_clip]

            # Pinpoint only the cloud/NoData pixels actually touched by simplified polygons.
            if inv_full is not None and simplify_m > 0.0 and np.any(inv_full):
                lab_touch = rasterize(
                    [(d, i + 1) for i, d in enumerate(cached_geo_dicts)],
                    out_shape=(height, width),
                    transform=src.transform,
                    fill=0,
                    dtype=_choose_label_dtype(len(pre_clip)),
                    all_touched=True,
                )
                touched_inv = ((inv_full == 1) & (lab_touch > 0)).astype(np.uint8)
                del lab_touch, inv_full
                inv_full = None

                if np.any(touched_inv):
                    t_inv_polys: list[Polygon] = []
                    for gd, v in raster_shapes(
                        touched_inv, mask=(touched_inv == 1), transform=src.transform
                    ):
                        if v == 1:
                            ig = shape(gd)
                            t_inv_polys.extend(
                                _split_polygons(ig) if not ig.is_valid else _split_valid_polygons(ig)
                            )
                    del touched_inv
                    if t_inv_polys:
                        t_inv_tree = shapely.STRtree(t_inv_polys)
                        kept_items: list[tuple[BaseGeometry, BaseGeometry, float, int, bool]] = []
                        kept_dicts: list[dict] = []
                        for i, (out_geom, utm_geom, area_m2, utm_epsg, is_utm_fast) in enumerate(pre_clip):
                            g_dict = cached_geo_dicts[i]
                            hits = t_inv_tree.query(out_geom, predicate="intersects")
                            if len(hits) > 0:
                                hit_arr = np.array([t_inv_polys[int(j)] for j in hits], dtype=object)
                                ov = shapely.relate_pattern(out_geom, hit_arr, "2********")
                                if np.any(ov):
                                    intr = hit_arr[ov]
                                    inv_u = intr[0] if len(intr) == 1 else shapely.union_all(intr)
                                    clipped = _extract_polygonal(out_geom.difference(inv_u))
                                    if clipped is None:
                                        continue
                                    out_geom = clipped
                                    if is_utm_fast:
                                        utm_geom = out_geom
                                    else:
                                        to_utm, _, _ = _get_utm_transformers(utm_epsg)
                                        utm_geom = _extract_polygonal(
                                            shapely.transform(out_geom, to_utm.transform, interleaved=False)
                                        )
                                        if utm_geom is None:
                                            continue
                                    area_m2 = float(utm_geom.area)
                                    if area_m2 < min_area or (max_area is not None and area_m2 > max_area):
                                        continue
                                    if not out_geom.is_valid:
                                        out_geom = _extract_polygonal(out_geom)
                                        if out_geom is None:
                                            continue
                                    g_dict = out_geom.__geo_interface__
                            kept_items.append((out_geom, utm_geom, area_m2, utm_epsg, is_utm_fast))
                            kept_dicts.append(g_dict)
                        pre_clip = kept_items
                        cached_geo_dicts = kept_dicts
                        del t_inv_polys, t_inv_tree
                else:
                    del touched_inv
            elif inv_full is not None:
                del inv_full
                inv_full = None

        if not pre_clip:
            return []

        survivors = [(it[0], it[1], it[2], it[3]) for it in pre_clip]

        # Stage 3c: Vectorized prob stats (single rasterize for bounded scenes, chunked otherwise).
        surv_out_geoms = [s[0] for s in survivors]
        stats_list = _compute_batch_prob_stats(
            src,
            surv_out_geoms,
            nodata,
            chunk_size,
            geo_dicts=cached_geo_dicts,
            single_rasterize=use_sieve_bitmap,
        )
        del cached_geo_dicts

    # Batch-compute WGS84 centroids grouped by UTM EPSG.
    n_surv = len(survivors)
    c_lons = np.zeros(n_surv, dtype=np.float64)
    c_lats = np.zeros(n_surv, dtype=np.float64)
    groups: dict[int, list[int]] = {}
    for i, (_, _, _, ep) in enumerate(survivors):
        groups.setdefault(ep, []).append(i)

    for ep, idxs in groups.items():
        if ep not in utm_to_wgs84_cache:
            utm_crs = pyproj.CRS.from_epsg(ep)
            utm_to_wgs84_cache[ep] = pyproj.Transformer.from_crs(
                utm_crs, wgs84_crs, always_xy=True
            )
        tr = utm_to_wgs84_cache[ep]
        grp_centroids = shapely.centroid(np.array([survivors[i][1] for i in idxs], dtype=object))
        ux = shapely.get_x(grp_centroids)
        uy = shapely.get_y(grp_centroids)
        gx, gy = tr.transform(ux, uy)
        for pos, orig_idx in enumerate(idxs):
            c_lons[orig_idx] = float(gx[pos])
            c_lats[orig_idx] = float(gy[pos])

    collected: list[DetectedPatch] = []
    for i, (out_geom, _, area_m2, _) in enumerate(survivors):
        st = stats_list[i]
        if st is None:
            continue
        mean_prob, max_prob = st
        collected.append(
            DetectedPatch(
                patch_id=0,
                geometry=out_geom,
                area_m2=area_m2,
                centroid_lon=float(c_lons[i]),
                centroid_lat=float(c_lats[i]),
                mean_prob=mean_prob,
                max_prob=max_prob,
            )
        )

    collected.sort(key=lambda p: (-p.area_m2, p.centroid_lat, p.centroid_lon))
    return [
        DetectedPatch(
            patch_id=i,
            geometry=p.geometry,
            area_m2=p.area_m2,
            centroid_lon=p.centroid_lon,
            centroid_lat=p.centroid_lat,
            mean_prob=p.mean_prob,
            max_prob=p.max_prob,
        )
        for i, p in enumerate(collected, start=1)
    ]
