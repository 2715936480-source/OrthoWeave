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
from rasterio.features import geometry_mask, shapes as raster_shapes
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


def derive_utm_crs(lon: float, lat: float) -> pyproj.CRS:
    """Derive the local WGS84 UTM (or polar UPS) CRS from (lon, lat)."""
    if lat >= 84.0:
        return pyproj.CRS.from_epsg(32661)
    if lat <= -80.0:
        return pyproj.CRS.from_epsg(32761)
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat >= 0.0 else 32700) + zone
    return pyproj.CRS.from_epsg(epsg)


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
        wgs84_crs = pyproj.CRS.from_epsg(4326)

        # Vectorize in exact integer pixel coordinates with 1-px chunk overlap so
        # connected components spanning chunk lines merge with zero floating-point ULP gaps.
        raw_pixel_polys: list[Polygon] = []
        height, width = int(src.height), int(src.width)
        for r0 in range(0, height, chunk_size):
            win_h = min(chunk_size + 1, height - r0)
            for c0 in range(0, width, chunk_size):
                win_w = min(chunk_size + 1, width - c0)
                win = Window(c0, r0, win_w, win_h)
                chunk = np.asarray(src.read(1, window=win), dtype=np.float32)
                valid_mask = _is_valid_prob_mask(chunk, nodata)
                fg = (valid_mask & (chunk >= threshold)).astype(np.uint8)
                if not np.any(fg):
                    continue
                pixel_tf = rasterio.Affine(1.0, 0.0, float(c0), 0.0, 1.0, float(r0))
                for geom_dict, val in raster_shapes(fg, mask=(fg == 1), transform=pixel_tf):
                    if val != 1:
                        continue
                    repaired = _extract_polygonal(shape(geom_dict))
                    if repaired is not None:
                        raw_pixel_polys.extend(_split_polygons(repaired))

        if not raw_pixel_polys:
            return []

        merged_pixel = shapely.unary_union(raw_pixel_polys)
        pixel_candidates = _split_polygons(merged_pixel)
        if not pixel_candidates:
            return []

        a, b, c, d, e, f = src.transform[:6]

        def _pix_to_world(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (a * x + b * y + c, d * x + e * y + f)

        candidates: list[Polygon] = []
        for pix_poly in pixel_candidates:
            world_geom = _extract_polygonal(
                shapely.transform(pix_poly, _pix_to_world, interleaved=False)
            )
            if world_geom is not None:
                candidates.extend(_split_polygons(world_geom))
        if not candidates:
            return []

        to_wgs84 = (
            None
            if raster_crs.equals(wgs84_crs)
            else pyproj.Transformer.from_crs(raster_crs, wgs84_crs, always_xy=True)
        )
        to_utm_cache: dict[int, pyproj.Transformer] = {}
        from_utm_cache: dict[int, pyproj.Transformer] = {}
        utm_to_wgs84_cache: dict[int, pyproj.Transformer] = {}

        def _get_utm_transformers(
            utm_crs: pyproj.CRS,
        ) -> tuple[pyproj.Transformer, pyproj.Transformer, pyproj.Transformer]:
            epsg = utm_crs.to_epsg()
            assert epsg is not None
            if epsg not in to_utm_cache:
                to_utm_cache[epsg] = pyproj.Transformer.from_crs(
                    raster_crs, utm_crs, always_xy=True
                )
                from_utm_cache[epsg] = pyproj.Transformer.from_crs(
                    utm_crs, raster_crs, always_xy=True
                )
                utm_to_wgs84_cache[epsg] = pyproj.Transformer.from_crs(
                    utm_crs, wgs84_crs, always_xy=True
                )
            return (
                to_utm_cache[epsg],
                from_utm_cache[epsg],
                utm_to_wgs84_cache[epsg],
            )

        collected: list[DetectedPatch] = []
        for poly in candidates:
            c0_pt = poly.centroid
            if to_wgs84 is not None:
                lon0, lat0 = to_wgs84.transform(float(c0_pt.x), float(c0_pt.y))
            else:
                lon0, lat0 = float(c0_pt.x), float(c0_pt.y)

            utm_crs = derive_utm_crs(lon0, lat0)
            to_utm, from_utm, utm_to_wgs84 = _get_utm_transformers(utm_crs)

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

            out_geom = _extract_polygonal(
                shapely.transform(utm_geom, from_utm.transform, interleaved=False)
            )
            if out_geom is None:
                continue

            # Guard against simplified edges intruding into adjacent NoData black borders.
            win_pack = _read_clamped_window(src, out_geom.bounds, pad_pixels=1)
            if win_pack is None:
                continue
            _, local_data, local_tf = win_pack

            local_valid = _is_valid_prob_mask(local_data, nodata)
            if simplify_m > 0.0 and not np.all(local_valid):
                valid_u8 = local_valid.astype(np.uint8)
                valid_shapes = [
                    shape(gd)
                    for gd, v in raster_shapes(valid_u8, mask=(valid_u8 == 1), transform=local_tf)
                    if v == 1
                ]
                if not valid_shapes:
                    continue
                local_valid_union = shapely.unary_union(valid_shapes)
                clipped = _extract_polygonal(out_geom.intersection(local_valid_union))
                if clipped is None:
                    continue
                out_geom = clipped
                utm_geom = _extract_polygonal(
                    shapely.transform(out_geom, to_utm.transform, interleaved=False)
                )
                if utm_geom is None:
                    continue
                area_m2 = float(utm_geom.area)
                if area_m2 < min_area or (max_area is not None and area_m2 > max_area):
                    continue

            if not shapely.is_valid(out_geom):
                out_geom = _extract_polygonal(out_geom)
                if out_geom is None:
                    continue

            stats = _compute_prob_stats(out_geom, local_data, local_tf, nodata)
            if stats is None:
                continue
            mean_prob, max_prob = stats

            uc = utm_geom.centroid
            c_lon, c_lat = utm_to_wgs84.transform(float(uc.x), float(uc.y))

            collected.append(
                DetectedPatch(
                    patch_id=0,
                    geometry=out_geom,
                    area_m2=area_m2,
                    centroid_lon=float(c_lon),
                    centroid_lat=float(c_lat),
                    mean_prob=mean_prob,
                    max_prob=max_prob,
                )
            )

    collected.sort(
        key=lambda p: (-p.area_m2, p.centroid_lat, p.centroid_lon)
    )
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
