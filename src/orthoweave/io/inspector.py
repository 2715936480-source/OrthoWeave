"""Offline-first streaming raster inspector for single and dual-temporal GeoTIFFs."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import numpy as np
import pyproj
import rasterio
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from orthoweave import __version__
from orthoweave.schemas.inspect import (
    BoundingBox,
    InspectAlert,
    InspectReport,
    OverallSeverity,
    PairInspectComparison,
    RasterInspectSummary,
)

# Strictly disable PROJ network access for 100% offline-first operation.
pyproj.network.set_network_enabled(False)

_SEVERITY_RANK: dict[str, int] = {
    "ok": 0,
    "info": 1,
    "warning": 2,
    "error": 3,
    "critical": 4,
}


def iter_streaming_windows(
    src: rasterio.DatasetReader,
    max_chunk_size: int = 1024,
) -> Iterator[Window]:
    """Yield non-overlapping windows covering the raster, capped at max_chunk_size."""
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be >= 1")

    if src.count == 0 or src.width == 0 or src.height == 0:
        return

    for _, block_win in src.block_windows(1):
        col_off = int(block_win.col_off)
        row_off = int(block_win.row_off)
        bw = int(block_win.width)
        bh = int(block_win.height)

        if bw <= max_chunk_size and bh <= max_chunk_size:
            yield Window(col_off=col_off, row_off=row_off, width=bw, height=bh)
            continue

        # Subdivide large strips (common in untiled rasters) into bounded chunks.
        for r in range(0, bh, max_chunk_size):
            h = min(max_chunk_size, bh - r)
            for c in range(0, bw, max_chunk_size):
                w = min(max_chunk_size, bw - c)
                yield Window(col_off=col_off + c, row_off=row_off + r, width=w, height=h)


def _format_crs(src_crs: Optional[rasterio.crs.CRS]) -> tuple[Optional[str], Optional[int], Optional[pyproj.CRS]]:
    if src_crs is None:
        return None, None, None
    epsg = src_crs.to_epsg()
    crs_str = f"EPSG:{epsg}" if epsg is not None else src_crs.to_string()
    pyproj_crs = pyproj.CRS.from_wkt(src_crs.to_wkt())
    return crs_str, epsg, pyproj_crs


def _densified_bbox_polygon(bounds: BoundingBox, segments_per_edge: int = 16) -> Polygon:
    """Create a bbox polygon with densified edges for accurate reprojection."""
    if segments_per_edge < 1:
        segments_per_edge = 1
    xs_bottom = np.linspace(bounds.minx, bounds.maxx, segments_per_edge, endpoint=False)
    ys_right = np.linspace(bounds.miny, bounds.maxy, segments_per_edge, endpoint=False)
    xs_top = np.linspace(bounds.maxx, bounds.minx, segments_per_edge, endpoint=False)
    ys_left = np.linspace(bounds.maxy, bounds.miny, segments_per_edge, endpoint=False)

    coords: list[tuple[float, float]] = []
    coords.extend((float(x), bounds.miny) for x in xs_bottom)
    coords.extend((bounds.maxx, float(y)) for y in ys_right)
    coords.extend((float(x), bounds.maxy) for x in xs_top)
    coords.extend((bounds.minx, float(y)) for y in ys_left)
    coords.append(coords[0])
    return Polygon(coords)


def _polygon_area_sqm(geom: BaseGeometry, crs: pyproj.CRS) -> float:
    """Compute area in square meters for a geometry in the given CRS."""
    if geom.is_empty:
        return 0.0

    if crs.is_geographic:
        geod = pyproj.Geod(ellps="WGS84")
        if geom.geom_type == "Polygon":
            area, _ = geod.geometry_area_perimeter(geom)
            return abs(float(area))
        if geom.geom_type == "MultiPolygon":
            return sum(abs(float(geod.geometry_area_perimeter(part)[0])) for part in geom.geoms)
        if geom.geom_type == "GeometryCollection":
            return sum(
                _polygon_area_sqm(part, crs)
                for part in geom.geoms
                if part.geom_type in ("Polygon", "MultiPolygon")
            )
        return 0.0

    unit_factor = 1.0
    if crs.axis_info:
        factor = crs.axis_info[0].unit_conversion_factor
        if factor is not None:
            unit_factor = float(factor)
    return float(geom.area) * (unit_factor * unit_factor)


def inspect_single_raster(
    path: str | Path,
    max_chunk_size: int = 1024,
) -> RasterInspectSummary:
    """Inspect a single raster using streaming windowed reads only."""
    raster_path = Path(path)
    alerts: list[InspectAlert] = []

    with rasterio.open(raster_path) as src:
        driver = str(src.driver)
        crs_str, epsg, pyproj_crs = _format_crs(src.crs)
        is_geographic = bool(pyproj_crs.is_geographic) if pyproj_crs is not None else None

        res_units: Optional[str] = None
        if pyproj_crs is not None and pyproj_crs.axis_info:
            res_units = pyproj_crs.axis_info[0].unit_name

        width = int(src.width)
        height = int(src.height)
        band_count = int(src.count)
        dtypes = [str(d) for d in src.dtypes]
        primary_dtype = dtypes[0] if dtypes else "unknown"
        res_x = abs(float(src.transform.a))
        res_y = abs(float(src.transform.e))
        nodatavals = [None if v is None else float(v) for v in src.nodatavals]
        nodata = None if src.nodata is None else float(src.nodata)

        bounds = BoundingBox(
            minx=float(src.bounds.left),
            miny=float(src.bounds.bottom),
            maxx=float(src.bounds.right),
            maxy=float(src.bounds.top),
            crs=crs_str,
        )

        block_shapes = [(int(bh), int(bw)) for bh, bw in src.block_shapes]
        is_tiled = bool(src.profile.get("tiled", False))
        overview_levels = [int(lv) for lv in src.overviews(1)] if band_count > 0 else []
        has_overviews = len(overview_levels) > 0
        is_cog_like = is_tiled and has_overviews
        compression = src.compression.name if src.compression is not None else None

        total_pixels = width * height
        valid_pixels = 0
        total_block_count = 0
        empty_block_count = 0

        # Streaming valid-pixel accounting: ALWAYS pass window=window.
        for window in iter_streaming_windows(src, max_chunk_size=max_chunk_size):
            arr = src.read(window=window, masked=True)
            mask = np.ma.getmaskarray(arr)
            if mask.ndim == 2:
                mask = mask[np.newaxis, ...]
            if np.issubdtype(arr.dtype, np.floating):
                data = np.asarray(arr.data)
                if data.ndim == 2:
                    data = data[np.newaxis, ...]
                mask = mask | ~np.isfinite(data)

            valid_2d = ~np.any(mask, axis=0)
            valid_in_win = int(np.count_nonzero(valid_2d))
            valid_pixels += valid_in_win
            total_block_count += 1
            if valid_in_win == 0:
                empty_block_count += 1

    valid_pixel_ratio = float(valid_pixels / total_pixels) if total_pixels > 0 else 0.0
    valid_pixel_ratio = min(max(valid_pixel_ratio, 0.0), 1.0)

    if crs_str is None:
        alerts.append(
            InspectAlert(
                code="MISSING_CRS",
                severity="error",
                message="Raster has no CRS defined; spatial alignment and metric area filtering will fail.",
            )
        )
    elif is_geographic:
        alerts.append(
            InspectAlert(
                code="GEOGRAPHIC_CRS",
                severity="info",
                message=f"Raster uses geographic CRS ({crs_str}); units are degrees rather than meters.",
            )
        )

    if not is_tiled:
        alerts.append(
            InspectAlert(
                code="NOT_TILED",
                severity="warning",
                message="Raster is not internally tiled; streaming I/O performance may degrade.",
            )
        )

    if not has_overviews:
        alerts.append(
            InspectAlert(
                code="NO_OVERVIEWS",
                severity="info",
                message="Raster has no internal overviews (not COG-like).",
            )
        )

    if nodata is None and all(v is None for v in nodatavals):
        alerts.append(
            InspectAlert(
                code="MISSING_NODATA",
                severity="info",
                message="Raster does not declare a NoData value.",
            )
        )

    if valid_pixel_ratio == 0.0:
        alerts.append(
            InspectAlert(
                code="ALL_NODATA",
                severity="critical",
                message="Raster contains zero valid pixels (100% NoData or non-finite).",
            )
        )
    elif valid_pixel_ratio < 0.5:
        alerts.append(
            InspectAlert(
                code="HIGH_NODATA_RATIO",
                severity="warning",
                message=f"Only {valid_pixel_ratio * 100:.2f}% of pixels are valid.",
                details={"valid_pixel_ratio": valid_pixel_ratio},
            )
        )

    if empty_block_count > 0:
        alerts.append(
            InspectAlert(
                code="EMPTY_BLOCKS_DETECTED",
                severity="info",
                message=f"Detected {empty_block_count}/{total_block_count} fully empty (all-NoData) block(s).",
                details={
                    "empty_block_count": empty_block_count,
                    "total_block_count": total_block_count,
                },
            )
        )

    return RasterInspectSummary(
        path=str(raster_path),
        driver=driver,
        crs=crs_str,
        epsg=epsg,
        is_geographic=is_geographic,
        width=width,
        height=height,
        band_count=band_count,
        dtypes=dtypes,
        dtype=primary_dtype,
        resolution=(res_x, res_y),
        resolution_units=res_units,
        nodata=nodata,
        nodatavals=nodatavals,
        bounds=bounds,
        total_pixels=total_pixels,
        valid_pixels=valid_pixels,
        valid_pixel_ratio=valid_pixel_ratio,
        empty_block_count=empty_block_count,
        total_block_count=total_block_count,
        is_tiled=is_tiled,
        block_shapes=block_shapes,
        has_overviews=has_overviews,
        overview_levels=overview_levels,
        is_cog_like=is_cog_like,
        compression=compression,
        alerts=alerts,
    )


def compare_raster_pair(
    t1_path: str | Path,
    t2_path: str | Path,
    t1_summary: RasterInspectSummary,
    t2_summary: RasterInspectSummary,
    res_rel_tol: float = 1e-3,
    low_overlap_warn: float = 0.8,
    very_low_overlap_err: float = 0.2,
) -> PairInspectComparison:
    """Compare spatial alignment, resolution, and overlap of two rasters in T1 CRS."""
    alerts: list[InspectAlert] = []

    with rasterio.open(t1_path) as src1, rasterio.open(t2_path) as src2:
        crs1_raw = src1.crs
        crs2_raw = src2.crs

        if crs1_raw is None or crs2_raw is None:
            alerts.append(
                InspectAlert(
                    code="MISSING_CRS_PAIR",
                    severity="critical",
                    message="Cannot compute spatial intersection because at least one raster lacks a CRS.",
                )
            )
            return PairInspectComparison(
                reference_crs=t1_summary.crs,
                crs_match=False,
                resolution_match=False,
                t1_resolution_in_ref=t1_summary.resolution,
                has_overlap=False,
                alerts=alerts,
            )

        crs1 = pyproj.CRS.from_wkt(crs1_raw.to_wkt())
        crs2 = pyproj.CRS.from_wkt(crs2_raw.to_wkt())
        crs_match = bool(crs1.equals(crs2))

        if not crs_match:
            alerts.append(
                InspectAlert(
                    code="CRS_MISMATCH",
                    severity="warning",
                    message=f"CRS mismatch: T1 is {t1_summary.crs}, T2 is {t2_summary.crs}. Reprojecting T2 footprint to T1 CRS.",
                    details={"t1_crs": t1_summary.crs, "t2_crs": t2_summary.crs},
                )
            )

        poly1 = _densified_bbox_polygon(t1_summary.bounds)
        poly2_native = _densified_bbox_polygon(t2_summary.bounds)

        if crs_match:
            poly2_in_ref = poly2_native
            t2_res_in_ref: Optional[tuple[float, float]] = t2_summary.resolution
        else:
            transformer = pyproj.Transformer.from_crs(crs2, crs1, always_xy=True)
            poly2_in_ref = shapely.transform(
                poly2_native, transformer.transform, interleaved=False
            )
            try:
                dst_transform, _, _ = calculate_default_transform(
                    crs2_raw,
                    crs1_raw,
                    src2.width,
                    src2.height,
                    *src2.bounds,
                )
                t2_res_in_ref = (abs(float(dst_transform.a)), abs(float(dst_transform.e)))
            except Exception:
                t2_res_in_ref = None

    t1_res_in_ref = t1_summary.resolution
    resolution_match = False
    resolution_ratio: Optional[tuple[float, float]] = None

    if t2_res_in_ref is not None and t1_res_in_ref[0] > 0 and t1_res_in_ref[1] > 0:
        rx = t2_res_in_ref[0] / t1_res_in_ref[0]
        ry = t2_res_in_ref[1] / t1_res_in_ref[1]
        resolution_ratio = (rx, ry)
        resolution_match = math.isclose(
            t1_res_in_ref[0], t2_res_in_ref[0], rel_tol=res_rel_tol
        ) and math.isclose(
            t1_res_in_ref[1], t2_res_in_ref[1], rel_tol=res_rel_tol
        )

    if not resolution_match:
        if t2_res_in_ref is not None:
            msg = (
                f"Resolution mismatch in {t1_summary.crs}: "
                f"T1=({t1_res_in_ref[0]:.4g}, {t1_res_in_ref[1]:.4g}), "
                f"T2=({t2_res_in_ref[0]:.4g}, {t2_res_in_ref[1]:.4g})."
            )
        else:
            msg = "Unable to estimate T2 resolution in T1 reference CRS."
        alerts.append(
            InspectAlert(
                code="RESOLUTION_MISMATCH",
                severity="warning",
                message=msg,
                details={
                    "t1_resolution_in_ref": t1_res_in_ref,
                    "t2_resolution_in_ref": t2_res_in_ref,
                    "resolution_ratio": resolution_ratio,
                },
            )
        )

    if t1_summary.band_count != t2_summary.band_count:
        alerts.append(
            InspectAlert(
                code="BAND_COUNT_MISMATCH",
                severity="warning",
                message=f"Band count mismatch: T1 has {t1_summary.band_count} band(s), T2 has {t2_summary.band_count} band(s).",
                details={
                    "t1_band_count": t1_summary.band_count,
                    "t2_band_count": t2_summary.band_count,
                },
            )
        )

    inter = poly1.intersection(poly2_in_ref)
    t1_area_sqm = _polygon_area_sqm(poly1, crs1)
    t2_area_sqm = _polygon_area_sqm(poly2_in_ref, crs1)
    inter_area_sqm = _polygon_area_sqm(inter, crs1)

    has_overlap = not inter.is_empty and inter_area_sqm > 0.0
    intersection_bbox: Optional[BoundingBox] = None
    if has_overlap:
        minx, miny, maxx, maxy = inter.bounds
        intersection_bbox = BoundingBox(
            minx=float(minx),
            miny=float(miny),
            maxx=float(maxx),
            maxy=float(maxy),
            crs=t1_summary.crs,
        )

    overlap_ratio_t1 = (
        min(max(inter_area_sqm / t1_area_sqm, 0.0), 1.0) if t1_area_sqm > 0 else 0.0
    )
    overlap_ratio_t2 = (
        min(max(inter_area_sqm / t2_area_sqm, 0.0), 1.0) if t2_area_sqm > 0 else 0.0
    )
    union_area_sqm = t1_area_sqm + t2_area_sqm - inter_area_sqm
    overlap_ratio_union = (
        min(max(inter_area_sqm / union_area_sqm, 0.0), 1.0)
        if union_area_sqm > 0
        else 0.0
    )

    if not has_overlap:
        alerts.append(
            InspectAlert(
                code="ZERO_OVERLAP",
                severity="critical",
                message="T1 and T2 have zero spatial overlap in the reference CRS.",
            )
        )
    else:
        min_ratio = min(overlap_ratio_t1, overlap_ratio_t2)
        if min_ratio < very_low_overlap_err:
            alerts.append(
                InspectAlert(
                    code="LOW_OVERLAP",
                    severity="error",
                    message=(
                        f"Severely low spatial overlap: "
                        f"T1={overlap_ratio_t1 * 100:.2f}%, T2={overlap_ratio_t2 * 100:.2f}%."
                    ),
                    details={
                        "overlap_ratio_t1": overlap_ratio_t1,
                        "overlap_ratio_t2": overlap_ratio_t2,
                        "overlap_ratio_union": overlap_ratio_union,
                    },
                )
            )
        elif min_ratio < low_overlap_warn:
            alerts.append(
                InspectAlert(
                    code="LOW_OVERLAP",
                    severity="warning",
                    message=(
                        f"Partial spatial overlap: "
                        f"T1={overlap_ratio_t1 * 100:.2f}%, T2={overlap_ratio_t2 * 100:.2f}%."
                    ),
                    details={
                        "overlap_ratio_t1": overlap_ratio_t1,
                        "overlap_ratio_t2": overlap_ratio_t2,
                        "overlap_ratio_union": overlap_ratio_union,
                    },
                )
            )

    return PairInspectComparison(
        reference_crs=t1_summary.crs,
        crs_match=crs_match,
        resolution_match=resolution_match,
        t1_resolution_in_ref=t1_res_in_ref,
        t2_resolution_in_ref=t2_res_in_ref,
        resolution_ratio=resolution_ratio,
        has_overlap=has_overlap,
        intersection_bbox=intersection_bbox,
        t1_area_sqm=t1_area_sqm,
        t2_area_sqm=t2_area_sqm,
        intersection_area_sqm=inter_area_sqm,
        overlap_ratio_t1=overlap_ratio_t1,
        overlap_ratio_t2=overlap_ratio_t2,
        overlap_ratio_union=overlap_ratio_union,
        alerts=alerts,
    )


def _compute_highest_severity(alerts: list[InspectAlert]) -> OverallSeverity:
    if not alerts:
        return "ok"
    highest: OverallSeverity = "ok"
    for alert in alerts:
        if _SEVERITY_RANK[alert.severity] > _SEVERITY_RANK[highest]:
            highest = alert.severity
    return highest


def inspect_rasters(
    t1_path: str | Path,
    t2_path: Optional[str | Path] = None,
    max_chunk_size: int = 1024,
) -> InspectReport:
    """Run single or dual-temporal streaming inspection and return an InspectReport."""
    t1_summary = inspect_single_raster(t1_path, max_chunk_size=max_chunk_size)
    all_alerts: list[InspectAlert] = list(t1_summary.alerts)

    if t2_path is None:
        return InspectReport(
            schema_version="0.1",
            engine_version=__version__,
            mode="single",
            t1=t1_summary,
            alerts=all_alerts,
            highest_severity=_compute_highest_severity(all_alerts),
        )

    t2_summary = inspect_single_raster(t2_path, max_chunk_size=max_chunk_size)
    comparison = compare_raster_pair(t1_path, t2_path, t1_summary, t2_summary)
    all_alerts.extend(t2_summary.alerts)
    all_alerts.extend(comparison.alerts)

    return InspectReport(
        schema_version="0.1",
        engine_version=__version__,
        mode="pair",
        t1=t1_summary,
        t2=t2_summary,
        comparison=comparison,
        alerts=all_alerts,
        highest_severity=_compute_highest_severity(all_alerts),
    )
