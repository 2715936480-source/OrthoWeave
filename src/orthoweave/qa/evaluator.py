"""Scientific offline QA evaluator: pixel confusion matrix, object IoU, and error atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pyproj
import rasterio
import shapely
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from orthoweave import __version__
from orthoweave.io.aligner import open_aligned_view
from orthoweave.io.exporter import read_gpkg_features
from orthoweave.postprocess.vectorizer import _extract_polygonal, derive_utm_crs
from orthoweave.qa.renderer import render_error_chip
from orthoweave.qa.report import write_qa_artifacts
from orthoweave.schemas.inspect import BoundingBox
from orthoweave.schemas.qa import (
    ConfusionMatrix,
    ErrorPatchSummary,
    ObjectMetrics,
    PixelMetrics,
    QAReport,
)

# Strictly disable PROJ network access for 100% offline-first operation.
pyproj.network.set_network_enabled(False)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else 0.0


def _reproject_geoms(
    geoms: list[BaseGeometry],
    src_crs_raw: object,
    dst_crs: pyproj.CRS,
) -> list[BaseGeometry]:
    if not geoms:
        return []
    src_crs = pyproj.CRS.from_user_input(src_crs_raw) if src_crs_raw else dst_crs
    transformer = (
        None
        if src_crs.equals(dst_crs)
        else pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    )
    out: list[BaseGeometry] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if transformer is not None:
            g = shapely.transform(g, transformer.transform, interleaved=False)
        repaired = _extract_polygonal(g)
        if repaired is not None:
            out.append(repaired)
    return out


def _flatten_polygons(geoms: list[BaseGeometry]) -> list[Polygon]:
    out: list[Polygon] = []
    for g in geoms:
        repaired = _extract_polygonal(g)
        if repaired is None:
            continue
        if repaired.geom_type == "Polygon":
            out.append(repaired)
        elif repaired.geom_type == "MultiPolygon":
            out.extend(list(repaired.geoms))
    return out


def _compute_pixel_metrics(cm: ConfusionMatrix) -> PixelMetrics:
    tp, fp, fn, tn = cm.tp, cm.fp, cm.fn, cm.tn
    total = tp + fp + fn + tn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    oa = _safe_div(tp + tn, total)
    if total > 0:
        pe = (
            ((tp + fp) / total) * ((tp + fn) / total)
            + ((fn + tn) / total) * ((fp + tn) / total)
        )
        kappa = ((oa - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else (1.0 if oa == 1.0 else 0.0)
    else:
        kappa = 0.0
    kappa = float(max(-1.0, min(1.0, kappa)))
    return PixelMetrics(
        user_accuracy=precision,
        producer_accuracy=recall,
        precision=precision,
        recall=recall,
        iou=iou,
        f1_score=f1,
        overall_accuracy=oa,
        kappa=kappa,
    )


def _match_objects_greedy(
    pred_utm: list[BaseGeometry],
    gt_utm: list[BaseGeometry],
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedy highest-IoU 1-to-1 matching between predicted and ground-truth objects."""
    if not pred_utm or not gt_utm:
        return [], list(range(len(pred_utm))), list(range(len(gt_utm)))

    gt_tree = STRtree(gt_utm)
    pairs: list[tuple[float, int, int]] = []
    for p_idx, p_geom in enumerate(pred_utm):
        p_area = float(p_geom.area)
        if p_area <= 0.0:
            continue
        for g_idx_raw in gt_tree.query(p_geom):
            g_idx = int(g_idx_raw)
            g_geom = gt_utm[g_idx]
            inter_area = float(p_geom.intersection(g_geom).area)
            if inter_area <= 0.0:
                continue
            union_area = p_area + float(g_geom.area) - inter_area
            iou = inter_area / union_area if union_area > 0.0 else 0.0
            if iou >= iou_threshold:
                pairs.append((iou, p_idx, g_idx))

    pairs.sort(key=lambda item: -item[0])
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, p_idx, g_idx in pairs:
        if p_idx in matched_pred or g_idx in matched_gt:
            continue
        matched_pred.add(p_idx)
        matched_gt.add(g_idx)
        matches.append((p_idx, g_idx, iou))

    unmatched_fp = [i for i in range(len(pred_utm)) if i not in matched_pred]
    unmatched_fn = [j for j in range(len(gt_utm)) if j not in matched_gt]
    return matches, unmatched_fp, unmatched_fn


def evaluate_predictions(
    pred_gpkg: str | Path,
    gt_gpkg: str | Path,
    t1_path: str | Path,
    out_dir: str | Path,
    *,
    t2_path: Optional[str | Path] = None,
    top_k: int = 6,
    iou_threshold: float = 0.5,
    chunk_size: int = 1024,
) -> tuple[QAReport, Path, Path]:
    """Run offline pixel + object QA evaluation and emit qa_metrics.json + qa_report.html."""
    pred_path = Path(pred_gpkg)
    gt_path = Path(gt_gpkg)
    t1 = Path(t1_path)
    t2 = Path(t2_path) if t2_path is not None else None
    out = Path(out_dir)

    with rasterio.open(t1) as tmp_src:
        t1_band_count = int(tmp_src.count)

    pred_meta, pred_geoms_raw, _ = read_gpkg_features(pred_path)
    gt_meta, gt_geoms_raw, _ = read_gpkg_features(gt_path)

    with open_aligned_view(t1, t2) as view:
        ref_crs = pyproj.CRS.from_wkt(view.crs.to_wkt())
        wgs84_crs = pyproj.CRS.from_epsg(4326)
        pred_geoms = _reproject_geoms(pred_geoms_raw, pred_meta.get("crs"), ref_crs)
        gt_geoms = _reproject_geoms(gt_geoms_raw, gt_meta.get("crs"), ref_crs)

        # Clip geometries to the aligned evaluation footprint for consistent object metrics.
        eval_box = box(
            view.bounds.minx,
            view.bounds.miny,
            view.bounds.maxx,
            view.bounds.maxy,
        )
        pred_eval: list[BaseGeometry] = []
        for g in pred_geoms:
            clipped = _extract_polygonal(g.intersection(eval_box))
            if clipped is not None:
                pred_eval.append(clipped)
        gt_eval: list[BaseGeometry] = []
        for g in gt_geoms:
            clipped = _extract_polygonal(g.intersection(eval_box))
            if clipped is not None:
                gt_eval.append(clipped)

        # 1. Exact streaming pixel confusion matrix inside valid (non-NoData) pixels only.
        pred_tree = STRtree(pred_eval) if pred_eval else None
        gt_tree = STRtree(gt_eval) if gt_eval else None

        tp = 0
        fp = 0
        fn = 0
        tn = 0
        valid_total = 0
        excluded_total = 0

        height, width = view.height, view.width
        for r0 in range(0, height, chunk_size):
            win_h = min(chunk_size, height - r0)
            for c0 in range(0, width, chunk_size):
                win_w = min(chunk_size, width - c0)
                tile_side = max(win_h, win_w)
                _, _, valid_full, _, _ = view.read_tile(
                    col_off=c0,
                    row_off=r0,
                    tile_size=tile_side,
                    band_indices=[1],
                    pad_mode="constant",
                    nodata_policy="mask_any",
                )
                valid_2d = valid_full[:win_h, :win_w]
                n_valid = int(np.count_nonzero(valid_2d))
                valid_total += n_valid
                excluded_total += (win_h * win_w) - n_valid
                if n_valid == 0:
                    continue

                win = Window(c0, r0, win_w, win_h)
                win_tf = window_transform(win, view.transform)
                w_left, w_top = win_tf @ (0, 0)
                w_right, w_bottom = win_tf @ (win_w, win_h)
                win_box = box(
                    min(w_left, w_right),
                    min(w_bottom, w_top),
                    max(w_left, w_right),
                    max(w_bottom, w_top),
                )

                if pred_tree is not None:
                    p_hits = [pred_eval[int(i)] for i in pred_tree.query(win_box)]
                    pred_mask = (
                        geometry_mask(
                            p_hits,
                            out_shape=(win_h, win_w),
                            transform=win_tf,
                            invert=True,
                            all_touched=False,
                        )
                        if p_hits
                        else np.zeros((win_h, win_w), dtype=bool)
                    )
                else:
                    pred_mask = np.zeros((win_h, win_w), dtype=bool)

                if gt_tree is not None:
                    g_hits = [gt_eval[int(i)] for i in gt_tree.query(win_box)]
                    gt_mask = (
                        geometry_mask(
                            g_hits,
                            out_shape=(win_h, win_w),
                            transform=win_tf,
                            invert=True,
                            all_touched=False,
                        )
                        if g_hits
                        else np.zeros((win_h, win_w), dtype=bool)
                    )
                else:
                    gt_mask = np.zeros((win_h, win_w), dtype=bool)

                pm_v = pred_mask & valid_2d
                gm_v = gt_mask & valid_2d
                tp += int(np.count_nonzero(pm_v & gm_v))
                fp += int(np.count_nonzero(pm_v & ~gm_v))
                fn += int(np.count_nonzero(~pm_v & gm_v))
                tn += int(np.count_nonzero(~pm_v & ~gm_v & valid_2d))

        cm = ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)
        pixel_metrics = _compute_pixel_metrics(cm)

        # 2. Object-level matching in auto-derived local UTM meters.
        to_wgs84 = (
            None
            if ref_crs.equals(wgs84_crs)
            else pyproj.Transformer.from_crs(ref_crs, wgs84_crs, always_xy=True)
        )
        cx = 0.5 * (view.bounds.minx + view.bounds.maxx)
        cy = 0.5 * (view.bounds.miny + view.bounds.maxy)
        c_lon0, c_lat0 = (
            to_wgs84.transform(cx, cy) if to_wgs84 is not None else (cx, cy)
        )
        utm_crs = derive_utm_crs(float(c_lon0), float(c_lat0))
        to_utm = pyproj.Transformer.from_crs(ref_crs, utm_crs, always_xy=True)
        utm_to_wgs84 = pyproj.Transformer.from_crs(utm_crs, wgs84_crs, always_xy=True)

        pred_utm = [
            g
            for g in (
                _extract_polygonal(shapely.transform(p, to_utm.transform, interleaved=False))
                for p in pred_eval
            )
            if g is not None
        ]
        gt_utm = [
            g
            for g in (
                _extract_polygonal(shapely.transform(p, to_utm.transform, interleaved=False))
                for p in gt_eval
            )
            if g is not None
        ]

        # Re-align ref list lengths in case repair dropped any degenerate geom.
        pred_ref_clean = [
            p
            for p in pred_eval
            if _extract_polygonal(shapely.transform(p, to_utm.transform, interleaved=False))
            is not None
        ]
        gt_ref_clean = [
            p
            for p in gt_eval
            if _extract_polygonal(shapely.transform(p, to_utm.transform, interleaved=False))
            is not None
        ]

        matches, unmatched_fp_idx, unmatched_fn_idx = _match_objects_greedy(
            pred_utm, gt_utm, iou_threshold
        )
        matched_tp = len(matches)
        fp_count = len(unmatched_fp_idx)
        fn_count = len(unmatched_fn_idx)
        obj_p = _safe_div(matched_tp, matched_tp + fp_count)
        obj_r = _safe_div(matched_tp, matched_tp + fn_count)
        obj_f1 = _safe_div(2 * obj_p * obj_r, obj_p + obj_r)
        obj_metrics = ObjectMetrics(
            iou_threshold=iou_threshold,
            pred_count=len(pred_utm),
            gt_count=len(gt_utm),
            matched_tp=matched_tp,
            fp_count=fp_count,
            fn_count=fn_count,
            precision=obj_p,
            recall=obj_r,
            f1_score=obj_f1,
        )

        # 3. Top-K FP/FN error chips rendered offline via Pillow.
        def _build_top_k(
            error_type: str,
            indices: list[int],
            src_ref: list[BaseGeometry],
            src_utm: list[BaseGeometry],
            fallback_diff_a: list[BaseGeometry],
            fallback_diff_b: list[BaseGeometry],
            pixel_err_count: int,
        ) -> tuple[list[ErrorPatchSummary], list[str]]:
            if top_k <= 0:
                return [], []

            candidates: list[tuple[float, BaseGeometry, BaseGeometry]] = [
                (float(src_utm[i].area), src_ref[i], src_utm[i]) for i in indices
            ]
            if not candidates and pixel_err_count > 0 and fallback_diff_a:
                ua = shapely.unary_union(fallback_diff_a)
                ub = shapely.unary_union(fallback_diff_b) if fallback_diff_b else None
                diff_geom = ua.difference(ub) if ub is not None else ua
                for poly in _flatten_polygons([diff_geom]):
                    ug = _extract_polygonal(
                        shapely.transform(poly, to_utm.transform, interleaved=False)
                    )
                    if ug is not None and ug.area > 0.0:
                        candidates.append((float(ug.area), poly, ug))

            candidates.sort(key=lambda item: -item[0])
            summaries: list[ErrorPatchSummary] = []
            images: list[str] = []
            for rank, (area_m2, g_ref, g_utm) in enumerate(candidates[:top_k], start=1):
                uc = g_utm.centroid
                c_lon, c_lat = utm_to_wgs84.transform(float(uc.x), float(uc.y))
                minx, miny, maxx, maxy = g_ref.bounds
                img_uri = render_error_chip(
                    view=view,
                    patch_geom_ref=g_ref,
                    gt_geoms_ref=gt_ref_clean,
                    pred_geoms_ref=pred_ref_clean,
                    error_type=error_type,
                    rank=rank,
                    area_m2=area_m2,
                    centroid_lon=float(c_lon),
                    centroid_lat=float(c_lat),
                    band_count=t1_band_count,
                )
                summaries.append(
                    ErrorPatchSummary(
                        rank=rank,
                        error_type=error_type,  # type: ignore[arg-type]
                        area_m2=area_m2,
                        centroid_lon=float(c_lon),
                        centroid_lat=float(c_lat),
                        bbox=BoundingBox(
                            minx=float(minx),
                            miny=float(miny),
                            maxx=float(maxx),
                            maxy=float(maxy),
                            crs=view.crs_str,
                        ),
                        image_data_uri=None,  # Keep qa_metrics.json compact; images live in HTML.
                    )
                )
                images.append(img_uri)
            return summaries, images

        top_fp, fp_imgs = _build_top_k(
            "FP",
            unmatched_fp_idx,
            pred_ref_clean,
            pred_utm,
            pred_ref_clean,
            gt_ref_clean,
            fp,
        )
        top_fn, fn_imgs = _build_top_k(
            "FN",
            unmatched_fn_idx,
            gt_ref_clean,
            gt_utm,
            gt_ref_clean,
            pred_ref_clean,
            fn,
        )

        report = QAReport(
            schema_version="0.1",
            engine_version=__version__,
            mode="pair" if t2 is not None else "single",
            pred_path=str(pred_path),
            gt_path=str(gt_path),
            t1_path=str(t1),
            t2_path=str(t2) if t2 is not None else None,
            reference_crs=view.crs_str,
            evaluation_shape=(view.height, view.width),
            valid_pixels=valid_total,
            excluded_nodata_pixels=excluded_total,
            confusion_matrix=cm,
            pixel_metrics=pixel_metrics,
            object_metrics=obj_metrics,
            top_fp_patches=top_fp,
            top_fn_patches=top_fn,
        )

    metrics_path, html_path = write_qa_artifacts(report, fp_imgs, fn_imgs, out)
    return report, metrics_path, html_path
