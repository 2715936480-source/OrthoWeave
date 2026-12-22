"""Strict numerical verification tests for `orthoweave eval` scientific QA engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyogrio.raw
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import box
from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.schemas.qa import QAReport

runner = CliRunner()


def _write_gpkg_polys(path: Path, polys: list[shapely.geometry.base.BaseGeometry], crs: str) -> Path:
    geoms_wkb = shapely.to_wkb(np.array(polys, dtype=object))
    ids = np.arange(1, len(polys) + 1, dtype=np.int64)
    pyogrio.raw.write(
        path,
        geoms_wkb,
        [ids],
        ["id"],
        layer="polys",
        driver="GPKG",
        geometry_type="MultiPolygon",
        crs=crs,
        promote_to_multi=True,
    )
    return path


def _pix_box(tf: rasterio.Affine, c0: int, r0: int, c1: int, r1: int) -> shapely.Polygon:
    x0, y0 = tf @ (c0, r0)
    x1, y1 = tf @ (c1, r1)
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def test_qa_eval_exact_analytical_metrics_and_offline_html(tmp_path: Path) -> None:
    # 200x200 EPSG:32650 raster (10m/px) with top 20 rows as NoData=0.
    # Valid pixels = 180 * 200 = 36,000; Excluded NoData pixels = 4,000.
    size = 200
    tf = from_origin(500000.0, 3402000.0, 10.0, 10.0)
    rng = np.random.default_rng(7)
    arr1 = rng.integers(300, 3000, size=(4, size, size), dtype=np.uint16)
    arr2 = rng.integers(300, 3000, size=(4, size, size), dtype=np.uint16)
    arr1[:, 0:20, :] = 0
    arr2[:, 0:20, :] = 0

    t1 = tmp_path / "t1.tif"
    t2 = tmp_path / "t2.tif"
    for p, a in ((t1, arr1), (t2, arr2)):
        with rasterio.open(
            p,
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
            blockxsize=128,
            blockysize=128,
        ) as dst:
            dst.write(a)

    # GT patches:
    #   G1: cols [30, 70), rows [40, 80) => 40x40 = 1600 px
    #   G2: cols [120, 150), rows [120, 150) => 30x30 = 900 px (missed FN)
    #   Total GT valid = 2500 px
    gt_polys = [
        _pix_box(tf, 30, 40, 70, 80),
        _pix_box(tf, 120, 120, 150, 150),
    ]
    # Pred patches:
    #   P1: cols [40, 70), rows [40, 80) => 30x40 = 1200 px (IoU with G1 = 1200/1600 = 0.75 -> TP)
    #   P2: cols [100, 120), rows [50, 80) => 20x30 = 600 px (disjoint FP)
    #   P3: cols [150, 180), rows [0, 20) => 30x20 = 600 px strictly inside NoData (MUST be excluded from pixel CM!)
    pred_polys = [
        _pix_box(tf, 40, 40, 70, 80),
        _pix_box(tf, 100, 50, 120, 80),
        _pix_box(tf, 150, 0, 180, 20),
    ]
    gt_gpkg = _write_gpkg_polys(tmp_path / "gt.gpkg", gt_polys, "EPSG:32650")
    pred_gpkg = _write_gpkg_polys(tmp_path / "pred.gpkg", pred_polys, "EPSG:32650")

    qa_dir = tmp_path / "qa_out"
    res = runner.invoke(
        app,
        [
            "eval",
            "--pred",
            str(pred_gpkg),
            "--gt",
            str(gt_gpkg),
            "--t1",
            str(t1),
            "--t2",
            str(t2),
            "--out",
            str(qa_dir),
            "--top-k",
            "4",
        ],
    )
    assert res.exit_code == 0, res.output

    metrics_path = qa_dir / "qa_metrics.json"
    html_path = qa_dir / "qa_report.html"
    assert metrics_path.exists()
    assert html_path.exists()

    report = QAReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    assert report.valid_pixels == 36000
    assert report.excluded_nodata_pixels == 4000

    # Hand-computed exact confusion matrix inside valid zone:
    tp_exp, fp_exp, fn_exp, tn_exp = 1200, 600, 1300, 32900
    cm = report.confusion_matrix
    assert (cm.tp, cm.fp, cm.fn, cm.tn) == (tp_exp, fp_exp, fn_exp, tn_exp)

    total = 36000.0
    ua_exp = tp_exp / (tp_exp + fp_exp)
    pa_exp = tp_exp / (tp_exp + fn_exp)
    iou_exp = tp_exp / (tp_exp + fp_exp + fn_exp)
    f1_exp = (2 * tp_exp) / (2 * tp_exp + fp_exp + fn_exp)
    oa_exp = (tp_exp + tn_exp) / total
    pe_exp = ((tp_exp + fp_exp) / total) * ((tp_exp + fn_exp) / total) + (
        (fn_exp + tn_exp) / total
    ) * ((fp_exp + tn_exp) / total)
    kappa_exp = (oa_exp - pe_exp) / (1.0 - pe_exp)

    pm = report.pixel_metrics
    assert abs(pm.user_accuracy - ua_exp) < 1e-4
    assert abs(pm.producer_accuracy - pa_exp) < 1e-4
    assert abs(pm.iou - iou_exp) < 1e-4
    assert abs(pm.f1_score - f1_exp) < 1e-4
    assert abs(pm.overall_accuracy - oa_exp) < 1e-4
    assert abs(pm.kappa - kappa_exp) < 1e-4

    # Object-level check (P3 inside NoData still in bbox? No, wait: verify counts cleanly).
    om = report.object_metrics
    assert om.matched_tp == 1
    assert om.fn_count == 1
    assert om.fp_count >= 1
    assert len(report.top_fp_patches) >= 1
    assert len(report.top_fn_patches) == 1

    # Strict offline HTML verification.
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
