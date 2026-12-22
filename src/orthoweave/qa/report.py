"""Offline single-file HTML report generator (zero external URLs or CDNs)."""

from __future__ import annotations

import html
from pathlib import Path

from orthoweave.schemas.qa import QAReport


def render_qa_html(
    report: QAReport,
    fp_images: list[str],
    fn_images: list[str],
) -> str:
    """Build a 100% self-contained offline HTML QA report with Base64 PNG chips."""
    cm = report.confusion_matrix
    pm = report.pixel_metrics
    om = report.object_metrics

    def _gallery_html(patches: list, images: list[str], empty_text: str) -> str:
        if not patches:
            return f'<p class="empty-note">{html.escape(empty_text)}</p>'
        cards: list[str] = []
        for idx, patch in enumerate(patches):
            img_uri = images[idx] if idx < len(images) else ""
            img_tag = (
                f'<img src="{img_uri}" alt="{html.escape(patch.error_type)} #{patch.rank}" />'
                if img_uri
                else '<div class="empty-note">No chip rendered</div>'
            )
            badge_cls = "badge-fp" if patch.error_type == "FP" else "badge-fn"
            cards.append(
                f'<div class="chip-card">'
                f'{img_tag}'
                f'<div class="chip-meta">'
                f'<span class="badge {badge_cls}">{html.escape(patch.error_type)} #{patch.rank}</span>'
                f'<span>Area: <strong>{patch.area_m2:,.1f} m&sup2;</strong></span>'
                f'<span>Lon/Lat: {patch.centroid_lon:.5f}, {patch.centroid_lat:.5f}</span>'
                f'</div></div>'
            )
        return '<div class="gallery">' + "".join(cards) + "</div>"

    fp_html = _gallery_html(report.top_fp_patches, fp_images, "No false-positive patches detected.")
    fn_html = _gallery_html(report.top_fn_patches, fn_images, "No false-negative patches detected.")
    t2_row = (
        f"<tr><th>T2 Raster</th><td>{html.escape(report.t2_path)}</td></tr>"
        if report.t2_path
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OrthoWeave QA Report ({html.escape(report.engine_version)})</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --card: #ffffff;
    --ink: #1a2230;
    --muted: #5a677a;
    --border: #d8dee9;
    --accent: #1d4ed8;
    --ok: #15803d;
    --fp: #b91c1c;
    --fn: #c2410c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{
    background: #131c2b;
    color: #f8fafc;
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 18px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 13px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: var(--accent); margin-top: 4px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 820px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border: 1px solid var(--border); text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .cm td, .cm th {{ text-align: center; }}
  .cm-tp {{ background: #dcfce7; font-weight: 700; color: #14532d; }}
  .cm-fp {{ background: #fee2e2; font-weight: 700; color: #7f1d1d; }}
  .cm-fn {{ background: #ffedd5; font-weight: 700; color: #7c2d12; }}
  .cm-tn {{ background: #f1f5f9; color: #334155; }}
  .legend {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }}
  .swatch-gt {{ background: #00e650; border: 1px solid #007a29; }}
  .swatch-pred {{ background: #f02d2d; border: 1px solid #991b1b; }}
  .gallery {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
  }}
  .chip-card {{
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: #fff;
  }}
  .chip-card img {{ display: block; width: 100%; height: auto; background: #181818; }}
  .chip-meta {{
    padding: 8px 10px;
    font-size: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    color: var(--ink);
  }}
  .badge {{
    padding: 2px 7px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 11px;
    color: #fff;
  }}
  .badge-fp {{ background: var(--fp); }}
  .badge-fn {{ background: var(--fn); }}
  .empty-note {{ color: var(--muted); font-style: italic; font-size: 13px; margin: 4px 0; }}
  footer {{ text-align: center; font-size: 12px; color: var(--muted); margin-top: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>OrthoWeave Offline QA Evaluation Report</h1>
    <p>Engine v{html.escape(report.engine_version)} | Mode: {html.escape(report.mode)} | CRS: {html.escape(report.reference_crs)} | Grid: {report.evaluation_shape[1]} &times; {report.evaluation_shape[0]} px | Valid: {report.valid_pixels:,} px (NoData excluded: {report.excluded_nodata_pixels:,} px)</p>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="label">IoU</div><div class="val">{pm.iou:.4f}</div></div>
    <div class="kpi"><div class="label">F1-Score</div><div class="val">{pm.f1_score:.4f}</div></div>
    <div class="kpi"><div class="label">User Acc (Prec)</div><div class="val">{pm.user_accuracy:.4f}</div></div>
    <div class="kpi"><div class="label">Prod Acc (Rec)</div><div class="val">{pm.producer_accuracy:.4f}</div></div>
    <div class="kpi"><div class="label">Overall Acc</div><div class="val">{pm.overall_accuracy:.4f}</div></div>
    <div class="kpi"><div class="label">Cohen Kappa</div><div class="val">{pm.kappa:.4f}</div></div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Pixel Confusion Matrix (Valid Pixels Only)</h2>
      <table class="cm">
        <thead>
          <tr><th></th><th>GT Positive</th><th>GT Negative</th></tr>
        </thead>
        <tbody>
          <tr><th>Pred Positive</th><td class="cm-tp">TP: {cm.tp:,}</td><td class="cm-fp">FP: {cm.fp:,}</td></tr>
          <tr><th>Pred Negative</th><td class="cm-fn">FN: {cm.fn:,}</td><td class="cm-tn">TN: {cm.tn:,}</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Object-Level Metrics (IoU &ge; {om.iou_threshold:.2f})</h2>
      <table>
        <tbody>
          <tr><th>Predicted / Ground Truth Patches</th><td>{om.pred_count} / {om.gt_count}</td></tr>
          <tr><th>Matched TP / FP / FN Patches</th><td>{om.matched_tp} / {om.fp_count} / {om.fn_count}</td></tr>
          <tr><th>Object Precision</th><td>{om.precision:.4f}</td></tr>
          <tr><th>Object Recall</th><td>{om.recall:.4f}</td></tr>
          <tr><th>Object F1-Score</th><td>{om.f1_score:.4f}</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Evaluation Inputs</h2>
    <table>
      <tbody>
        <tr><th>Predictions GPKG</th><td>{html.escape(report.pred_path)}</td></tr>
        <tr><th>Ground Truth GPKG</th><td>{html.escape(report.gt_path)}</td></tr>
        <tr><th>T1 Raster</th><td>{html.escape(report.t1_path)}</td></tr>
        {t2_row}
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>Top-{len(report.top_fp_patches)} False Positives (FP)</h2>
    <div class="legend">
      <span class="swatch swatch-gt"></span>Ground Truth &nbsp;&nbsp;
      <span class="swatch swatch-pred"></span>Prediction
    </div>
    {fp_html}
  </section>

  <section class="card">
    <h2>Top-{len(report.top_fn_patches)} False Negatives (FN)</h2>
    <div class="legend">
      <span class="swatch swatch-gt"></span>Ground Truth &nbsp;&nbsp;
      <span class="swatch swatch-pred"></span>Prediction
    </div>
    {fn_html}
  </section>

  <footer>Generated offline by OrthoWeave v{html.escape(report.engine_version)} | Zero external network dependencies</footer>
</div>
</body>
</html>
"""


def write_qa_artifacts(
    report: QAReport,
    fp_images: list[str],
    fn_images: list[str],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write compact qa_metrics.json and self-contained offline qa_report.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "qa_metrics.json"
    html_path = out_dir / "qa_report.html"

    metrics_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    html_path.write_text(render_qa_html(report, fp_images, fn_images), encoding="utf-8")
    return metrics_path, html_path
