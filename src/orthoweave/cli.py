"""Typer CLI entry point for OrthoWeave."""

from __future__ import annotations

import json
import threading
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError
from rasterio.errors import RasterioIOError

from orthoweave import __version__
from orthoweave.bench import run_benchmark
from orthoweave.doctor import run_doctor
from orthoweave.io.aligner import AlignmentError
from orthoweave.io.inspector import inspect_rasters
from orthoweave.pipeline import run_pipeline
from orthoweave.qa.evaluator import evaluate_predictions
from orthoweave.schemas.inspect import InspectReport, RasterInspectSummary
from orthoweave.schemas.model_spec import ModelSpec
from orthoweave.sensors import get_sensor_profile, list_sensor_profiles

app = typer.Typer(
    name="orthoweave",
    help="OrthoWeave offline-first remote sensing BYOM inference & QA engine.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"orthoweave {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show OrthoWeave version and exit.",
    ),
) -> None:
    """OrthoWeave command-line interface."""


def _format_raster_block(label: str, summary: RasterInspectSummary) -> list[str]:
    epsg_display = str(summary.epsg) if summary.epsg is not None else "N/A"
    crs_display = summary.crs or "MISSING"
    unit_display = f" {summary.resolution_units}" if summary.resolution_units else ""
    nodata_display = str(summary.nodata) if summary.nodata is not None else "None"
    ov_display = (
        f"Yes {summary.overview_levels}" if summary.has_overviews else "No"
    )
    lines = [
        f"[{label}] {summary.path}",
        f"  CRS / EPSG       : {crs_display} (EPSG: {epsg_display})",
        f"  Size (W x H)     : {summary.width} x {summary.height}",
        f"  Bands / dtype    : {summary.band_count} / {summary.dtype}",
        f"  Resolution       : {summary.resolution[0]:.6g} x {summary.resolution[1]:.6g}{unit_display}",
        f"  NoData           : {nodata_display}",
        (
            f"  Valid Pixels     : {summary.valid_pixel_ratio * 100:.2f}% "
            f"({summary.valid_pixels}/{summary.total_pixels})"
        ),
        (
            f"  Streaming Blocks : {summary.total_block_count} total, "
            f"{summary.empty_block_count} empty"
        ),
        f"  Internally Tiled : {'Yes' if summary.is_tiled else 'No'} (blocks: {summary.block_shapes[0] if summary.block_shapes else 'N/A'})",
        f"  Overviews (COG)  : {ov_display} (COG-like: {'Yes' if summary.is_cog_like else 'No'})",
    ]
    return lines


def _format_report_text(report: InspectReport) -> str:
    lines: list[str] = [
        f"OrthoWeave Inspect Report (v{report.engine_version}, mode={report.mode})",
        f"Overall Status: [{report.highest_severity.upper()}]",
        "-" * 60,
    ]
    lines.extend(_format_raster_block("T1", report.t1))

    if report.t2 is not None:
        lines.append("")
        lines.extend(_format_raster_block("T2", report.t2))

    if report.comparison is not None:
        cmp = report.comparison
        lines.append("")
        lines.append("[PAIR COMPARISON]")
        lines.append(f"  Reference CRS    : {cmp.reference_crs or 'MISSING'}")
        lines.append(f"  CRS Match        : {'Yes' if cmp.crs_match else 'No'}")
        lines.append(f"  Resolution Match : {'Yes' if cmp.resolution_match else 'No'}")
        if cmp.t2_resolution_in_ref is not None:
            lines.append(
                f"  T2 Res in Ref    : {cmp.t2_resolution_in_ref[0]:.6g} x {cmp.t2_resolution_in_ref[1]:.6g}"
            )
        if cmp.has_overlap and cmp.intersection_bbox is not None:
            bb = cmp.intersection_bbox
            lines.append(
                f"  Intersection BBox: ({bb.minx:.4f}, {bb.miny:.4f}, {bb.maxx:.4f}, {bb.maxy:.4f}) [{bb.crs}]"
            )
            if cmp.intersection_area_sqm is not None:
                lines.append(f"  Overlap Area     : {cmp.intersection_area_sqm:,.2f} m^2")
        else:
            lines.append("  Intersection BBox: NONE (zero overlap)")
        lines.append(
            f"  Overlap Ratios   : T1={cmp.overlap_ratio_t1 * 100:.2f}%, "
            f"T2={cmp.overlap_ratio_t2 * 100:.2f}%, "
            f"Union={cmp.overlap_ratio_union * 100:.2f}%"
        )

    lines.append("")
    if report.alerts:
        lines.append(f"[ALERTS] ({len(report.alerts)})")
        for alert in report.alerts:
            lines.append(f"  [{alert.severity.upper()}] {alert.code}: {alert.message}")
    else:
        lines.append("[ALERTS] None")

    return "\n".join(lines)


@app.command("inspect")
def inspect_cmd(
    t1: Path = typer.Argument(..., help="Path to primary (T1) GeoTIFF raster."),
    t2: Optional[Path] = typer.Option(
        None,
        "--t2",
        help="Optional path to secondary (T2) GeoTIFF raster for dual-temporal comparison.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON InspectReport.",
    ),
) -> None:
    """Inspect single or dual-temporal GeoTIFF rasters in streaming mode."""
    if not t1.exists():
        typer.echo(f"Error: T1 raster not found: {t1}", err=True)
        raise typer.Exit(code=1)
    if t2 is not None and not t2.exists():
        typer.echo(f"Error: T2 raster not found: {t2}", err=True)
        raise typer.Exit(code=1)

    try:
        report = inspect_rasters(t1, t2)
    except RasterioIOError as exc:
        typer.echo(f"Error reading raster: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(_format_report_text(report))


@app.command("run")
def run_cmd(
    model: Path = typer.Option(
        ...,
        "--model",
        help="Path to validated model.yaml configuration file.",
    ),
    t1: Path = typer.Option(
        ...,
        "--t1",
        help="Path to primary (T1) GeoTIFF raster.",
    ),
    t2: Optional[Path] = typer.Option(
        None,
        "--t2",
        help="Optional path to secondary (T2) GeoTIFF raster for bi-temporal models.",
    ),
    mask1: Optional[Path] = typer.Option(
        None,
        "--mask1",
        help="Optional external cloud/quality mask GeoTIFF for T1 (resampled with nearest).",
    ),
    mask2: Optional[Path] = typer.Option(
        None,
        "--mask2",
        help="Optional external cloud/quality mask GeoTIFF for T2 (resampled with nearest).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output directory for prob_map.tif, result.gpkg, and run_manifest.json.",
    ),
) -> None:
    """Run offline streaming alignment, inference, weaving, and GPKG export."""
    if not model.exists():
        typer.echo(f"Error: model config not found: {model}", err=True)
        raise typer.Exit(code=1)
    if not t1.exists():
        typer.echo(f"Error: T1 raster not found: {t1}", err=True)
        raise typer.Exit(code=1)
    if t2 is not None and not t2.exists():
        typer.echo(f"Error: T2 raster not found: {t2}", err=True)
        raise typer.Exit(code=1)
    if mask1 is not None and not mask1.exists():
        typer.echo(f"Error: T1 cloud mask not found: {mask1}", err=True)
        raise typer.Exit(code=1)
    if mask2 is not None and not mask2.exists():
        typer.echo(f"Error: T2 cloud mask not found: {mask2}", err=True)
        raise typer.Exit(code=1)

    try:
        spec = ModelSpec.from_yaml(model)
        result = run_pipeline(
            spec,
            t1_path=t1,
            t2_path=t2,
            mask1_path=mask1,
            mask2_path=mask2,
            out_dir=out,
            model_spec_path=model,
            progress_cb=typer.echo,
        )
    except (
        AlignmentError,
        FileNotFoundError,
        ImportError,
        AttributeError,
        ValidationError,
        RasterioIOError,
        ValueError,
        NotImplementedError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    m = result.manifest
    typer.echo("-" * 60)
    typer.echo(f"OrthoWeave Run Summary (v{m.engine_version}, run_id={m.run_id})")
    typer.echo(f"  Model            : {m.model_name} ({m.model_task})")
    typer.echo(f"  Working CRS      : {m.working_crs}")
    if m.effective_bbox is not None:
        bb = m.effective_bbox
        typer.echo(
            f"  Effective BBox   : ({bb.minx:.4f}, {bb.miny:.4f}, {bb.maxx:.4f}, {bb.maxy:.4f})"
        )
    typer.echo(
        f"  Tiles            : {m.processed_tiles} processed / "
        f"{m.skipped_empty_tiles} skipped empty / {m.total_tiles} total"
    )
    if m.cloud_mask_applied:
        typer.echo(
            f"  Cloud Mask       : mode={m.cloud_mask_mode} "
            f"(masked={m.masked_cloud_ratio * 100:.2f}%)"
        )
    typer.echo(f"  Detected Patches : {m.detected_patches}")
    typer.echo(f"  Total Area (m^2) : {m.total_change_area_m2:,.2f}")
    typer.echo(f"  Peak Memory (MB) : {m.peak_memory_mb:.2f}")
    typer.echo(f"  Elapsed (s)      : {m.stage_timings_sec.get('total', 0.0):.2f}")
    typer.echo(f"  prob_map.tif     : {result.prob_map_path}")
    typer.echo(f"  result.gpkg      : {result.gpkg_path}")
    typer.echo(f"  run_manifest.json: {result.manifest_path}")


@app.command("eval")
def eval_cmd(
    pred: Path = typer.Option(
        ...,
        "--pred",
        help="Path to predicted detections GeoPackage (result.gpkg).",
    ),
    gt: Path = typer.Option(
        ...,
        "--gt",
        help="Path to ground-truth polygons GeoPackage (gt.gpkg).",
    ),
    t1: Path = typer.Option(
        ...,
        "--t1",
        help="Path to primary (T1) reference GeoTIFF raster.",
    ),
    t2: Optional[Path] = typer.Option(
        None,
        "--t2",
        help="Optional path to secondary (T2) GeoTIFF raster for side-by-side error chips.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output directory for qa_metrics.json and qa_report.html.",
    ),
    top_k: int = typer.Option(
        6,
        "--top-k",
        min=0,
        help="Maximum number of largest FP and FN error chips to render.",
    ),
    iou_threshold: float = typer.Option(
        0.5,
        "--iou-threshold",
        min=0.05,
        max=1.0,
        help="IoU threshold for greedy 1-to-1 object-level matching.",
    ),
) -> None:
    """Evaluate predictions against ground truth offline and emit HTML + JSON QA reports."""
    for label, path in (("predictions", pred), ("ground truth", gt), ("T1 raster", t1)):
        if not path.exists():
            typer.echo(f"Error: {label} not found: {path}", err=True)
            raise typer.Exit(code=1)
    if t2 is not None and not t2.exists():
        typer.echo(f"Error: T2 raster not found: {t2}", err=True)
        raise typer.Exit(code=1)

    try:
        report, metrics_path, html_path = evaluate_predictions(
            pred_gpkg=pred,
            gt_gpkg=gt,
            t1_path=t1,
            t2_path=t2,
            out_dir=out,
            top_k=top_k,
            iou_threshold=iou_threshold,
        )
    except (AlignmentError, RasterioIOError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    cm = report.confusion_matrix
    pm = report.pixel_metrics
    om = report.object_metrics
    typer.echo(f"OrthoWeave QA Report (v{report.engine_version}, mode={report.mode})")
    typer.echo("-" * 60)
    typer.echo(f"  Reference CRS    : {report.reference_crs}")
    typer.echo(
        f"  Valid / Excluded : {report.valid_pixels:,} / {report.excluded_nodata_pixels:,} px"
    )
    typer.echo(
        f"  Confusion Matrix : TP={cm.tp:,}  FP={cm.fp:,}  FN={cm.fn:,}  TN={cm.tn:,}"
    )
    typer.echo(
        f"  Pixel Metrics    : UA={pm.user_accuracy:.4f}  PA={pm.producer_accuracy:.4f}  "
        f"IoU={pm.iou:.4f}  F1={pm.f1_score:.4f}  OA={pm.overall_accuracy:.4f}  Kappa={pm.kappa:.4f}"
    )
    typer.echo(
        f"  Object Metrics   : TP={om.matched_tp}  FP={om.fp_count}  FN={om.fn_count}  "
        f"P={om.precision:.4f}  R={om.recall:.4f}  F1={om.f1_score:.4f} (IoU>={om.iou_threshold:.2f})"
    )
    typer.echo(f"  Top-K Error Chips: {len(report.top_fp_patches)} FP, {len(report.top_fn_patches)} FN")
    typer.echo(f"  qa_metrics.json  : {metrics_path}")
    typer.echo(f"  qa_report.html   : {html_path}")


@app.command("profiles")
def profiles_cmd(
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Optional sensor profile name to display in detail.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON sensor profile definitions.",
    ),
) -> None:
    """List built-in offline satellite sensor profiles and canonical band mappings."""
    try:
        selected = [get_sensor_profile(name)] if name else list_sensor_profiles()
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = (
            selected[0].model_dump()
            if name
            else [p.model_dump() for p in selected]
        )
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"OrthoWeave Built-in Sensor Profiles ({len(selected)})")
    typer.echo("-" * 72)
    for p in selected:
        bands_str = ", ".join(f"{k}:{v}" for k, v in p.band_mapping.items())
        mask_str = (
            f"Yes ({p.cloud_mask_mode}, invalid={p.cloud_mask_invalid_values})"
            if p.has_cloud_mask_preset
            else "No"
        )
        typer.echo(f"[{p.name}] {p.display_name}")
        typer.echo(f"  Resolution       : {p.resolution_m}")
        typer.echo(
            f"  Bit / Scale      : {p.bit_depth}-bit / default_scale={p.default_scale_factor:g}"
        )
        typer.echo(f"  Bands (1-based)  : {bands_str}")
        typer.echo(f"  Cloud Mask Preset: {mask_str}")
        if p.description:
            typer.echo(f"  Notes            : {p.description}")


@app.command("bench")
def bench_cmd(
    size: int = typer.Option(4096, "--size", min=64, help="Synthetic image side length in pixels."),
    tile_size: int = typer.Option(512, "--tile-size", min=32, max=8192, help="Sliding-window tile size."),
    overlap: int = typer.Option(64, "--overlap", min=0, help="Overlap width in pixels."),
    blend: str = typer.Option("hann", "--blend", help="Blend kernel mode: hann | center_crop."),
    batch_size: int = typer.Option(4, "--batch-size", min=1, help="Inference batch size."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON BenchReport."),
) -> None:
    """Run an offline streaming performance & peak-memory benchmark on synthetic GeoTIFFs."""
    try:
        report = run_benchmark(
            size=size,
            tile_size=tile_size,
            overlap=overlap,
            blend_mode=blend,
            batch_size=batch_size,
        )
    except (ValueError, ValidationError, RasterioIOError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return

    st = report.stage_timings_sec
    typer.echo(f"OrthoWeave Offline Benchmark (v{report.engine_version})")
    typer.echo("-" * 60)
    typer.echo(
        f"  Synthetic Image  : {report.image_size[0]} x {report.image_size[1]} "
        f"({report.total_pixels / 1e6:.2f} MPix, 4-band uint16)"
    )
    typer.echo(
        f"  Tiling / Blend   : tile={report.tile_size}, overlap={report.overlap}, "
        f"blend={report.blend_mode}, batch={report.batch_size}"
    )
    typer.echo(
        f"  Tiles            : {report.processed_tiles} processed / "
        f"{report.skipped_empty_tiles} skipped empty / {report.total_tiles} total"
    )
    typer.echo(
        f"  Stage Timings (s): align={st.get('align', 0.0):.3f}, "
        f"infer_weave={st.get('inference_weave', 0.0):.3f}, "
        f"post_export={st.get('postprocess_export', 0.0):.3f}, "
        f"total={st.get('total', 0.0):.3f}"
    )
    typer.echo(f"  Throughput       : {report.throughput_mpix_per_sec:.2f} MPix/s")
    typer.echo(f"  Peak Heap (MB)   : {report.peak_memory_mb:.2f}")
    typer.echo(f"  Temp Cleaned     : {'Yes' if report.temp_cleaned else 'No'}")


@app.command("doctor")
def doctor_cmd(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON DoctorReport.",
    ),
) -> None:
    """Verify offline runtime environment, C-library versions, PROJ lock, and smoke test."""
    report = run_doctor()
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        if not report.healthy:
            raise typer.Exit(code=1)
        return

    status = "HEALTHY" if report.healthy else "UNHEALTHY"
    typer.echo(f"OrthoWeave Doctor (v{report.engine_version}) - [{status}]")
    typer.echo("-" * 64)
    typer.echo(
        f"  OS / Arch        : {report.platform_system} {report.platform_release} ({report.architecture})"
    )
    typer.echo(f"  Python           : {report.python_version} ({report.python_executable})")
    typer.echo(f"  PROJ Net Enabled : {report.proj_network_enabled}")
    typer.echo("")
    for check in report.checks:
        tag = "[OK]  " if check.ok else "[FAIL]"
        typer.echo(f"  {tag} {check.name}: {check.detail}")
    typer.echo("-" * 64)
    typer.echo(
        f"  Smoke Test       : {'PASS' if report.smoke_test_passed else 'FAIL'} "
        f"({report.smoke_test_elapsed_ms:.1f} ms, temp_cleaned={report.smoke_test_temp_cleaned})"
    )
    if not report.healthy:
        raise typer.Exit(code=1)


@app.command("ui")
def ui_cmd(
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Loopback host interface to bind (default: 127.0.0.1).",
    ),
    port: int = typer.Option(
        8765,
        "--port",
        min=0,
        max=65535,
        help="Port to bind (auto-probes free port when default 8765 is busy).",
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Do not automatically open the default system browser.",
    ),
) -> None:
    """Launch the offline-first local graphical workbench in your browser."""
    from orthoweave.ui.server import create_ui_server

    server = create_ui_server(host=host, port=port, auto_port=(port == 8765))
    has_static = (server.static_dir / "index.html").is_file()
    typer.echo(f"OrthoWeave Offline Workbench (v{__version__})")
    typer.echo("-" * 60)
    typer.echo(f"  Local URL   : {server.url}")
    typer.echo(f"  Static UI   : {'READY' if has_static else 'BUILD REQUIRED (web/)'}")
    typer.echo("  Network Mode: 100% Offline (PROJ network disabled, loopback only)")
    typer.echo("  Press Ctrl+C to stop the server and clean up active jobs.")

    timer: Optional[threading.Timer] = None
    if not no_browser:
        timer = threading.Timer(0.4, lambda: webbrowser.open(server.url))
        timer.daemon = True
        timer.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("\nShutting down OrthoWeave Workbench...")
    finally:
        if timer is not None:
            timer.cancel()
        server.shutdown_gracefully()


if __name__ == "__main__":
    app()
