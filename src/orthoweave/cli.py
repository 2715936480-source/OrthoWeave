"""Typer CLI entry point for OrthoWeave."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rasterio.errors import RasterioIOError

from orthoweave import __version__
from orthoweave.io.inspector import inspect_rasters
from orthoweave.schemas.inspect import InspectReport, RasterInspectSummary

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
