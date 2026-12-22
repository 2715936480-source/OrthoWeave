"""CLI tests for `orthoweave` using Typer CliRunner against real GeoTIFFs."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from orthoweave.cli import app
from orthoweave.schemas import InspectReport

runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "orthoweave 0.1.0-dev" in result.stdout


def test_cli_inspect_single_text(aligned_utm_pair: tuple[Path, Path]) -> None:
    t1, _ = aligned_utm_pair
    result = runner.invoke(app, ["inspect", str(t1)])
    assert result.exit_code == 0
    assert "EPSG:32650" in result.stdout
    assert "512 x 512" in result.stdout
    assert "100.00%" in result.stdout


def test_cli_inspect_single_json(aligned_utm_pair: tuple[Path, Path]) -> None:
    t1, _ = aligned_utm_pair
    result = runner.invoke(app, ["inspect", str(t1), "--json"])
    assert result.exit_code == 0
    report = InspectReport.model_validate_json(result.stdout)
    assert report.mode == "single"
    assert report.t1.epsg == 32650
    assert report.engine_version == "0.1.0-dev"


def test_cli_inspect_pair_dirty_json(
    mismatched_dirty_pair: tuple[Path, Path],
) -> None:
    t1, t2 = mismatched_dirty_pair
    result = runner.invoke(app, ["inspect", str(t1), "--t2", str(t2), "--json"])
    assert result.exit_code == 0
    report = InspectReport.model_validate_json(result.stdout)
    assert report.mode == "pair"
    codes = {a.code for a in report.alerts}
    assert {"CRS_MISMATCH", "RESOLUTION_MISMATCH", "LOW_OVERLAP"}.issubset(codes)


def test_cli_inspect_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.tif"
    result = runner.invoke(app, ["inspect", str(missing)])
    assert result.exit_code != 0
