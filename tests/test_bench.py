"""CLI acceptance tests for `orthoweave bench`."""

from __future__ import annotations

import tempfile
from pathlib import Path

from typer.testing import CliRunner

from orthoweave import __version__
from orthoweave.cli import app
from orthoweave.schemas.bench import BenchReport

runner = CliRunner()


def test_cli_bench_json_and_cleanup() -> None:
    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.glob("orthoweave_bench_*")}

    res = runner.invoke(
        app,
        [
            "bench",
            "--size",
            "512",
            "--tile-size",
            "128",
            "--overlap",
            "32",
            "--blend",
            "hann",
            "--batch-size",
            "2",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    report = BenchReport.model_validate_json(res.stdout)
    assert report.engine_version == __version__
    assert report.image_size == (512, 512)
    assert report.total_pixels == 512 * 512
    assert report.skipped_empty_tiles >= 1
    assert report.throughput_mpix_per_sec > 0.0
    assert report.peak_memory_mb > 0.0
    assert report.temp_cleaned is True

    after = {p.name for p in tmp_root.glob("orthoweave_bench_*")}
    assert after == before


def test_cli_bench_text_center_crop() -> None:
    res = runner.invoke(
        app,
        [
            "bench",
            "--size",
            "512",
            "--tile-size",
            "128",
            "--overlap",
            "32",
            "--blend",
            "center_crop",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "OrthoWeave Offline Benchmark" in res.stdout
    assert "Throughput" in res.stdout
    assert "Temp Cleaned     : Yes" in res.stdout
