"""Real-file tests for OrthoWeave streaming raster inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import rasterio

from orthoweave import __version__
from orthoweave.io.inspector import inspect_rasters, inspect_single_raster


def test_single_aligned_utm(aligned_utm_pair: tuple[Path, Path]) -> None:
    t1, _ = aligned_utm_pair
    report = inspect_rasters(t1)

    assert report.mode == "single"
    assert report.engine_version == __version__
    assert report.highest_severity == "ok"

    s = report.t1
    assert s.crs == "EPSG:32650"
    assert s.epsg == 32650
    assert s.is_geographic is False
    assert s.width == 512
    assert s.height == 512
    assert s.band_count == 4
    assert s.dtype == "uint16"
    assert s.resolution == pytest.approx((10.0, 10.0))
    assert s.nodata == 0.0
    assert s.valid_pixel_ratio == pytest.approx(1.0)
    assert s.empty_block_count == 0
    assert s.is_tiled is True
    assert s.has_overviews is True
    assert s.is_cog_like is True


def test_single_slanted_nodata_and_empty_blocks(
    slanted_nodata_raster: tuple[Path, dict[str, Any]],
) -> None:
    path, meta = slanted_nodata_raster
    summary = inspect_single_raster(path)

    assert summary.total_pixels == meta["expected_total_pixels"]
    assert summary.valid_pixels == meta["expected_valid_pixels"]
    assert summary.valid_pixel_ratio == pytest.approx(
        meta["expected_valid_ratio"], abs=1e-9
    )
    assert summary.empty_block_count >= meta["expected_min_empty_blocks"]
    assert summary.total_block_count == 16  # 512/128 = 4x4

    alert_codes = {a.code for a in summary.alerts}
    assert "EMPTY_BLOCKS_DETECTED" in alert_codes


def test_streaming_reads_always_pass_window(
    monkeypatch: pytest.MonkeyPatch,
    slanted_nodata_raster: tuple[Path, dict[str, Any]],
) -> None:
    """Pass-through spy verifying read() is NEVER called without window= (no mocking)."""
    path, _ = slanted_nodata_raster
    recorded_windows: list[Any] = []
    real_read = rasterio.io.DatasetReader.read

    def spy_read(self: rasterio.io.DatasetReader, *args: Any, **kwargs: Any) -> Any:
        window = kwargs.get("window")
        assert window is not None, "Full-raster read without window= detected!"
        recorded_windows.append(window)
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(rasterio.io.DatasetReader, "read", spy_read)
    summary = inspect_single_raster(path)

    assert summary.total_block_count == 16
    assert len(recorded_windows) == 16


def test_pair_aligned_utm(aligned_utm_pair: tuple[Path, Path]) -> None:
    t1, t2 = aligned_utm_pair
    report = inspect_rasters(t1, t2)

    assert report.mode == "pair"
    assert report.comparison is not None
    cmp = report.comparison
    assert cmp.crs_match is True
    assert cmp.resolution_match is True
    assert cmp.has_overlap is True
    assert cmp.overlap_ratio_t1 == pytest.approx(1.0, abs=1e-4)
    assert cmp.overlap_ratio_t2 == pytest.approx(1.0, abs=1e-4)
    assert report.highest_severity == "ok"


def test_pair_mismatched_dirty_crs_res_overlap(
    mismatched_dirty_pair: tuple[Path, Path],
) -> None:
    t1, t2 = mismatched_dirty_pair
    report = inspect_rasters(t1, t2)

    assert report.mode == "pair"
    assert report.t1.crs == "EPSG:32650"
    assert report.t2 is not None
    assert report.t2.crs == "EPSG:4326"
    assert report.t2.is_tiled is False
    assert report.t2.has_overviews is False

    cmp = report.comparison
    assert cmp is not None
    assert cmp.crs_match is False
    assert cmp.resolution_match is False
    assert cmp.has_overlap is True
    assert cmp.intersection_bbox is not None
    assert 0.05 < cmp.overlap_ratio_t1 < 0.8

    alert_codes = {a.code for a in report.alerts}
    assert {"CRS_MISMATCH", "RESOLUTION_MISMATCH", "LOW_OVERLAP", "NOT_TILED", "NO_OVERVIEWS"}.issubset(
        alert_codes
    )


def test_pair_disjoint_zero_overlap(disjoint_pair: tuple[Path, Path]) -> None:
    t1, t2 = disjoint_pair
    report = inspect_rasters(t1, t2)

    assert report.mode == "pair"
    assert report.comparison is not None
    cmp = report.comparison
    assert cmp.crs_match is True
    assert cmp.has_overlap is False
    assert cmp.intersection_bbox is None
    assert cmp.overlap_ratio_t1 == 0.0
    assert cmp.overlap_ratio_t2 == 0.0
    assert report.highest_severity == "critical"

    zero_alerts = [a for a in report.alerts if a.code == "ZERO_OVERLAP"]
    assert len(zero_alerts) == 1
    assert zero_alerts[0].severity == "critical"
