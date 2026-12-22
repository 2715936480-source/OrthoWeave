"""Pytest fixtures backed by real temporary GeoTIFF files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.synthetic_rasters import (
    create_aligned_utm_pair,
    create_disjoint_pair,
    create_mismatched_dirty_pair,
    create_slanted_nodata_raster,
)


@pytest.fixture
def aligned_utm_pair(tmp_path: Path) -> tuple[Path, Path]:
    return create_aligned_utm_pair(tmp_path / "aligned")


@pytest.fixture
def mismatched_dirty_pair(tmp_path: Path) -> tuple[Path, Path]:
    return create_mismatched_dirty_pair(tmp_path / "dirty")


@pytest.fixture
def slanted_nodata_raster(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    return create_slanted_nodata_raster(tmp_path / "slanted")


@pytest.fixture
def disjoint_pair(tmp_path: Path) -> tuple[Path, Path]:
    return create_disjoint_pair(tmp_path / "disjoint")
