"""Streaming raster I/O, zero-copy alignment, inspection, and export utilities."""

from orthoweave.io.aligner import (
    AlignedRasterView,
    AlignmentError,
    ZeroOverlapError,
    open_aligned_view,
)
from orthoweave.io.exporter import (
    GPKG_FIELDS,
    compute_sha256,
    export_patches_gpkg,
    read_gpkg_features,
    write_run_manifest,
)
from orthoweave.io.inspector import (
    compare_raster_pair,
    inspect_rasters,
    inspect_single_raster,
    iter_streaming_windows,
)

__all__ = [
    "AlignedRasterView",
    "AlignmentError",
    "GPKG_FIELDS",
    "ZeroOverlapError",
    "compare_raster_pair",
    "compute_sha256",
    "export_patches_gpkg",
    "inspect_rasters",
    "inspect_single_raster",
    "iter_streaming_windows",
    "open_aligned_view",
    "read_gpkg_features",
    "write_run_manifest",
]
