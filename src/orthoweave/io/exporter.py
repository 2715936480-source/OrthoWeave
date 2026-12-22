"""Standard GeoPackage (pyogrio) and reproducible RunManifest exporters."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyogrio.raw
import shapely

from orthoweave.postprocess.vectorizer import DetectedPatch
from orthoweave.schemas.manifest import RunManifest

GPKG_FIELDS = [
    "patch_id",
    "area_m2",
    "centroid_lon",
    "centroid_lat",
    "mean_prob",
    "max_prob",
]


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def export_patches_gpkg(
    patches: list[DetectedPatch],
    out_path: str | Path,
    crs: str,
    *,
    layer: str = "detections",
) -> Path:
    """Export validated patches to a standard GeoPackage using pyogrio."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    if patches:
        geoms_wkb = shapely.to_wkb(np.array([p.geometry for p in patches], dtype=object))
        field_data = [
            np.array([p.patch_id for p in patches], dtype=np.int64),
            np.array([p.area_m2 for p in patches], dtype=np.float64),
            np.array([p.centroid_lon for p in patches], dtype=np.float64),
            np.array([p.centroid_lat for p in patches], dtype=np.float64),
            np.array([p.mean_prob for p in patches], dtype=np.float64),
            np.array([p.max_prob for p in patches], dtype=np.float64),
        ]
    else:
        geoms_wkb = np.array([], dtype=object)
        field_data = [
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        ]

    pyogrio.raw.write(
        target,
        geoms_wkb,
        field_data,
        GPKG_FIELDS,
        layer=layer,
        driver="GPKG",
        geometry_type="MultiPolygon",
        crs=crs,
        promote_to_multi=True,
    )
    return target


def write_run_manifest(manifest: RunManifest, out_path: str | Path) -> Path:
    """Write a formatted RunManifest JSON file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return target
