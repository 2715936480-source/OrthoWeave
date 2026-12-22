"""End-to-end streaming inference, weaving, postprocessing, and export pipeline."""

from __future__ import annotations

import time
import tracemalloc
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from orthoweave import __version__
from orthoweave.backends import BaseBackend, TileBatch, create_backend
from orthoweave.io.aligner import open_aligned_view
from orthoweave.io.exporter import compute_sha256, export_patches_gpkg, write_run_manifest
from orthoweave.postprocess.vectorizer import extract_and_filter_patches
from orthoweave.schemas.manifest import RunManifest
from orthoweave.schemas.model_spec import CloudMaskSpec, ModelSpec, NormalizationSpec
from orthoweave.sensors import get_sensor_profile
from orthoweave.tiling import StreamingWeaver, TileGrid, build_blend_kernel


@dataclass(frozen=True)
class PipelineRunResult:
    """Output paths and validated manifest returned by run_pipeline."""

    manifest: RunManifest
    prob_map_path: Path
    gpkg_path: Path
    manifest_path: Path


def _apply_norm_single(
    arr: np.ndarray,
    norm: NormalizationSpec,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Normalize a (B, C, H, W) float32 array while keeping invalid pixels at 0.0."""
    strategy = norm.strategy
    if strategy == "none":
        return arr

    out = arr.astype(np.float32, copy=True)
    if strategy == "scale":
        assert norm.scale_factor is not None
        out /= np.float32(norm.scale_factor)
    elif strategy == "scale_clip":
        if norm.scale_factor is not None:
            out /= np.float32(norm.scale_factor)
        elif norm.min_values is not None and norm.max_values is not None:
            lo = np.asarray(norm.min_values, dtype=np.float32).reshape(1, -1, 1, 1)
            hi = np.asarray(norm.max_values, dtype=np.float32).reshape(1, -1, 1, 1)
            out = (out - lo) / (hi - lo)
        c_lo, c_hi = norm.clip_range if norm.clip_range is not None else (0.0, 1.0)
        np.clip(out, c_lo, c_hi, out=out)
    elif strategy in ("zscore", "custom_mean_std"):
        assert norm.mean is not None and norm.std is not None
        if norm.scale_factor is not None:
            out /= np.float32(norm.scale_factor)
        mean = np.asarray(norm.mean, dtype=np.float32).reshape(1, -1, 1, 1)
        std = np.asarray(norm.std, dtype=np.float32).reshape(1, -1, 1, 1)
        out = (out - mean) / std
    elif strategy == "minmax":
        assert norm.min_values is not None and norm.max_values is not None
        lo = np.asarray(norm.min_values, dtype=np.float32).reshape(1, -1, 1, 1)
        hi = np.asarray(norm.max_values, dtype=np.float32).reshape(1, -1, 1, 1)
        out = (out - lo) / (hi - lo)
    elif strategy in ("percentile_clip", "percentile"):
        p_low, p_high = (
            norm.clip_percentiles if norm.clip_percentiles is not None else (2.0, 98.0)
        )
        b, c, _, _ = out.shape
        for bi in range(b):
            vm = valid_mask[bi]
            if not np.any(vm):
                continue
            for ci in range(c):
                vals = out[bi, ci][vm]
                lo = float(np.percentile(vals, p_low))
                hi = float(np.percentile(vals, p_high))
                if hi > lo:
                    clipped = np.clip(out[bi, ci], lo, hi)
                    out[bi, ci] = (clipped - lo) / (hi - lo)
                else:
                    out[bi, ci] = 0.0

    out = np.where(valid_mask[:, np.newaxis, :, :], out, 0.0).astype(np.float32, copy=False)
    return out


def apply_normalization(
    arr: np.ndarray,
    norm: NormalizationSpec,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Public normalization helper for (B, C, H, W) float32 tile batches."""
    return _apply_norm_single(arr, norm, valid_mask)


def _resolve_cloud_mask_spec(
    model_spec: ModelSpec,
    mask1: Optional[Path],
    mask2: Optional[Path],
) -> Optional[CloudMaskSpec]:
    if model_spec.cloud_mask is not None:
        return model_spec.cloud_mask if model_spec.cloud_mask.enabled else None
    if mask1 is None and mask2 is None:
        return None
    if model_spec.sensor:
        profile = get_sensor_profile(model_spec.sensor)
        if profile.has_cloud_mask_preset and profile.cloud_mask_mode:
            return CloudMaskSpec(
                enabled=True,
                mode=profile.cloud_mask_mode,  # type: ignore[arg-type]
                source="external",
                invalid_values=list(profile.cloud_mask_invalid_values) or None,
            )
    return CloudMaskSpec(enabled=True, mode="nonzero_invalid", source="external")


def run_pipeline(
    model_spec: ModelSpec,
    t1_path: str | Path,
    out_dir: str | Path,
    *,
    t2_path: Optional[str | Path] = None,
    mask1_path: Optional[str | Path] = None,
    mask2_path: Optional[str | Path] = None,
    model_spec_path: Optional[str | Path] = None,
    backend: Optional[BaseBackend] = None,
    temp_dir: Optional[str | Path] = None,
    vectorize_chunk_size: int = 2048,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> PipelineRunResult:
    """Execute full OrthoWeave streaming align -> infer/weave -> vectorize/export flow."""
    t1 = Path(t1_path)
    t2 = Path(t2_path) if t2_path is not None else None
    m1 = Path(mask1_path) if mask1_path is not None else None
    m2 = Path(mask2_path) if mask2_path is not None else None
    out = Path(out_dir)

    if model_spec.input.temporal_inputs == 2 and t2 is None:
        raise ValueError(
            f"Model '{model_spec.name}' expects 2 temporal inputs, but --t2 was not provided."
        )
    if model_spec.input.temporal_inputs == 1 and t2 is not None:
        raise ValueError(
            f"Model '{model_spec.name}' expects 1 temporal input, but --t2 was provided."
        )

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    owns_tracemalloc = not tracemalloc.is_tracing()
    if owns_tracemalloc:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    stage_timings: dict[str, float] = {}
    t_total_start = time.perf_counter()
    peak_memory_mb = 0.0

    try:
        out.mkdir(parents=True, exist_ok=True)
        prob_map_path = out / "prob_map.tif"
        gpkg_path = out / "result.gpkg"
        manifest_path = out / "run_manifest.json"

        # Stage 1: Checksums & Zero-Copy Alignment
        t_stage = time.perf_counter()
        _emit("[1/3] Hashing inputs and opening zero-copy aligned view...")
        input_list = [str(t1)] + ([str(t2)] if t2 is not None else [])
        input_sha256: dict[str, str] = {"t1": compute_sha256(t1)}
        if t2 is not None:
            input_sha256["t2"] = compute_sha256(t2)
        if m1 is not None:
            input_sha256["mask1"] = compute_sha256(m1)
        if m2 is not None:
            input_sha256["mask2"] = compute_sha256(m2)

        band_indices = [
            model_spec.input.band_mapping[name] for name in model_spec.input.input_order
        ]
        tiling = model_spec.tiling
        cloud_mask_spec = _resolve_cloud_mask_spec(model_spec, m1, m2)

        with open_aligned_view(
            t1,
            t2,
            mask1_path=m1,
            mask2_path=m2,
            cloud_mask_spec=cloud_mask_spec,
        ) as view:
            working_crs = view.crs_str
            target_resolution = view.resolution
            effective_bbox = view.bounds
            cloud_mask_applied = view.cloud_mask_applied
            cloud_mask_mode = view.cloud_mask_mode
            masked_cloud_ratio = (
                view.compute_masked_cloud_ratio(
                    band_indices,
                    nodata_policy=model_spec.input.nodata_policy,
                )
                if cloud_mask_applied
                else 0.0
            )
            grid = TileGrid(
                height=view.height,
                width=view.width,
                tile_size=tiling.tile_size,
                overlap=tiling.overlap,
                batch_size=tiling.batch_size,
            )
            stage_timings["align"] = round(time.perf_counter() - t_stage, 4)
            _emit(
                f"      Aligned grid: {view.width}x{view.height} in {working_crs}, "
                f"{grid.total_tiles} tiles (res={target_resolution[0]:.4g}x{target_resolution[1]:.4g})"
            )

            # Stage 2: Streaming Inference & Memmap Blending
            t_stage = time.perf_counter()
            _emit("[2/3] Running streaming tile inference and disk-backed weaving...")
            spec_base_dir = (
                Path(model_spec_path).resolve().parent
                if model_spec_path is not None
                else None
            )
            active_backend = (
                backend
                if backend is not None
                else create_backend(model_spec, base_dir=spec_base_dir)
            )
            runtime_meta = active_backend.get_runtime_metadata()
            total_tiles = grid.total_tiles
            processed_tiles = 0
            skipped_empty_tiles = 0
            kernel_cache: dict[tuple[bool, bool, bool, bool], np.ndarray] = {}

            def _get_kernel(is_top: bool, is_bottom: bool, is_left: bool, is_right: bool) -> np.ndarray:
                key = (is_top, is_bottom, is_left, is_right)
                if key not in kernel_cache:
                    kernel_cache[key] = build_blend_kernel(
                        tiling.tile_size,
                        tiling.overlap,
                        tiling.blend_mode,
                        is_top=is_top,
                        is_bottom=is_bottom,
                        is_left=is_left,
                        is_right=is_right,
                    )
                return kernel_cache[key]

            with active_backend if backend is None else _NullContext(active_backend):
                with StreamingWeaver(
                    height=view.height,
                    width=view.width,
                    temp_root=Path(temp_dir) if temp_dir is not None else out,
                ) as weaver:
                    for batch_positions in grid.iter_batches():
                        active_pos = []
                        t1_list = []
                        t2_list = []
                        mask_list = []

                        for pos in batch_positions:
                            t1_tile, t2_tile, valid_mask, _, _ = view.read_tile(
                                col_off=pos.col_off,
                                row_off=pos.row_off,
                                tile_size=pos.tile_size,
                                band_indices=band_indices,
                                pad_mode=tiling.pad_mode,
                                nodata_policy=model_spec.input.nodata_policy,
                            )
                            if not np.any(valid_mask):
                                skipped_empty_tiles += 1
                                continue
                            active_pos.append(pos)
                            t1_list.append(t1_tile)
                            if t2_tile is not None:
                                t2_list.append(t2_tile)
                            mask_list.append(valid_mask)

                        if not active_pos:
                            continue

                        valid_batch = np.stack(mask_list, axis=0)
                        t1_batch = apply_normalization(
                            np.stack(t1_list, axis=0),
                            model_spec.normalization,
                            valid_batch,
                        )
                        t2_batch = (
                            apply_normalization(
                                np.stack(t2_list, axis=0),
                                model_spec.normalization,
                                valid_batch,
                            )
                            if t2_list
                            else None
                        )
                        prob_batch = active_backend.infer_batch(
                            TileBatch(t1=t1_batch, t2=t2_batch, valid_mask=valid_batch)
                        )

                        for idx, pos in enumerate(active_pos):
                            kernel = _get_kernel(
                                pos.is_top, pos.is_bottom, pos.is_left, pos.is_right
                            )
                            weaver.accumulate(pos, prob_batch[idx], valid_batch[idx], kernel)
                            processed_tiles += 1

                    weaver.finalize_cog(
                        prob_map_path,
                        crs=view.crs,
                        transform=view.transform,
                        compress="deflate",
                    )

            stage_timings["inference_weave"] = round(time.perf_counter() - t_stage, 4)
            _emit(
                f"      Wrote COG prob map: {prob_map_path} "
                f"(processed={processed_tiles}, skipped_empty={skipped_empty_tiles})"
            )

        # Stage 3: Metric-Area Postprocessing, GPKG & Manifest Export
        t_stage = time.perf_counter()
        _emit("[3/3] Vectorizing, repairing topology, filtering by true UTM area_m2...")
        patches = extract_and_filter_patches(
            prob_map_path,
            model_spec.postprocess,
            chunk_size=vectorize_chunk_size,
        )
        export_patches_gpkg(patches, gpkg_path, crs=working_crs)
        total_change_area_m2 = float(sum(p.area_m2 for p in patches))
        stage_timings["postprocess_export"] = round(time.perf_counter() - t_stage, 4)
        stage_timings["total"] = round(time.perf_counter() - t_total_start, 4)

        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_memory_mb = round(peak_bytes / (1024.0 * 1024.0), 3)

        manifest = RunManifest(
            schema_version="0.1",
            engine_version=__version__,
            run_id=uuid.uuid4().hex[:12],
            status="completed",
            model_spec_path=str(model_spec_path) if model_spec_path is not None else None,
            model_name=model_spec.name,
            model_task=model_spec.task,
            model_spec_snapshot=model_spec.model_dump(mode="json"),
            model_weights_sha256=runtime_meta.get("model_weights_sha256"),
            execution_provider=runtime_meta.get("execution_provider"),
            inputs=input_list,
            input_sha256=input_sha256,
            output_dir=str(out),
            working_crs=working_crs,
            target_resolution=target_resolution,
            effective_bbox=effective_bbox,
            total_tiles=total_tiles,
            processed_tiles=processed_tiles,
            skipped_empty_tiles=skipped_empty_tiles,
            detected_patches=len(patches),
            total_change_area_m2=total_change_area_m2,
            cloud_mask_applied=cloud_mask_applied,
            cloud_mask_mode=cloud_mask_mode,
            masked_cloud_ratio=round(masked_cloud_ratio, 6),
            peak_memory_mb=peak_memory_mb,
            stage_timings_sec=stage_timings,
            outputs={
                "prob_map": str(prob_map_path),
                "result_gpkg": str(gpkg_path),
                "run_manifest": str(manifest_path),
            },
            metadata={
                "blend_mode": tiling.blend_mode,
                "tile_size": tiling.tile_size,
                "overlap": tiling.overlap,
                "threshold": model_spec.postprocess.threshold,
                "min_area_m2": model_spec.postprocess.min_area_sqm,
            },
        )
        write_run_manifest(manifest, manifest_path)
        _emit(
            f"      Done: {len(patches)} patch(es), {total_change_area_m2:,.2f} m^2, "
            f"peak={peak_memory_mb:.2f} MB, total={stage_timings['total']:.2f}s"
        )
        return PipelineRunResult(
            manifest=manifest,
            prob_map_path=prob_map_path,
            gpkg_path=gpkg_path,
            manifest_path=manifest_path,
        )
    finally:
        if owns_tracemalloc:
            tracemalloc.stop()


class _NullContext:
    def __init__(self, obj: BaseBackend) -> None:
        self._obj = obj

    def __enter__(self) -> BaseBackend:
        return self._obj

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None
