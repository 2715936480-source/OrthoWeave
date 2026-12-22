# OrthoWeave (`0.1.0-dev`)

Offline-first streaming BYOM (Bring Your Own Model) inference and QA core engine for large remote sensing imagery.

> **Current Stage — Phase 3 (`0.1.0-dev`)**: adds built-in domestic & international **satellite sensor presets** (`sentinel2_l2a`, `landsat8_9_oli`, `gf1_wfv`, `gf1_pms`, `gf2_pms`, `gf6_wfv`, `zy3_mux`, `jl1_kf`) with symbolic band resolution (`orthoweave profiles`), streaming **nearest-neighbor cloud/quality masks** (`--mask1`/`--mask2`), offline **benchmarking** (`orthoweave bench`), and engineering ADRs (`docs/ARCHITECTURE_DECISIONS.md`).

## Windows Local Setup

Requires Python 3.10–3.12 (64-bit). All dependencies use prebuilt Windows wheels (`rasterio`, `pyproj`, `shapely`, `pyogrio`, `pydantic>=2`, `typer`, `numpy`, `pyyaml`, dev: `pytest`) — no native `GDAL` compilation required.

```powershell
# 1. Create an isolated virtual environment
python -m venv .venv

# 2. Install in editable mode with dev dependencies
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 3. Verify installation
.\.venv\Scripts\orthoweave.exe --version
```

## CLI Usage (`orthoweave inspect`)

All valid-pixel statistics are computed in streaming windowed chunks (never loading a full raster into memory). PROJ network access is explicitly disabled for 100% offline execution.

```powershell
# Single-image inspection
.\.venv\Scripts\orthoweave.exe inspect path\to\t1.tif

# Dual-image alignment & overlap inspection
.\.venv\Scripts\orthoweave.exe inspect path\to\t1.tif --t2 path\to\t2.tif

# Machine-readable JSON report (InspectReport schema)
.\.venv\Scripts\orthoweave.exe inspect path\to\t1.tif --t2 path\to\t2.tif --json
```

## CLI Usage (`orthoweave run`)

Run zero-copy alignment, disk-backed streaming sliding-window inference, COG-like probability output, topology-repaired UTM metric-area filtering, and GeoPackage + manifest export:

```powershell
# Bi-temporal spectral dNDVI baseline
.\.venv\Scripts\orthoweave.exe run `
  --model configs\examples\sample_spectral_dndvi.yaml `
  --t1 path\to\t1.tif `
  --t2 path\to\t2.tif `
  --out outputs\dndvi_run
```

Generated artifacts in `--out`:
- `prob_map.tif`: Tiled (`256x256`), `DEFLATE`-compressed `float32` probability GeoTIFF with internal overviews and explicit NoData (`-1.0`).
- `result.gpkg`: Standard GeoPackage (`detections` layer) with `patch_id` (`int64`), `area_m2`, `centroid_lon`, `centroid_lat`, `mean_prob`, `max_prob`.
- `run_manifest.json`: Reproducible `RunManifest` audit log (input SHA-256, weights/hook SHA-256, ExecutionProvider, CRS, effective BBox, tile stats, model snapshot, `tracemalloc` peak memory, stage timings).

## CLI Usage (`orthoweave eval`)

Evaluate predictions against a ground-truth GeoPackage offline (excludes NoData borders, computes exact pixel confusion matrix + UA/PA/IoU/F1/OA/Kappa + object-level IoU metrics + Top-K Base64 PNG error atlas):

```powershell
.\.venv\Scripts\orthoweave.exe eval `
  --pred outputs\dndvi_run\result.gpkg `
  --gt path\to\gt.gpkg `
  --t1 path\to\t1.tif `
  --t2 path\to\t2.tif `
  --out outputs\qa_eval `
  --top-k 6
```

## CLI Usage (`orthoweave profiles` & `orthoweave bench`)

```powershell
# List built-in satellite sensor profiles
.\.venv\Scripts\orthoweave.exe profiles
.\.venv\Scripts\orthoweave.exe profiles --name sentinel2_l2a --json

# Run with external cloud/quality mask (strictly resampled with Resampling.nearest)
.\.venv\Scripts\orthoweave.exe run `
  --model configs\examples\sentinel2_fire_dnbr.yaml `
  --t1 path\to\s2_t1.tif --t2 path\to\s2_t2.tif `
  --mask1 path\to\scl_t1_20m.tif --mask2 path\to\scl_t2_20m.tif `
  --out outputs\s2_fire

# Run standardized offline streaming benchmark
.\.venv\Scripts\orthoweave.exe bench --size 2048 --tile-size 512 --overlap 64
```

See [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) for the 6 core ADRs.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Tests run against real deterministic GeoTIFF files generated in temporary directories (no `rasterio` return-value mocking).

## Repository Layout

- `src/orthoweave/schemas/`: Pydantic v2 contracts (`ModelSpec`, `RunManifest`, `InspectReport`, `QAReport`).
- `src/orthoweave/io/`: Streaming raster inspector (`inspector.py`), zero-copy `WarpedVRT` aligner (`aligner.py`), and `pyogrio` GPKG / manifest exporter (`exporter.py`).
- `src/orthoweave/tiling/`: `TileGrid`, blend kernels (`hann`, `gaussian`, `center_crop`), and disk-backed `StreamingWeaver`.
- `src/orthoweave/backends/`: `BaseBackend`, `SpectralIndexBackend`, `ONNXBackend`, `PythonHookBackend`, and registry.
- `src/orthoweave/postprocess/`: Chunked exact-pixel-merged vectorization, `shapely.make_valid` repair, and auto-UTM `area_m2` filtering.
- `src/orthoweave/qa/`: Offline confusion-matrix & object-IoU evaluator, Pillow error-chip renderer, and single-file zero-CDN HTML report generator.
- `src/orthoweave/pipeline.py`: End-to-end streaming orchestrator with `tracemalloc` tracking.
- `src/orthoweave/cli.py`: Typer CLI entry point (`orthoweave inspect`, `orthoweave run`, `orthoweave eval`).
- `configs/examples/`: Example YAML configs (`sample_change_model.yaml`, `sample_onnx_change_concat.yaml`, `sample_python_hook.yaml`, `sample_hook_adapter.py`, `sample_spectral_dndvi.yaml`).
- `tests/`: Synthetic dirty-data GeoTIFF factories, real ONNX/Hook/QA tests, and `pytest` acceptance suite.
