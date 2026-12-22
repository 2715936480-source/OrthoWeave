# OrthoWeave (`0.1.0-dev`)

Offline-first streaming BYOM (Bring Your Own Model) inference and QA core engine for large remote sensing imagery.

> **Current Stage — Phase 1 (`0.1.0-dev`)**: environment setup, Pydantic v2 config contracts (`schemas/`), streaming raster inspection (`orthoweave inspect`), zero-copy `WarpedVRT` multi-source alignment, disk-backed `np.memmap` sliding-window weaving, `BaseBackend` + `SpectralIndexBackend`, true UTM metric-area postprocessing, GeoPackage/manifest export, and `orthoweave run`. ONNX Runtime, evaluation/QA commands, web servers, and UI components are deferred to Phase 2+.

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
- `result.gpkg`: Standard GeoPackage (`detections` layer) with `patch_id`, `area_m2`, `centroid_lon`, `centroid_lat`, `mean_prob`, `max_prob`.
- `run_manifest.json`: Reproducible `RunManifest` audit log (input SHA-256, CRS, effective BBox, tile stats, model snapshot, `tracemalloc` peak memory, stage timings).

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Tests run against real deterministic GeoTIFF files generated in temporary directories (no `rasterio` return-value mocking).

## Repository Layout

- `src/orthoweave/schemas/`: Pydantic v2 contracts (`ModelSpec`, `RunManifest`, `InspectReport`).
- `src/orthoweave/io/`: Streaming raster inspector (`inspector.py`), zero-copy `WarpedVRT` aligner (`aligner.py`), and `pyogrio` GPKG / manifest exporter (`exporter.py`).
- `src/orthoweave/tiling/`: `TileGrid`, blend kernels (`hann`, `gaussian`, `center_crop`), and disk-backed `StreamingWeaver`.
- `src/orthoweave/backends/`: `BaseBackend` interface, `SpectralIndexBackend`, and registry.
- `src/orthoweave/postprocess/`: Chunked vectorization, `shapely.make_valid` repair, and auto-UTM `area_m2` filtering.
- `src/orthoweave/pipeline.py`: End-to-end streaming orchestrator with `tracemalloc` tracking.
- `src/orthoweave/cli.py`: Typer CLI entry point (`orthoweave inspect` & `orthoweave run`).
- `src/orthoweave/qa/`: Reserved Phase 2+ QA/eval module.
- `configs/examples/`: Example YAML configs (`sample_change_model.yaml`, `sample_spectral_dndvi.yaml`).
- `tests/`: Synthetic dirty-data GeoTIFF factories and `pytest` acceptance suite.
