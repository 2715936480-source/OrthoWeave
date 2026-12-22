# OrthoWeave (`0.1.0-dev`)

Offline-first streaming BYOM (Bring Your Own Model) inference and QA core engine for large remote sensing imagery.

> **Current Stage — Phase 0 (`0.1.0-dev`)**: environment setup, project skeleton, Pydantic v2 config contracts (`schemas/`), streaming raster inspection (`orthoweave inspect`), and synthetic dirty-data test suite. Deep learning inference backends, tiling pipelines, postprocessing, and web/UI components are deferred to later phases.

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

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Tests run against real deterministic GeoTIFF files generated in temporary directories (no `rasterio` return-value mocking).

## Repository Layout

- `src/orthoweave/schemas/`: Pydantic v2 contracts (`ModelSpec`, `RunManifest`, `InspectReport`).
- `src/orthoweave/io/`: Streaming raster inspector (`inspector.py`).
- `src/orthoweave/cli.py`: Typer CLI entry point (`orthoweave`).
- `src/orthoweave/tiling/`, `backends/`, `postprocess/`, `qa/`: Reserved Phase 1+ modules.
- `configs/examples/sample_change_model.yaml`: Example bi-temporal change detection `ModelSpec`.
- `tests/`: Synthetic dirty-data GeoTIFF factories and `pytest` suite.
