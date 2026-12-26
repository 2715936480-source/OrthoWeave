# Changelog

All notable changes to **OrthoWeave** will be documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

## [0.1.0] - 2026-12-26

### Added

- **Phase 0（骨架与流式体检）**：
  - 标准 `src/orthoweave/` 分层工程骨架、`pyproject.toml`（仅使用 Windows 预编译 Wheel）与 `.gitignore`。
  - Pydantic v2 强校验配置契约：`ModelSpec`、`RunManifest`、`InspectReport`。
  - `orthoweave inspect` 单图/双图流式影像体检（严禁整图 `src.read()`，强制 `pyproj.network.set_network_enabled(False)`），支持异投影/异分辨率/低重叠/零重叠分级预警与 `--json` 输出。
  - 确定性合成脏数据 GeoTIFF 测试工厂（`tests/fixtures/synthetic_rasters.py`）。
- **Phase 1（零拷贝对齐与防 OOM 滑窗编织）**：
  - 基于 `rasterio.vrt.WarpedVRT` 的零拷贝单/双图对齐器 `AlignedRasterView`。
  - `TileGrid` 滑窗生成器、`hann` / `gaussian` / `center_crop` 权重核及磁盘 `np.memmap` `StreamingWeaver`，输出 Tiled + `DEFLATE` + Overviews 的 `prob_map.tif`。
  - 抽象 `BaseBackend` 与 `SpectralIndexBackend`（`ndvi`/`ndwi`/`mndwi`/`nbr`/`dndvi`/`dnbr`/`dmndwi`），新增 `sample_spectral_dndvi.yaml`。
  - 自动局部 UTM 分带真实平方米面积过滤、`shapely.make_valid` 拓扑修复、NoData 黑边裁剪保护、`pyogrio` `result.gpkg` 与 `run_manifest.json` 导出。
  - `orthoweave run` CLI 命令。
- **Phase 2（BYOM 扩展与离线定量质检）**：
  - `ONNXBackend`（支持 `NCHW`/`NHWC`、单时相/双输入/拼接输入、`auto`/`none`/`sigmoid`/`softmax` 激活及 CPU 安全回落，记录权重 SHA-256 与 ExecutionProvider）。
  - `PythonHookBackend`（动态加载 `<path.py>:<symbol>`，兼容 Windows 盘符冒号），新增 `sample_python_hook.yaml`、`sample_hook_adapter.py` 与 `sample_onnx_change_concat.yaml`。
  - `orthoweave eval` 离线质检引擎：流式像素混淆矩阵（TP/FP/FN/TN、UA/PA/IoU/F1/OA/Kappa）、对象级贪婪 IoU 匹配、Pillow Top-K 误差切片及零外部依赖单文件 `qa_report.html` + `qa_metrics.json`。
- **Phase 3（传感器预设、流式云掩膜与性能基准）**：
  - 内置 8 种国内外主流传感器档案（`sentinel2_l2a`、`landsat8_9_oli`、`gf1_wfv`、`gf1_pms`、`gf2_pms`、`gf6_wfv`、`zy3_mux`、`jl1_kf`）及符号波段名解析（兼容旧版整数波段）。
  - `orthoweave profiles [--name] [--json]` CLI 与 `sentinel2_fire_dnbr.yaml`、`gf2_vegetation_dndvi.yaml`。
  - `AlignedCloudMask` 流式云/质量掩膜管线（`--mask1`/`--mask2`，强制 `Resampling.nearest`，全云瓦片跳过与比例审计）。
  - `orthoweave bench` 标准化离线压测命令及 `docs/ARCHITECTURE_DECISIONS.md`（ADR-01 ~ ADR-06）。
- **Phase 4（诊断、离线交付与发版准备）**：
  - `orthoweave doctor [--json]` 离线环境诊断与 `64×64` 零外部数据端到端冒烟自检。
  - `scripts/build_offline_bundle.py` Windows 断网离线交付包构建脚本（含 `SHA256SUMS.txt`、纯 ASCII `install_offline.bat` / `run_doctor.bat`、`OFFLINE_INSTALL.md` 与 `--dry-run` / `--zip`）。
  - `.github/workflows/ci.yml` 双平台（Windows + Ubuntu × Python 3.11/3.12）GitHub Actions 工作流。
  - 重写 `README.md`，新增 `CHANGELOG.md` 与 `docs/RELEASE_CHECKLIST.md`。

### Fixed
- 修复 `shapely.ops.transform` 弃用警告与 `affine 3.0` `*` 运算警告，全套测试实现零警告。
- 修复 `result.gpkg` 中 `patch_id` 字段类型，强制为 `int64`（SQLite `INTEGER`）与 Python 原生 `int`。
- 修复跨块矢量化在 `EPSG:4326` 浮点步长下的 ULP 接缝裂纹（改为精确整数像素坐标 + 1px 重叠合并）。
- 修复 `nonzero_invalid` 外部云掩膜文件头声明 `nodata=0` 时被 GDAL `WarpedVRT` 反转的问题（改用 `float32` + `NaN` 填充）。
