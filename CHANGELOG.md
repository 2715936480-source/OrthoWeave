# Changelog

All notable changes to **OrthoWeave** will be documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

## [0.2.0] - 2026-12-26

### Added

- **本地离线图形工作台（`orthoweave ui`，UI Wave 1 / Wave 2）**：
  - 新增纯 Python 标准库本地 HTTP 服务（`src/orthoweave/ui/`），严格绑定 `127.0.0.1`、启用会话级 `X-OrthoWeave-Token` 校验，托管预编译 React + TypeScript 静态资源（`src/orthoweave/ui/static/`），零外部 CDN、零在线瓦片、零数据库、零新增 Python 运行时依赖，最终用户无需 Node.js。
  - 覆盖 6 大视图与工作流：环境体检（Doctor）、8 种卫星传感器档案库（Profiles）、影像流式体检（Inspect）、推理与编织任务台（Run Studio，含实时增量日志与强制取消）、结果交互检视器（T1/T2 双期卷帘对比、缩放平移、`prob_map.tif` 透明度热力叠加与 `result.gpkg` 图斑明细点击高亮联动）、离线定量质检工作台（`Eval` 及 `qa_report.html` 安全内嵌预览）。
- **ArcGIS 兼容 Python 工具箱（`integrations/arcgis/OrthoWeave.pyt`）**：
  - 新增单文件、Python 2.7 / 3.x 双兼容、严格纯 ASCII 英文的子进程桥接工具箱，自动清洗宿主冲突环境变量（`PYTHONHOME`、`PYTHONPATH`、`PROJ_LIB`、`PROJ_DATA`、`GDAL_DATA`、`CONDA_PREFIX`），零 DLL 冲突兼容 ArcMap 10.x 与 ArcGIS Pro。
  - 挂载 5 个地理处理工具（`01 Environment Doctor` / `02 Inspect Imagery` / `03 Run Inference & Weaving` / `04 Evaluate QA Report` / `05 Launch Offline Workbench`），新增 `docs/ARCGIS_TOOLBOX_GUIDE.md` 与独立开源免责声明，并补充 AST 语法兼容性与真实 CLI 桥接测试。
- **Windows 离线交付包集成**：
  - `scripts/build_offline_bundle.py` 新增 `start_ui.bat` 与 `OrthoWeave.pyt` 打包集成并纳入 `SHA256SUMS.txt` 校验清单，同步更新 `OFFLINE_INSTALL.md` 与打包校验测试。

### Performance

- **Stage 3 后处理与矢量化定向优化（`postprocess_export`）**：
  - 落地 bounded-RAM GDAL `sieve` 位与快路径、仅对跨块接缝执行 `unary_union`、局部 UTM 零重投影快路径与 `pyproj.Transformer` 缓存、精准无效云区裁剪，以及单次紧凑栅格化 + `np.bincount` / `np.maximum.at` 向量化概率统计。
  - 在真实双期 10m Sentinel-2 L2A（`1960 × 2230` 高碎斑场景）实测中，`postprocess_export` 从 `17.36 s` 降至 `4.25 s`（`4.08×` 加速；关闭 `tracemalloc` 纯墙钟 `2.13 s` / `5.54×`），整条端到端耗时从 `20.45 s` 降至 `7.43 s`，峰值内存稳定在 `125.03 MB`，图斑几何合法率 `100%`、20m→10m 云区严格零泄漏。
  - 新增高碎斑性能与等价性回归测试（`tests/test_postprocess_perf_and_equiv.py`）。

### Fixed

- 修复 Windows Winsock 下未认证 `POST` 请求提前关闭连接触发 `WinError 10053` 的问题（在 `server.py` 响应前排空请求体）。
- 修复 `src/orthoweave/ui/preview.py` 中 `affine` `*` 运算符的 `PendingDeprecationWarning`。
- 将 `integrations/arcgis/OrthoWeave.pyt` 全文件统一为严格纯 ASCII 英文，彻底解决 ArcMap 10.x 按本地 GBK 读取 UTF-8 标签导致的中文乱码问题，并在测试中加入纯 ASCII 硬校验。
- 修复四平台 GitHub Actions CI 中 Windows 全局 Python 环境下查找 `orthoweave.exe` 的路径覆盖问题（补充 `shutil.which`、`sysconfig.get_path("scripts")` 与 `Scripts\orthoweave.exe`）及 Rich/Typer ANSI 彩色转义符干扰 `ui --help` 断言的问题。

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
