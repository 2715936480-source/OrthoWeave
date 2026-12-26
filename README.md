# OrthoWeave (`0.2.0`)

[![CI](https://github.com/2715936480-source/OrthoWeave/actions/workflows/ci.yml/badge.svg)](https://github.com/2715936480-source/OrthoWeave/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/2715936480-source/OrthoWeave?color=blue)](https://github.com/2715936480-source/OrthoWeave/releases)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Offline First](https://img.shields.io/badge/Mode-Offline--First-2ea44f)

**离线优先的遥感大影像 BYOM（自带模型）流式推理、无缝编织与定量质检核心引擎。**

专为断网机房、科研院所与工程生产环境设计：零隐式联网、零重型框架强绑、零整图内存爆炸，开箱兼容 Windows x64 预编译 Wheel。

---

## 核心命令总览（7 大子命令）

| 命令 | 用途 |
|---|---|
| `orthoweave inspect` | 单图/双图流式影像体检（CRS、分辨率、分块、Overviews、有效像元比例、交集与分级预警） |
| `orthoweave profiles` | 查看内置 8 种国内外主流卫星传感器档案与标准波段映射 |
| `orthoweave run` | 零拷贝 `WarpedVRT` 对齐 + 磁盘 `memmap` 防 OOM 滑窗编织 + 真实 UTM 面积过滤 + GPKG/Manifest 导出 |
| `orthoweave eval` | 离线定量质检（混淆矩阵、UA/PA/IoU/F1/OA/Kappa、对象级匹配及零 CDN 单文件 `qa_report.html`） |
| `orthoweave ui` | 启动本地离线图形工作台（仅监听 `127.0.0.1`，纯标准库托管预编译 React + TypeScript 静态资源） |
| `orthoweave bench` | 标准化离线合成压测（阶段耗时、吞吐率 MPix/s、`tracemalloc` 峰值堆内存） |
| `orthoweave doctor` | 2 秒环境诊断（Python/GDAL/PROJ/GEOS/ORT 版本、PROJ 断网锁校验与微缩端到端冒烟测试） |

---

## 3 分钟快速上手（Windows 本地开发环境）

```powershell
# 1. 创建独立虚拟环境（Python 3.10~3.12，64 位）
python -m venv .venv

# 2. 以可编辑模式安装（全部使用预编译 Wheel，无需编译 GDAL）
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 3. 离线环境自检
.\.venv\Scripts\orthoweave.exe doctor

# 4. 查看内置传感器预设
.\.venv\Scripts\orthoweave.exe profiles

# 5. 运行双时相光谱变化检测
.\.venv\Scripts\orthoweave.exe run `
  --model configs\examples\sentinel2_fire_dnbr.yaml `
  --t1 path\to\s2_t1.tif --t2 path\to\s2_t2.tif `
  --mask1 path\to\scl_t1_20m.tif --mask2 path\to\scl_t2_20m.tif `
  --out outputs\s2_fire

# 6. 运行离线定量质检（输出 qa_metrics.json 与纯离线 qa_report.html）
.\.venv\Scripts\orthoweave.exe eval `
  --pred outputs\s2_fire\result.gpkg `
  --gt path\to\gt.gpkg `
  --t1 path\to\s2_t1.tif --t2 path\to\s2_t2.tif `
  --out outputs\qa_eval --top-k 6
```

---

## 极简 `model.yaml` 示例

支持 `spectral_formula`、`onnx`（`NCHW`/`NHWC`、`dual_input`/`concat`、`sigmoid`/`softmax`）与 `python_hook`（`<path.py>:<symbol>`）三种后端，并兼容符号波段名与整数波段列表：

```yaml
schema_version: "0.1"
name: "sentinel2_fire_dnbr"
sensor: "sentinel2_l2a"
task: "spectral_index"
backend:
  type: "spectral_formula"
  formula: "dnbr"
  params: { direction: "decrease", mapping: "linear", low: 0.1, high: 0.66 }
input:
  temporal_inputs: 2
  bands: ["NIR", "SWIR2"]
cloud_mask:
  enabled: true
  mode: "sentinel2_scl"
normalization:
  strategy: "scale"
tiling:
  tile_size: 512
  overlap: 64
  blend_mode: "hann"
  batch_size: 4
postprocess:
  threshold: 0.5
  min_area_m2: 1000.0
  simplify_tolerance_m: 5.0
```

更多开箱配置见 `configs/examples/`：`sample_spectral_dndvi.yaml`、`sentinel2_fire_dnbr.yaml`、`gf2_vegetation_dndvi.yaml`、`sample_change_model.yaml`、`sample_onnx_change_concat.yaml`、`sample_python_hook.yaml`。

---

## 本地离线图形工作台（`orthoweave ui`）

由 Python 标准库 `ThreadingHTTPServer` 托管预编译 React + TypeScript 静态资源（随 Wheel 内置分发），**零外部 CDN、零在线瓦片、零数据库、最终用户无需 Node.js**；服务严格仅监听 `127.0.0.1`，所有写操作强制校验会话级 `X-OrthoWeave-Token`。

- **环境体检（Doctor）**：一键查看 OS/Python/GDAL/PROJ/ONNX Providers、PROJ 离线锁状态与冒烟测试结果。
- **传感器档案库（Profiles）**：检索内置 8 种国内外卫星传感器波段映射、量化位数与云掩膜支持。
- **影像流式体检（Inspect）**：可视化选取本地 T1 / 可选 T2 影像，查看坐标系、分辨率、重叠率与分级预警。
- **推理与编织任务台（Run Studio）**：加载示例或自定义 `model.yaml`，图形化选择影像/云掩膜与输出目录，实时滚动终端日志、支持强制取消，并展示 `run_manifest.json` 关键结果摘要。
- **结果交互检视器（Viewer）**：支持 T1/T2 双期卷帘对比、滚轮缩放与拖拽平移、`prob_map.tif` 概率热力图透明度叠加（0%–100%）以及 `result.gpkg` 矢量图斑明细表点击高亮联动。
- **离线定量质检（Eval QA）**：执行 `orthoweave eval` 并安全内嵌离线 `qa_report.html` 报告预览。

启动方式：

```powershell
# CLI 启动（默认监听 127.0.0.1:8765 并自动打开浏览器）
.\.venv\Scripts\orthoweave.exe ui
```

在 Windows 离线交付包中，安装完成后直接双击根目录的 **`start_ui.bat`** 即可启动工作台。

---

## ArcGIS 兼容工具箱（`integrations/arcgis/OrthoWeave.pyt`）

提供单文件、**Python 2.7 / 3.x 双兼容、严格纯 ASCII 英文**（杜绝 ArcMap 10.x 跨区域 GBK 中文乱码）的地理处理工具箱，采用**进程隔离 + CLI 子进程桥接**架构，自动清洗宿主注入的冲突环境变量（`PYTHONHOME`、`PYTHONPATH`、`PROJ_LIB`、`PROJ_DATA`、`GDAL_DATA`、`CONDA_PREFIX`），零 DLL 冲突兼容 **ArcMap 10.x** 与 **ArcGIS Pro**，全程离线运行。

内置 5 个地理处理工具：

1. `01 Environment Doctor`
2. `02 Inspect Imagery`
3. `03 Run Inference & Weaving`
4. `04 Evaluate QA Report`
5. `05 Launch Offline Workbench`

详细挂载步骤与参数说明见 [docs/ARCGIS_TOOLBOX_GUIDE.md](docs/ARCGIS_TOOLBOX_GUIDE.md)。

> *免责声明：ArcGIS、ArcMap 与 ArcGIS Pro 为 Esri 注册商标；OrthoWeave 为独立开源项目，与 Esri 无关联或背书关系。*

---

## Windows 断网内网离线安装

在联网打包机执行：

```powershell
.\.venv\Scripts\python.exe scripts\build_offline_bundle.py --out dist\orthoweave-0.2.0-win64 --zip
```

将生成的 `dist/orthoweave-0.2.0-win64.zip` 拷贝至断网目标机并解压：

- 执行 `install_offline.bat` 完成断网 `.venv` 创建、`--no-index` 安装与 `orthoweave doctor` 自动验收；
- 安装完成后双击 `start_ui.bat` 启动本地离线图形工作台；
- 在 ArcMap 10.x / ArcGIS Pro 中添加根目录 `OrthoWeave.pyt` 即可零配置自动命中同级 `.venv\Scripts\orthoweave.exe`。

---

## 实测性能基准

### 1. 标准化合成压测（`orthoweave bench`，Windows x64 本机实测）

4 波段 `uint16`，`hann` 加权融合，`tile=512`，`overlap=64`，含空块跳过、COG 写出与矢量导出：

| 影像尺寸 | 总像素 | 瓦片数（处理/跳过/总数） | 总耗时 | 端到端吞吐 | `tracemalloc` 峰值堆内存 |
|---|---:|---:|---:|---:|---:|
| `2048 × 2048` | 4.19 MPix | 24 / 1 / 25 | 1.49 s | 2.81 MPix/s | 97.06 MB |
| `4096 × 4096` | 16.78 MPix | 64 (OOM 回归测试) | < 8 s | — | < 150 MB (硬红线通过) |

> 注：以上数据来自本机 Windows Python 3.12 实测输出（`align=0.035s, infer_weave=1.272s, post_export=0.170s`）；不同磁盘与 CPU 性能会有差异，可在目标机执行 `orthoweave bench --size 2048` 复测。

### 2. Stage 3 后处理定向优化（真实双期 10m Sentinel-2 L2A `1960 × 2230` 高碎斑场景）

通过 GDAL `sieve` 位与快路径、仅对跨块接缝做 `unary_union`、局部 UTM 零重投影快路径与 `pyproj.Transformer` 缓存，以及紧凑单次栅格化 + `bincount`/`maximum.at` 向量化概率统计，在保持图斑几何合法率 `100%`、20m→10m 云遮蔽区严格零泄漏的前提下大幅降低后处理耗时：

| 指标 | 优化前（`v0.1.0`） | 优化后（`v0.2.0`） | 提升幅度 |
|---|---:|---:|---:|
| `postprocess_export`（含 `tracemalloc`） | 17.36 s | 4.25 s | **4.08×** |
| `postprocess_export`（无 `tracemalloc` 纯墙钟） | — | 2.13 s | **5.54×** |
| 端到端总耗时（对齐 + 推理 + 后处理） | 20.45 s | 7.43 s | **2.75×** |
| 峰值内存 | 125.03 MB | 125.03 MB | 持平零劣化 |

---

## 文档索引

- [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md)：6 项核心架构决策记录（ADR-01 ~ ADR-06）
- [docs/ARCGIS_TOOLBOX_GUIDE.md](docs/ARCGIS_TOOLBOX_GUIDE.md)：ArcGIS 兼容 Python 工具箱使用指南与免责声明
- [CHANGELOG.md](CHANGELOG.md)：版本变更记录（Keep a Changelog）
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md)：手动发版核对清单
