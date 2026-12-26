# OrthoWeave (`0.1.0`)

[![CI](https://github.com/2715936480-source/OrthoWeave/actions/workflows/ci.yml/badge.svg)](https://github.com/2715936480-source/OrthoWeave/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/2715936480-source/OrthoWeave?color=blue)](https://github.com/2715936480-source/OrthoWeave/releases)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Offline First](https://img.shields.io/badge/Mode-Offline--First-2ea44f)

**离线优先的遥感大影像 BYOM（自带模型）流式推理、无缝编织与定量质检核心引擎。**

专为断网机房、科研院所与工程生产环境设计：零隐式联网、零重型框架强绑、零整图内存爆炸，开箱兼容 Windows x64 预编译 Wheel。

---

## 核心命令总览（6 大子命令）

| 命令 | 用途 |
|---|---|
| `orthoweave inspect` | 单图/双图流式影像体检（CRS、分辨率、分块、Overviews、有效像元比例、交集与分级预警） |
| `orthoweave profiles` | 查看内置 8 种国内外主流卫星传感器档案与标准波段映射 |
| `orthoweave run` | 零拷贝 `WarpedVRT` 对齐 + 磁盘 `memmap` 防 OOM 滑窗编织 + 真实 UTM 面积过滤 + GPKG/Manifest 导出 |
| `orthoweave eval` | 离线定量质检（混淆矩阵、UA/PA/IoU/F1/OA/Kappa、对象级匹配及零 CDN 单文件 `qa_report.html`） |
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

## Windows 断网内网离线安装

在联网打包机执行：

```powershell
.\.venv\Scripts\python.exe scripts\build_offline_bundle.py --zip
```

将生成的 `dist/orthoweave-offline-win64.zip` 拷贝至断网目标机并解压，直接执行 `install_offline.bat` 即可完成断网 `.venv` 创建、`--no-index` 安装与 `orthoweave doctor` 自动验收。

---

## 实测性能基准（Phase 3 Windows x64 本机实测）

`orthoweave bench`（4 波段 `uint16`，`hann` 加权融合，`tile=512`，`overlap=64`，含空块跳过、COG 写出与矢量导出）：

| 影像尺寸 | 总像素 | 瓦片数（处理/跳过/总数） | 总耗时 | 端到端吞吐 | `tracemalloc` 峰值堆内存 |
|---|---:|---:|---:|---:|---:|
| `2048 × 2048` | 4.19 MPix | 24 / 1 / 25 | 1.49 s | 2.81 MPix/s | 97.06 MB |
| `4096 × 4096` | 16.78 MPix | 64 (OOM 回归测试) | < 8 s | — | < 150 MB (硬红线通过) |

> 注：以上数据来自本机 Windows Python 3.12 实测输出（`align=0.035s, infer_weave=1.272s, post_export=0.170s`）；不同磁盘与 CPU 性能会有差异，可在目标机执行 `orthoweave bench --size 2048` 复测。

---

## 文档索引

- [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md)：6 项核心架构决策记录（ADR-01 ~ ADR-06）
- [CHANGELOG.md](CHANGELOG.md)：版本变更记录（Keep a Changelog）
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md)：手动发版核对清单
