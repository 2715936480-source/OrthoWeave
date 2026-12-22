# OrthoWeave 架构决策记录（ADR）

本文档记录 `OrthoWeave (0.1.0-dev)` 核心引擎的 6 项关键工程决策。每项决策均严格对应当前代码实现，而非规划性设想。

---

## ADR-01：离线优先与 `pyproj` 强制断网策略

- **背景**：遥感生产环境、内网机房与野外应急任务普遍不具备稳定公网，隐式下载 PROJ 格网文件或在线字体/脚本会导致运行卡死或不可复现。
- **决策**：
  - 在 `inspector.py`、`aligner.py`、`vectorizer.py`、`evaluator.py` 与测试夹具模块加载时显式调用 `pyproj.network.set_network_enabled(False)`。
  - 所有 `pyproj.Transformer.from_crs(...)` 均显式传递 `always_xy=True`，消除经纬度轴顺序歧义。
  - 质检报告 `qa_report.html`（`src/orthoweave/qa/report.py`）采用内联 CSS、系统字体及 Base64 PNG 切片，不包含任何 `http://` 或 `https://` 外部资源引用。
- **权衡**：极少数需要高精度大地水准面/本地格网转换的场景需由用户离线预置本地 PROJ 数据，换取了 100% 可复现与零隐式联网风险。

---

## ADR-02：`WarpedVRT` 零拷贝异源对齐与分类掩膜最近邻重采样约束

- **背景**：双时相或多源影像常存在异投影（如 `EPSG:32650` vs `EPSG:4326`）、异分辨率及仅部分空间重叠；传统做法会先把整景 T2 重投影落地为巨型中间 GeoTIFF，浪费磁盘与 I/O。
- **决策**：
  - `AlignedRasterView`（`src/orthoweave/io/aligner.py`）使用 `rasterio.vrt.WarpedVRT` 在内存中按窗口即时重投影 T2 至 T1 的 CRS、分辨率及精确交集网格（Intersection Window）；零空间交集时直接抛出 `ZeroOverlapError` 并以非零码退出。
  - 同 CRS 且同分辨率时连续影像采用 `Resampling.nearest`，异投影或异分辨率时采用 `Resampling.bilinear`；若 T2 未声明 `nodata`，以 `dtype="float32", nodata=NaN` 区分影像外无效区与合法 `0` 值。
  - `AlignedCloudMask`（`src/orthoweave/io/cloud_mask.py`）对齐外挂或内嵌云/质量掩膜（如 20m Sentinel-2 SCL 对齐至 10m 影像）时，**强制锁定 `Resampling.nearest`**，且在 `nonzero_invalid` 模式下不将 `0` 设为 `src_nodata`，避免插值产生非法中间类别或误删晴空像元。
- **权衡**：重投影计算在每次窗口读取时按需发生，CPU 略高于预物化方案，但彻底消除了巨型临时重投影影像，且保证了分类掩膜语义不被破坏。

---

## ADR-03：磁盘 `np.memmap` 流式编织与汉宁窗去拼缝设计

- **背景**：大尺寸遥感影像（如 `4096×4096` 乃至 `20000×20000`）若在内存中分配整图 `float32` 概率与权重累加数组，极易触发 OOM，且硬切滑窗拼接会在接缝处产生明显阶跃伪影。
- **决策**：
  - `StreamingWeaver`（`src/orthoweave/tiling/weaver.py`）在临时目录创建两个磁盘内存映射文件（`numerator.dat`、`denominator.dat`）并按行分块零初始化，Python 堆内存仅与 `tile_size × batch_size` 成正比。
  - `build_blend_kernel`（`src/orthoweave/tiling/kernels.py`）支持余弦过渡 `hann`（Tukey）、`gaussian` 与 `center_crop` / `crop_core` 权重核，并对影像外边界权重钳制为 `1.0`；全 NoData / 全云瓦片在推理前直接跳过，推理写回前强制屏蔽无效像元。
  - 融合结束后分块写出 `256×256` 内部 Tiled、`DEFLATE` 压缩、NoData `-1.0` 并构建内部金字塔（Overviews）的 `prob_map.tif`，显式关闭 Windows `mmap` 句柄后删除临时目录。
- **权衡**：磁盘顺序/局部随机读写会引入轻微文件系统开销，但在 `4096×4096` 压测下可将 Python 峰值堆内存严格控制在低水位（百 MB 以内）。

---

## ADR-04：整数像素坐标 1px 重叠跨块拓扑合并策略

- **背景**：在 `EPSG:4326` 等非整数步长仿射变换下，若按分块窗口分别在世界坐标中执行 `rasterio.features.shapes` 再做 `unary_union`，相邻块边界会产生极小的浮点 ULP 缝隙，导致同一连通图斑被硬劈为多个多边形。
- **决策**：
  - `extract_and_filter_patches`（`src/orthoweave/postprocess/vectorizer.py`）以 `chunk_size + 1` 的 1 像素重叠窗口流式读取二值前景，在**精确整数像素坐标**（`Affine(1, 0, c0, 0, 1, r0)`）下提取多边形并执行 `shapely.unary_union`。
  - 完成无误差跨块拓扑合并后，再对每个连通多边形一次性通过 `src.transform` 与 `shapely.transform(..., interleaved=False)` 映射回世界坐标系，并统一用 `shapely.make_valid` 修复潜在自相交。
- **权衡**：先在整数格网合并再变换仅增加每块 1 行 1 列的读取冗余，却从根源上消除了跨块拼接缝隙。

---

## ADR-05：动态局部 UTM 投影真实平方米面积过滤

- **背景**：在 `EPSG:4326` 经纬度坐标系下直接调用 `.area` 或 `.simplify()` 会以“平方度/度”计算，导致不同纬度下的碎斑过滤与简化容差严重失真。
- **决策**：
  - 矢量化后处理（`src/orthoweave/postprocess/vectorizer.py`）与对象级质检（`src/orthoweave/qa/evaluator.py`）统一调用 `derive_utm_crs(lon, lat)` 自动推导局部 WGS84 UTM 分带（极区使用 UPS `EPSG:32661` / `32761`）。
  - 所有面积计算（`area_m2`）、`min_area_m2`/`max_area_m2` 过滤、小孔洞填充及 `simplify_tolerance_m` 简化均在米制 UTM 投影下完成，随后转换回输出 CRS。
  - 若简化后图斑邻近 NoData 黑边，自动在局部窗口内与有效像元掩膜并集求交裁剪，防止简化顶点侵入黑边区域。
  - 导出 `result.gpkg`（`src/orthoweave/io/exporter.py`）时强制以 `int64`（SQLite `INTEGER`）写入 `patch_id`，避免浮点 ID。
- **权衡**：单景跨越多个 UTM 分带边缘时存在轻微投影变形，但相较于经纬度面积误差（可达数个数量级）已将常规场景面积误差控制在工程可接受范围内（实测 `< 3%`）。

---

## ADR-06：BYOM 解耦与科研可复现档案

- **背景**：科研与行业用户既需要开箱即用的物理光谱基线，也需要无缝接入自有 ONNX 权重或本地 Python 后处理/研究脚本，并输出可审计、可复现的运行与质检记录。
- **决策**：
  - 通过抽象基类 `BaseBackend`（`src/orthoweave/backends/base.py`）统一 `TileBatch -> [0, 1]` 概率块契约，解耦 `SpectralIndexBackend`、`ONNXBackend`（支持 `NCHW`/`NHWC`、`dual_input`/`concat`、`none`/`sigmoid`/`softmax` 与 CPU 安全回落）和 `PythonHookBackend`（`<path.py>:<symbol>`，兼容 Windows 盘符冒号）。
  - 通过 `src/orthoweave/sensors/` 预设 8 个国内外高频卫星传感器（含波段符号名、默认缩放与 Sentinel-2 SCL 云掩膜预设），同时保持原有整数波段编号 100% 向后兼容。
  - 每次 `orthoweave run` 产出 `run_manifest.json`（含输入与权重/脚本 SHA-256、ExecutionProvider、云掩膜统计、瓦片统计、`tracemalloc` 峰值内存与阶段耗时）；每次 `orthoweave eval` 产出 `qa_metrics.json` 与纯离线单文件 `qa_report.html`（混淆矩阵、UA/PA/IoU/F1/OA/Kappa、对象级匹配与 Top-K FP/FN 对比切片）。
- **权衡**：`onnxruntime` + `pillow` 保持了极轻量的离线部署体积，避免了强绑 PyTorch/Matplotlib 等重型依赖。
