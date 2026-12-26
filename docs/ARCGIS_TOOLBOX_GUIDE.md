# OrthoWeave ArcGIS 兼容 Python 工具箱使用指南

> **独立开源与商标免责声明**
>
> *ArcGIS、ArcMap 与 ArcGIS Pro 为 Esri 公司的注册商标。OrthoWeave 为独立开源项目，与 Esri 无任何关联、合作或背书关系。本工具箱（`integrations/arcgis/OrthoWeave.pyt`）为原创纯文本 Python 脚本，不包含任何 Esri 二进制文件、图标或内部 DLL。*

---

## 1. 工作原理（为何能零冲突兼容 Python 2.7 与 Python 3.x）

桌面端 GIS 软件自带的 Python 环境往往与现代遥感深度学习/科学计算库存在严重冲突（例如 ArcMap 10.x 使用老旧的 Python 2.7 与特定 GDAL/PROJ 版本）。

`OrthoWeave.pyt` 采用 **进程隔离 + CLI 子进程桥接** 架构：

1. 工具箱脚本本身严格遵循 **Python 2.7 / 3.x 双兼容语法**，不导入 `rasterio`、`onnxruntime`、`shapely` 或任何第三方库；
2. 用户在地理处理对话框点击运行时，`.pyt` 仅负责提取本地磁盘路径并清除宿主可能注入的冲突环境变量（`PYTHONHOME`、`PYTHONPATH`、`PROJ_LIB`、`PROJ_DATA`、`GDAL_DATA`、`CONDA_PREFIX` 等）；
3. 通过 `subprocess.Popen`（隐藏控制台窗口）拉起独立的 `OrthoWeave` `.venv\Scripts\orthoweave.exe`（Python 3.10~3.12），将 UTF-8 标准输出逐行实时回传至 ArcGIS 消息窗口。

因此，**ArcMap 10.x（Python 2.7）** 与 **ArcGIS Pro（Python 3.x）** 均可 100% 离线、零 DLL 冲突地驱动完整 `OrthoWeave` 引擎。

---

## 2. 离线包零配置挂载步骤

1. 在断网目标机完成离线安装（双击离线包根目录的 `install_offline.bat`，确保同级生成 `.venv\Scripts\orthoweave.exe`）。
2. 打开桌面软件挂载 **`OrthoWeave.pyt`**：
   - **ArcMap 10.x**：打开 `ArcToolbox`（或 `Catalog` 窗口）→ 右键选择 `Add Toolbox...` → 选中离线包根目录下的 `OrthoWeave.pyt`。
   - **ArcGIS Pro**：打开 `Catalog Pane` → 右键 `Toolboxes` → 选择 `Add Toolbox` → 选中 `OrthoWeave.pyt`。
3. 如将 `OrthoWeave.pyt` 单独拷贝到了其他位置，工具箱按以下优先级自动发现可执行文件：
   1. 工具参数中显式填写的 `OrthoWeave Executable`（执行成功后自动记忆到 `%USERPROFILE%\.orthoweave\arcgis_bridge.json`）；
   2. 环境变量 `ORTHOWEAVE_EXE`；
   3. `.pyt` 同级或上两级目录内的 `.venv\Scripts\orthoweave.exe`（离线包与开发仓库均自动命中）；
   4. 上次成功记忆的路径（`arcgis_bridge.json`）；
   5. 系统 `PATH` 中的 `orthoweave.exe` / `orthoweave`。

> **安全约束**：工具箱仅接受本地磁盘文件。若用户在图层下拉框误选了 `http://` / `https://` 在线服务或 `in_memory\` / `memory\` 内存图层，工具会主动报错拦截。

---

## 3. 内置 5 个地理处理工具说明

| 工具编号与名称 | 主要输入参数 | 派生输出 / 作用 |
|---|---|---|
| **01 Environment Doctor** | 可选 `orthoweave_exe` | 调用 `orthoweave doctor`，校验 Python/GDAL/PROJ/GEOS/ORT 版本、PROJ 断网锁与 64×64 冒烟测试 |
| **02 Inspect Imagery** | `T1`（必填）、`T2`（可选）、可选 `orthoweave_exe` | 调用 `orthoweave inspect`，输出坐标系、分辨率、有效像元率、重叠率与分级告警 |
| **03 Run Inference & Weaving** | `model.yaml`、`T1`、可选 `T2`、可选 `Mask1/Mask2`、输出目录、可选 `orthoweave_exe` | 派生输出 `prob_map.tif` 与 `result.gpkg`（可串联 ModelBuilder）；自动打印 `run_manifest.json` 摘要 |
| **04 Evaluate QA Report** | `Pred (.gpkg)`、`GT (.gpkg)`、`T1`、可选 `T2`、输出目录、可选 `top_k`（默认 `6`）、可选 `iou_threshold`（默认 `0.5`） | 派生输出 `qa_report.html`；自动打印像素级与对象级精度指标 |
| **05 Launch Offline Workbench** | 可选 `host`（默认 `127.0.0.1`）、`port`（默认 `8765`）、`open_browser`（默认 `True`） | 非阻塞后台拉起 `orthoweave ui` 并打开默认浏览器 |

---

## 4. ArcMap 10.x 查看 `result.gpkg` 矢量图斑注意事项

- `OrthoWeave` 默认导出开放标准 OGC GeoPackage（`result.gpkg`，图层名 `detections`）。
- **ArcMap 10.2+ / ArcGIS Pro**：在 Catalog 中展开 `result.gpkg` 节点，将内部要素类 `main.detections` 拖入地图窗口即可叠加查看与属性筛选。
- **旧版 ArcMap 兼容降级**：若当前桌面端版本无法直接自动绑定 `.gpkg` 派生输出，工具 `03 Run Inference & Weaving` 会捕获绑定异常并降级为**黄色告警 + 本地文件路径提示**，不会中断推理任务或导致结果丢失。
- **推荐交互检视方式**：直接运行工具 **`05 Launch Offline Workbench`**（或双击离线包中的 `start_ui.bat`），在浏览器离线工作台的 **Result Viewer** 中进行双期卷帘对比、概率热力图透明度叠加与矢量图斑点击高亮定位。
