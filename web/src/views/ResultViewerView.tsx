import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownUp,
  Eye,
  FolderOpen,
  Layers,
  Maximize2,
  Minus,
  Plus,
  RefreshCw,
  RotateCcw,
} from "lucide-react";
import {
  fetchJobs,
  renderPreview,
  type JobSummary,
  type PreviewPatch,
  type PreviewResponse,
} from "../api/client";
import { FileBrowserModal } from "../components/FileBrowserModal";

export interface ViewerTarget {
  jobId?: string;
  resultDir?: string;
}

type ViewMode = "swipe" | "t1" | "t2";
type SortKey = "area_m2" | "mean_prob";
type PickerField = "result_dir" | "t1" | "t2" | "prob_map" | "gpkg";

function ringToSvgPath(ring: [number, number][]): string {
  if (ring.length < 3) return "";
  let d = `M ${ring[0][0]} ${ring[0][1]}`;
  for (let i = 1; i < ring.length; i += 1) {
    d += ` L ${ring[i][0]} ${ring[i][1]}`;
  }
  return `${d} Z`;
}

function patchToPathD(patch: PreviewPatch): string {
  return patch.rings_norm.map(ringToSvgPath).filter(Boolean).join(" ");
}

function formatArea(area: number): string {
  if (area >= 1e6) return `${(area / 1e6).toFixed(2)} km²`;
  return `${area.toLocaleString(undefined, { maximumFractionDigits: 1 })} m²`;
}

export function ResultViewerView({
  initialTarget,
  onTargetConsumed,
}: {
  initialTarget: ViewerTarget | null;
  onTargetConsumed: () => void;
}) {
  const [runJobs, setRunJobs] = useState<JobSummary[]>([]);
  const [selectedJobId, setSelectedJobId] = useState("");
  const [resultDir, setResultDir] = useState("");
  const [manualOpen, setManualOpen] = useState(false);
  const [t1Path, setT1Path] = useState("");
  const [t2Path, setT2Path] = useState("");
  const [probPath, setProbPath] = useState("");
  const [gpkgPath, setGpkgPath] = useState("");
  const [picker, setPicker] = useState<PickerField | null>(null);

  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Layer controls
  const [viewMode, setViewMode] = useState<ViewMode>("swipe");
  const [swipePct, setSwipePct] = useState(50);
  const [showProb, setShowProb] = useState(true);
  const [probOpacity, setProbOpacity] = useState(55);
  const [showVectors, setShowVectors] = useState(true);

  // Pan / zoom state
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const stageRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<
    | { kind: "pan"; startX: number; startY: number; origX: number; origY: number }
    | { kind: "swipe" }
    | null
  >(null);

  // Patch table state
  const [selectedPatchId, setSelectedPatchId] = useState<number | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("area_m2");
  const [sortDesc, setSortDesc] = useState(true);
  const [minAreaFilter, setMinAreaFilter] = useState("");

  const resetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const loadPreview = useCallback(
    async (req: Parameters<typeof renderPreview>[0]) => {
      setLoading(true);
      setError(null);
      setSelectedPatchId(null);
      try {
        const res = await renderPreview({ ...req, max_size: 1024 });
        setPreview(res);
        setViewMode(res.t2_png ? "swipe" : "t1");
        setSwipePct(50);
        setShowProb(Boolean(res.prob_png));
        setShowVectors(res.patches.length > 0);
        resetView();
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [resetView],
  );

  useEffect(() => {
    void fetchJobs("run")
      .then((items) => {
        const done = items.filter((j) => j.status === "succeeded");
        setRunJobs(done);
        if (!initialTarget && done.length > 0) {
          setSelectedJobId(done[0].job_id);
        }
      })
      .catch(() => {
        // ignore transient error
      });
  }, [initialTarget]);

  useEffect(() => {
    if (!initialTarget) return;
    if (initialTarget.jobId) {
      setSelectedJobId(initialTarget.jobId);
      void loadPreview({ job_id: initialTarget.jobId });
    } else if (initialTarget.resultDir) {
      setResultDir(initialTarget.resultDir);
      void loadPreview({ result_dir: initialTarget.resultDir });
    }
    onTargetConsumed();
  }, [initialTarget, loadPreview, onTargetConsumed]);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!preview) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    setZoom((prev) => Math.max(1, Math.min(12, Number((prev * factor).toFixed(3)))));
  };

  const updateSwipeFromClientX = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSwipePct(Math.max(0, Math.min(100, pct)));
  };

  const handleStageMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !preview) return;
    dragRef.current = {
      kind: "pan",
      startX: e.clientX,
      startY: e.clientY,
      origX: pan.x,
      origY: pan.y,
    };
  };

  const handleDividerMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.preventDefault();
    dragRef.current = { kind: "swipe" };
  };

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const drag = dragRef.current;
      if (!drag) return;
      if (drag.kind === "swipe") {
        updateSwipeFromClientX(e.clientX);
      } else {
        setPan({
          x: drag.origX + (e.clientX - drag.startX),
          y: drag.origY + (e.clientY - drag.startY),
        });
      }
    };
    const onUp = () => {
      dragRef.current = null;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  const focusPatch = useCallback(
    (patch: PreviewPatch) => {
      setSelectedPatchId(patch.id);
      const stage = stageRef.current;
      if (!stage || !preview) return;
      const [x0, y0, x1, y1] = patch.bbox_norm;
      const bw = Math.max(0.02, x1 - x0);
      const bh = Math.max(0.02, y1 - y0);
      const cx = (x0 + x1) * 0.5;
      const cy = (y0 + y1) * 0.5;
      const targetZoom = Math.max(1.5, Math.min(9, 0.55 / Math.max(bw, bh)));
      const w = stage.clientWidth;
      const h = stage.clientHeight;
      setZoom(Number(targetZoom.toFixed(2)));
      setPan({
        x: (0.5 - cx) * w * targetZoom,
        y: (0.5 - cy) * h * targetZoom,
      });
    },
    [preview],
  );

  const filteredPatches = useMemo(() => {
    if (!preview) return [];
    const minArea = Number(minAreaFilter) || 0;
    const list = preview.patches.filter((p) => p.area_m2 >= minArea);
    list.sort((a, b) => {
      const av = sortKey === "area_m2" ? a.area_m2 : (a.mean_prob ?? -1);
      const bv = sortKey === "area_m2" ? b.area_m2 : (b.mean_prob ?? -1);
      return sortDesc ? bv - av : av - bv;
    });
    return list;
  }, [preview, minAreaFilter, sortKey, sortDesc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortDesc((d) => !d);
    else {
      setSortKey(key);
      setSortDesc(true);
    }
  };

  const pickerConfig: Record<
    PickerField,
    { title: string; mode: "file" | "dir"; exts?: string[]; init: string }
  > = {
    result_dir: { title: "选择推理结果目录（含 run_manifest.json 或 prob_map.tif）", mode: "dir", init: resultDir },
    t1: { title: "选择 T1 影像", mode: "file", exts: [".tif", ".tiff"], init: t1Path },
    t2: { title: "选择 T2 影像", mode: "file", exts: [".tif", ".tiff"], init: t2Path || t1Path },
    prob_map: { title: "选择 prob_map.tif", mode: "file", exts: [".tif", ".tiff"], init: probPath },
    gpkg: { title: "选择 result.gpkg", mode: "file", exts: [".gpkg"], init: gpkgPath },
  };
  const activePicker = picker ? pickerConfig[picker] : null;

  const aspectRatio = preview ? `${preview.width} / ${preview.height}` : "16 / 10";

  return (
    <div className="page-stack">
      {/* Source Loader Panel */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <Eye size={16} color="var(--accent)" />
              <span>遥感结果交互检视器（Result Viewer）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              降采样流式预览（≤1024px，零整图内存占用），支持双期卷帘、概率热力图透明度叠加与矢量图斑联动定位。
            </div>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setManualOpen((v) => !v)}
          >
            {manualOpen ? "收起手动路径" : "手动指定图层"}
          </button>
        </div>

        <div className="grid-2" style={{ gap: 12 }}>
          <div className="field">
            <label className="field-label">从本次会话已完成的推理任务加载</label>
            <div className="field-row">
              <select
                className="select mono"
                value={selectedJobId}
                onChange={(e) => setSelectedJobId(e.target.value)}
              >
                <option value="">
                  {runJobs.length === 0 ? "暂无已完成推理任务" : "请选择任务..."}
                </option>
                {runJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    #{j.job_id} · {j.manifest?.detected_patches ?? 0} patches · {j.out_dir}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-primary"
                disabled={loading || !selectedJobId}
                onClick={() => void loadPreview({ job_id: selectedJobId })}
              >
                <RefreshCw size={13} className={loading ? "spin" : ""} />
                <span>加载</span>
              </button>
            </div>
          </div>

          <div className="field">
            <label className="field-label">或选择本地结果目录加载（自动解析 run_manifest.json）</label>
            <div className="field-row">
              <input
                className="input mono"
                value={resultDir}
                onChange={(e) => setResultDir(e.target.value)}
                placeholder="例如：D:\rs_test_data\real_out"
              />
              <button type="button" className="btn" onClick={() => setPicker("result_dir")}>
                <FolderOpen size={14} />
                <span>浏览</span>
              </button>
              <button
                type="button"
                className="btn"
                disabled={loading || !resultDir.trim()}
                onClick={() => void loadPreview({ result_dir: resultDir.trim() })}
              >
                加载目录
              </button>
            </div>
          </div>
        </div>

        {manualOpen && (
          <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
            <div className="grid-2" style={{ gap: 10 }}>
              {(
                [
                  { key: "t1", label: "T1 影像 (.tif)", val: t1Path, set: setT1Path },
                  { key: "t2", label: "T2 影像 (.tif，可选)", val: t2Path, set: setT2Path },
                  { key: "prob_map", label: "prob_map.tif（可选）", val: probPath, set: setProbPath },
                  { key: "gpkg", label: "result.gpkg（可选）", val: gpkgPath, set: setGpkgPath },
                ] as const
              ).map((r) => (
                <div className="field" key={r.key}>
                  <label className="field-label">{r.label}</label>
                  <div className="field-row">
                    <input
                      className="input mono"
                      value={r.val}
                      onChange={(e) => r.set(e.target.value)}
                      placeholder="留空忽略..."
                    />
                    <button type="button" className="btn btn-sm" onClick={() => setPicker(r.key)}>
                      <FolderOpen size={13} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
            <div style={{ marginTop: 10 }}>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={loading || (!t1Path.trim() && !probPath.trim())}
                onClick={() =>
                  void loadPreview({
                    t1: t1Path.trim() || undefined,
                    t2: t2Path.trim() || undefined,
                    prob_map: probPath.trim() || undefined,
                    gpkg: gpkgPath.trim() || undefined,
                  })
                }
              >
                按自定义图层渲染预览
              </button>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">预览加载失败</div>
          <div className="mono">{error}</div>
        </div>
      )}

      {/* Interactive Viewer + Patch Table */}
      {preview ? (
        <div className="viewer-layout">
          <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {/* Toolbar */}
            <div className="viewer-toolbar">
              <div className="field-row" style={{ flexWrap: "wrap" }}>
                <span className="badge badge-info mono">
                  {preview.width}×{preview.height} ← {preview.source_width}×{preview.source_height}
                </span>
                <span className="badge mono">{preview.crs}</span>
                <div className="field-row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${viewMode === "swipe" ? "btn-primary" : ""}`}
                    disabled={!preview.t1_png || !preview.t2_png}
                    onClick={() => setViewMode("swipe")}
                  >
                    双期卷帘
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${viewMode === "t1" ? "btn-primary" : ""}`}
                    disabled={!preview.t1_png}
                    onClick={() => setViewMode("t1")}
                  >
                    仅看 T1
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${viewMode === "t2" ? "btn-primary" : ""}`}
                    disabled={!preview.t2_png}
                    onClick={() => setViewMode("t2")}
                  >
                    仅看 T2
                  </button>
                </div>
              </div>

              <div className="field-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setZoom((z) => Math.max(1, Number((z / 1.25).toFixed(2))))}
                  title="缩小"
                >
                  <Minus size={13} />
                </button>
                <span className="mono muted" style={{ fontSize: 12, minWidth: 46, textAlign: "center" }}>
                  {zoom.toFixed(1)}×
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setZoom((z) => Math.min(12, Number((z * 1.25).toFixed(2))))}
                  title="放大"
                >
                  <Plus size={13} />
                </button>
                <button type="button" className="btn btn-sm" onClick={resetView} title="复位视角">
                  <RotateCcw size={13} />
                  <span>复位</span>
                </button>
              </div>
            </div>

            {/* Layer overlay controls */}
            <div className="viewer-layerbar">
              <label className="check-label">
                <input
                  type="checkbox"
                  checked={showProb}
                  disabled={!preview.prob_png}
                  onChange={(e) => setShowProb(e.target.checked)}
                />
                <Layers size={13} />
                <span>概率热力图 (prob_map.tif)</span>
              </label>
              <div className="field-row" style={{ gap: 8 }}>
                <span className="dim" style={{ fontSize: 11.5 }}>透明度</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={probOpacity}
                  disabled={!showProb || !preview.prob_png}
                  onChange={(e) => setProbOpacity(Number(e.target.value))}
                  style={{ width: 120 }}
                />
                <span className="mono muted" style={{ fontSize: 11.5, width: 34 }}>
                  {probOpacity}%
                </span>
              </div>
              <label className="check-label">
                <input
                  type="checkbox"
                  checked={showVectors}
                  disabled={preview.patches.length === 0}
                  onChange={(e) => setShowVectors(e.target.checked)}
                />
                <Maximize2 size={13} />
                <span>矢量轮廓 ({preview.patches.length})</span>
              </label>
              {preview.prob_stats && (
                <span className="mono dim" style={{ fontSize: 11.5, marginLeft: "auto" }}>
                  NoData/云: {(preview.prob_stats.nodata_ratio * 100).toFixed(2)}%
                </span>
              )}
            </div>

            {/* Interactive Canvas */}
            <div
              className="viewer-viewport"
              onWheel={handleWheel}
              onMouseDown={handleStageMouseDown}
            >
              <div
                ref={stageRef}
                className="viewer-stage"
                style={{
                  aspectRatio,
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                }}
              >
                {/* Base imagery */}
                {viewMode === "swipe" && preview.t1_png && preview.t2_png ? (
                  <>
                    <img
                      src={preview.t2_png}
                      alt="T2"
                      draggable={false}
                      className="viewer-img"
                    />
                    <img
                      src={preview.t1_png}
                      alt="T1"
                      draggable={false}
                      className="viewer-img"
                      style={{ clipPath: `inset(0 ${100 - swipePct}% 0 0)` }}
                    />
                  </>
                ) : viewMode === "t2" && preview.t2_png ? (
                  <img src={preview.t2_png} alt="T2" draggable={false} className="viewer-img" />
                ) : preview.t1_png ? (
                  <img src={preview.t1_png} alt="T1" draggable={false} className="viewer-img" />
                ) : null}

                {/* Probability overlay */}
                {showProb && preview.prob_png && (
                  <img
                    src={preview.prob_png}
                    alt="prob_map"
                    draggable={false}
                    className="viewer-img"
                    style={{ opacity: probOpacity / 100, pointerEvents: "none" }}
                  />
                )}

                {/* Vector overlay SVG */}
                {showVectors && preview.patches.length > 0 && (
                  <svg
                    viewBox="0 0 1 1"
                    preserveAspectRatio="none"
                    className="viewer-svg"
                  >
                    {preview.patches.map((p) => {
                      const isSel = p.id === selectedPatchId;
                      return (
                        <path
                          key={p.id}
                          d={patchToPathD(p)}
                          fill={isSel ? "rgba(250, 204, 21, 0.28)" : "rgba(0, 235, 255, 0.06)"}
                          fillRule="evenodd"
                          stroke={isSel ? "#facc15" : "#00ebff"}
                          strokeWidth={isSel ? 2.4 : 1.1}
                          vectorEffect="non-scaling-stroke"
                          style={{ cursor: "pointer", pointerEvents: "all" }}
                          onClick={(e) => {
                            e.stopPropagation();
                            focusPatch(p);
                          }}
                        />
                      );
                    })}
                  </svg>
                )}

                {/* Swipe Handle */}
                {viewMode === "swipe" && preview.t1_png && preview.t2_png && (
                  <div
                    className="swipe-divider"
                    style={{ left: `${swipePct}%` }}
                    onMouseDown={handleDividerMouseDown}
                  >
                    <div className="swipe-knob">⇆</div>
                  </div>
                )}
              </div>

              {viewMode === "swipe" && preview.t1_png && preview.t2_png && (
                <>
                  <div className="viewer-tag viewer-tag-left">T1</div>
                  <div className="viewer-tag viewer-tag-right">T2</div>
                </>
              )}
            </div>

            {/* Heatmap legend */}
            <div className="viewer-legend">
              <div className="heatmap-bar" />
              <span className="mono dim">0.0 → 1.0 变化概率</span>
              <span className="legend-swatch" style={{ background: "rgb(108, 120, 138)" }} />
              <span className="muted">NoData / 云剔除 (-1.0)</span>
              <span className="legend-swatch" style={{ border: "2px solid #00ebff" }} />
              <span className="muted">检出图斑</span>
              <span className="legend-swatch" style={{ border: "2px solid #facc15" }} />
              <span className="muted">当前选中</span>
            </div>
          </div>

          {/* Right: Patch table */}
          <div className="panel viewer-sidebar">
            <div className="panel-head" style={{ marginBottom: 8 }}>
              <div className="panel-title">图斑明细表</div>
              <span className="badge badge-info mono">{preview.total_patches.toLocaleString()}</span>
            </div>
            <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
              总面积：<span className="mono">{formatArea(preview.total_area_m2)}</span>
              {preview.patches_truncated && (
                <div style={{ color: "var(--warn)", marginTop: 2 }}>
                  已按面积降序截取前 {preview.max_preview_patches} 条用于流畅交互
                </div>
              )}
            </div>

            <div className="field-row" style={{ marginBottom: 8 }}>
              <input
                className="input mono"
                style={{ padding: "5px 8px", fontSize: 12 }}
                value={minAreaFilter}
                onChange={(e) => setMinAreaFilter(e.target.value)}
                placeholder="最小面积 m² 筛选..."
                type="number"
                min={0}
              />
            </div>

            <div className="patch-table-scroll">
              <table className="table">
                <thead>
                  <tr>
                    <th style={{ width: 52 }}>ID</th>
                    <th
                      style={{ cursor: "pointer" }}
                      onClick={() => toggleSort("area_m2")}
                    >
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                        面积 <ArrowDownUp size={11} />
                      </span>
                    </th>
                    <th
                      style={{ cursor: "pointer", width: 72 }}
                      onClick={() => toggleSort("mean_prob")}
                    >
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                        均概率 <ArrowDownUp size={11} />
                      </span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {filteredPatches.map((p) => {
                    const isSel = p.id === selectedPatchId;
                    return (
                      <tr
                        key={p.id}
                        className={isSel ? "row-selected" : ""}
                        style={{ cursor: "pointer" }}
                        onClick={() => focusPatch(p)}
                      >
                        <td className="mono">{p.id}</td>
                        <td className="mono">{formatArea(p.area_m2)}</td>
                        <td className="mono">
                          {p.mean_prob !== null ? p.mean_prob.toFixed(3) : "—"}
                        </td>
                      </tr>
                    );
                  })}
                  {filteredPatches.length === 0 && (
                    <tr>
                      <td colSpan={3} className="empty-state" style={{ padding: 18 }}>
                        无匹配图斑
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : (
        !loading && (
          <div className="panel empty-state">
            请选择已完成的推理任务或本地结果目录，点击加载即可开始双期卷帘与矢量图斑交互检视。
          </div>
        )
      )}

      {activePicker && (
        <FileBrowserModal
          open={picker !== null}
          title={activePicker.title}
          mode={activePicker.mode}
          extensions={activePicker.exts}
          initialPath={activePicker.init}
          onClose={() => setPicker(null)}
          onSelect={(path) => {
            if (picker === "result_dir") setResultDir(path);
            else if (picker === "t1") setT1Path(path);
            else if (picker === "t2") setT2Path(path);
            else if (picker === "prob_map") setProbPath(path);
            else if (picker === "gpkg") setGpkgPath(path);
          }}
        />
      )}
    </div>
  );
}
