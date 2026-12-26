import { useState } from "react";
import { AlertTriangle, FolderOpen, Info, ScanSearch, XCircle } from "lucide-react";
import { runInspect, type InspectReport, type RasterInspectSummary } from "../api/client";
import { FileBrowserModal } from "../components/FileBrowserModal";

function severityBadgeClass(sev: string): string {
  if (sev === "error" || sev === "critical") return "badge-err";
  if (sev === "warning") return "badge-warn";
  if (sev === "ok") return "badge-ok";
  return "badge-info";
}

function RasterCard({ label, summary }: { label: string; summary: RasterInspectSummary }) {
  return (
    <div className="panel">
      <div className="panel-head">
        <div className="panel-title">
          <span className="badge badge-info mono">{label}</span>
          <span className="mono" style={{ fontSize: 12, fontWeight: 500, wordBreak: "break-all" }}>
            {summary.path}
          </span>
        </div>
      </div>
      <div className="kv-grid">
        <div className="kv-k">CRS / EPSG</div>
        <div className="kv-v mono">
          {summary.crs ?? "MISSING"} {summary.epsg ? `(EPSG:${summary.epsg})` : ""}
        </div>
        <div className="kv-k">像素尺寸 (W×H)</div>
        <div className="kv-v mono">
          {summary.width} × {summary.height} ({summary.total_pixels.toLocaleString()} px)
        </div>
        <div className="kv-k">波段 / 数据类型</div>
        <div className="kv-v mono">
          {summary.band_count} bands / {summary.dtype}
        </div>
        <div className="kv-k">空间分辨率</div>
        <div className="kv-v mono">
          {summary.resolution[0]} × {summary.resolution[1]} {summary.resolution_units ?? ""}
        </div>
        <div className="kv-k">NoData 值</div>
        <div className="kv-v mono">{summary.nodata !== null ? String(summary.nodata) : "None"}</div>
        <div className="kv-k">有效像元比例</div>
        <div className="kv-v mono">
          {(summary.valid_pixel_ratio * 100).toFixed(2)}% (
          {summary.valid_pixels.toLocaleString()} / {summary.total_pixels.toLocaleString()})
        </div>
        <div className="kv-k">分块 / 空块</div>
        <div className="kv-v mono">
          {summary.total_block_count} blocks / {summary.empty_block_count} empty (
          {summary.is_tiled ? "Tiled" : "Striped"})
        </div>
        <div className="kv-k">金字塔 (COG-like)</div>
        <div className="kv-v mono">
          {summary.has_overviews ? `Yes [${summary.overview_levels.join(", ")}]` : "No"} ·{" "}
          {summary.is_cog_like ? "COG-like" : "Non-COG"}
        </div>
        <div className="kv-k">空间范围</div>
        <div className="kv-v mono">
          ({summary.bounds.minx.toFixed(2)}, {summary.bounds.miny.toFixed(2)},{" "}
          {summary.bounds.maxx.toFixed(2)}, {summary.bounds.maxy.toFixed(2)})
        </div>
      </div>
    </div>
  );
}

export function InspectView() {
  const [t1, setT1] = useState("");
  const [t2, setT2] = useState("");
  const [report, setReport] = useState<InspectReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pickerTarget, setPickerTarget] = useState<"t1" | "t2" | null>(null);

  const handleInspect = async () => {
    if (!t1.trim()) {
      setError("请先选择 T1 主影像路径。");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await runInspect(t1.trim(), t2.trim() || undefined);
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setReport(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-stack">
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <ScanSearch size={16} color="var(--accent)" />
              <span>影像流式体检（Inspect）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              分块流式读取单期或双期 GeoTIFF，不整图载入内存；自动检查 CRS、分辨率、有效像元率与空间交集。
            </div>
          </div>
        </div>

        <div className="grid-2" style={{ marginBottom: 12 }}>
          <div className="field">
            <label className="field-label">T1 主影像（必填）</label>
            <div className="field-row">
              <input
                className="input mono"
                value={t1}
                onChange={(e) => setT1(e.target.value)}
                placeholder="点击右侧浏览或粘贴 GeoTIFF 路径..."
              />
              <button type="button" className="btn" onClick={() => setPickerTarget("t1")}>
                <FolderOpen size={14} />
                <span>浏览</span>
              </button>
            </div>
          </div>

          <div className="field">
            <label className="field-label">T2 对比影像（可选，双时相配准分析）</label>
            <div className="field-row">
              <input
                className="input mono"
                value={t2}
                onChange={(e) => setT2(e.target.value)}
                placeholder="留空则执行单图体检..."
              />
              <button type="button" className="btn" onClick={() => setPickerTarget("t2")}>
                <FolderOpen size={14} />
                <span>浏览</span>
              </button>
            </div>
          </div>
        </div>

        <div className="field-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || !t1.trim()}
            onClick={() => void handleInspect()}
          >
            <ScanSearch size={14} />
            <span>{loading ? "流式体检中..." : "开始流式体检"}</span>
          </button>
          {t2 && (
            <button type="button" className="btn" onClick={() => setT2("")}>
              清空 T2
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">体检失败</div>
          <div>{error}</div>
        </div>
      )}

      {report && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">总体评级</div>
              <div style={{ marginTop: 4 }}>
                <span className={`badge ${severityBadgeClass(report.highest_severity)}`}>
                  {report.highest_severity.toUpperCase()}
                </span>
              </div>
              <div className="kpi-sub">模式：{report.mode === "pair" ? "双期对比" : "单图体检"}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">T1 有效像元率</div>
              <div className="kpi-value">{(report.t1.valid_pixel_ratio * 100).toFixed(2)}%</div>
              <div className="kpi-sub mono">
                {report.t1.width} × {report.t1.height}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">预警数量</div>
              <div className="kpi-value">{report.alerts.length}</div>
              <div className="kpi-sub">INFO / WARNING / ERROR</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">双图重叠率（Union）</div>
              <div className="kpi-value">
                {report.comparison ? `${(report.comparison.overlap_ratio_union * 100).toFixed(2)}%` : "—"}
              </div>
              <div className="kpi-sub">
                {report.comparison
                  ? `CRS ${report.comparison.crs_match ? "一致" : "不一致"} · 分辨率 ${
                      report.comparison.resolution_match ? "一致" : "不一致"
                    }`
                  : "单图模式"}
              </div>
            </div>
          </div>

          {report.alerts.length > 0 && (
            <div className="panel">
              <div className="panel-head">
                <div className="panel-title">分级诊断预警（{report.alerts.length}）</div>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {report.alerts.map((al, i) => (
                  <div key={`${al.code}-${i}`} className={`alert alert-${al.severity}`}>
                    <div className="alert-title">
                      {al.severity === "error" || al.severity === "critical" ? (
                        <XCircle size={14} color="var(--err)" />
                      ) : al.severity === "warning" ? (
                        <AlertTriangle size={14} color="var(--warn)" />
                      ) : (
                        <Info size={14} color="var(--accent)" />
                      )}
                      <span className="mono">{al.code}</span>
                      <span className={`badge ${severityBadgeClass(al.severity)}`}>
                        {al.severity.toUpperCase()}
                      </span>
                    </div>
                    <div className="muted">{al.message}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className={report.t2 ? "grid-2" : ""}>
            <RasterCard label="T1" summary={report.t1} />
            {report.t2 && <RasterCard label="T2" summary={report.t2} />}
          </div>

          {report.comparison && (
            <div className="panel">
              <div className="panel-head">
                <div className="panel-title">双期空间对齐与交集分析</div>
              </div>
              <div className="kv-grid">
                <div className="kv-k">参考坐标系</div>
                <div className="kv-v mono">{report.comparison.reference_crs ?? "MISSING"}</div>
                <div className="kv-k">CRS 匹配</div>
                <div className="kv-v">
                  <span className={`badge ${report.comparison.crs_match ? "badge-ok" : "badge-warn"}`}>
                    {report.comparison.crs_match ? "一致" : "将通过 WarpedVRT 重投影"}
                  </span>
                </div>
                <div className="kv-k">分辨率匹配</div>
                <div className="kv-v">
                  <span className={`badge ${report.comparison.resolution_match ? "badge-ok" : "badge-warn"}`}>
                    {report.comparison.resolution_match ? "一致" : "将通过 WarpedVRT 重采样"}
                  </span>
                </div>
                <div className="kv-k">重叠率 (T1 / T2 / Union)</div>
                <div className="kv-v mono">
                  {(report.comparison.overlap_ratio_t1 * 100).toFixed(2)}% /{" "}
                  {(report.comparison.overlap_ratio_t2 * 100).toFixed(2)}% /{" "}
                  {(report.comparison.overlap_ratio_union * 100).toFixed(2)}%
                </div>
                <div className="kv-k">交集面积</div>
                <div className="kv-v mono">
                  {report.comparison.intersection_area_sqm !== null
                    ? `${report.comparison.intersection_area_sqm.toLocaleString(undefined, {
                        maximumFractionDigits: 2,
                      })} m²`
                    : "无交集"}
                </div>
                <div className="kv-k">交集 BBox</div>
                <div className="kv-v mono">
                  {report.comparison.intersection_bbox
                    ? `(${report.comparison.intersection_bbox.minx.toFixed(4)}, ${report.comparison.intersection_bbox.miny.toFixed(4)}, ${report.comparison.intersection_bbox.maxx.toFixed(4)}, ${report.comparison.intersection_bbox.maxy.toFixed(4)})`
                    : "NONE"}
                </div>
              </div>
            </div>
          )}
        </>
      )}

      <FileBrowserModal
        open={pickerTarget !== null}
        title={pickerTarget === "t1" ? "选择 T1 主影像 (GeoTIFF)" : "选择 T2 对比影像 (GeoTIFF)"}
        mode="file"
        extensions={[".tif", ".tiff"]}
        initialPath={pickerTarget === "t1" ? t1 : t2 || t1}
        onClose={() => setPickerTarget(null)}
        onSelect={(path) => {
          if (pickerTarget === "t1") setT1(path);
          else if (pickerTarget === "t2") setT2(path);
        }}
      />
    </div>
  );
}
