import { useCallback, useEffect, useRef, useState } from "react";
import { Eye, FolderOpen, Play, Square, Terminal, Workflow } from "lucide-react";
import {
  cancelJob,
  fetchJobLogs,
  fetchJobs,
  fetchPresets,
  startRunJob,
  type JobStatus,
  type JobSummary,
  type PresetItem,
  type RunManifest,
} from "../api/client";
import { FileBrowserModal } from "../components/FileBrowserModal";

type PickerField = "yaml" | "t1" | "t2" | "mask1" | "mask2" | "out_dir";

function statusBadge(status: JobStatus): { cls: string; text: string } {
  switch (status) {
    case "running":
      return { cls: "badge-info", text: "RUNNING" };
    case "succeeded":
      return { cls: "badge-ok", text: "SUCCEEDED" };
    case "failed":
      return { cls: "badge-err", text: "FAILED" };
    case "canceled":
      return { cls: "badge-warn", text: "CANCELED" };
  }
}

export function RunStudioView({
  onOpenViewer,
}: {
  onOpenViewer?: (jobId: string) => void;
}) {
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState("");
  const [yamlMode, setYamlMode] = useState<"editor" | "file">("editor");
  const [yamlText, setYamlText] = useState("");
  const [yamlPath, setYamlPath] = useState("");

  const [t1, setT1] = useState("");
  const [t2, setT2] = useState("");
  const [mask1, setMask1] = useState("");
  const [mask2, setMask2] = useState("");
  const [outDir, setOutDir] = useState("");

  const [picker, setPicker] = useState<PickerField | null>(null);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeStatus, setActiveStatus] = useState<JobStatus | null>(null);
  const [activeElapsed, setActiveElapsed] = useState<number>(0);
  const [activeExitCode, setActiveExitCode] = useState<number | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [manifest, setManifest] = useState<RunManifest | null>(null);
  const [artifacts, setArtifacts] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const offsetRef = useRef(0);
  const terminalRef = useRef<HTMLDivElement | null>(null);

  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await fetchJobs("run"));
    } catch {
      // ignore transient polling failure
    }
  }, []);

  useEffect(() => {
    void fetchPresets()
      .then((list) => {
        setPresets(list);
        if (list.length > 0) {
          const preferred =
            list.find((p) => p.filename === "sample_spectral_dndvi.yaml") ?? list[0];
          setSelectedPresetId(preferred.id);
          setYamlText(preferred.yaml_text);
          setYamlPath(preferred.path);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
    void refreshJobs();
  }, [refreshJobs]);

  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [logs]);

  useEffect(() => {
    if (!activeJobId) return;
    let stopped = false;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const res = await fetchJobLogs(activeJobId, offsetRef.current);
        if (stopped) return;
        if (res.lines.length > 0) {
          setLogs((prev) => [...prev, ...res.lines]);
        }
        offsetRef.current = res.next_offset;
        setActiveStatus(res.status);
        setActiveElapsed(res.elapsed_sec);
        setActiveExitCode(res.exit_code);
        setArtifacts(res.artifacts);
        if (res.manifest) setManifest(res.manifest);

        if (res.status === "running") {
          timer = window.setTimeout(() => void poll(), 450);
        } else {
          void refreshJobs();
        }
      } catch (err) {
        if (!stopped) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    };

    void poll();
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [activeJobId, refreshJobs]);

  const handleSelectPreset = (id: string) => {
    setSelectedPresetId(id);
    const p = presets.find((item) => item.id === id);
    if (p) {
      setYamlText(p.yaml_text);
      setYamlPath(p.path);
      setYamlMode("editor");
    }
  };

  const selectJob = (job: JobSummary) => {
    offsetRef.current = 0;
    setLogs([]);
    setManifest(job.manifest);
    setArtifacts(job.artifacts);
    setActiveStatus(job.status);
    setActiveElapsed(job.elapsed_sec);
    setActiveExitCode(job.exit_code);
    setActiveJobId(job.job_id);
  };

  const handleStart = async () => {
    setError(null);
    if (!t1.trim()) {
      setError("请选择 T1 主影像文件。");
      return;
    }
    if (!outDir.trim()) {
      setError("请选择输出目录。");
      return;
    }
    if (yamlMode === "editor" && !yamlText.trim()) {
      setError("模型 YAML 内容不能为空。");
      return;
    }
    if (yamlMode === "file" && !yamlPath.trim()) {
      setError("请选择本地模型 YAML 文件。");
      return;
    }

    setSubmitting(true);
    try {
      const res = await startRunJob({
        model_yaml_text: yamlMode === "editor" ? yamlText : undefined,
        model_yaml_path: yamlMode === "file" ? yamlPath.trim() : undefined,
        t1: t1.trim(),
        t2: t2.trim() || undefined,
        mask1: mask1.trim() || undefined,
        mask2: mask2.trim() || undefined,
        out_dir: outDir.trim(),
      });
      selectJob(res.job);
      void refreshJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!activeJobId || activeStatus !== "running") return;
    try {
      await cancelJob(activeJobId);
      void refreshJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const pickerConfig: Record<PickerField, { title: string; mode: "file" | "dir"; exts?: string[]; init: string }> = {
    yaml: { title: "选择模型配置 YAML", mode: "file", exts: [".yaml", ".yml"], init: yamlPath },
    t1: { title: "选择 T1 主影像", mode: "file", exts: [".tif", ".tiff"], init: t1 },
    t2: { title: "选择 T2 对比影像", mode: "file", exts: [".tif", ".tiff"], init: t2 || t1 },
    mask1: { title: "选择 T1 云掩膜 (SCL/Mask)", mode: "file", exts: [".tif", ".tiff"], init: mask1 || t1 },
    mask2: { title: "选择 T2 云掩膜 (SCL/Mask)", mode: "file", exts: [".tif", ".tiff"], init: mask2 || t2 || t1 },
    out_dir: { title: "选择输出目录", mode: "dir", init: outDir },
  };

  const activePicker = picker ? pickerConfig[picker] : null;
  const badge = activeStatus ? statusBadge(activeStatus) : null;

  return (
    <div className="page-stack">
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <Workflow size={16} color="var(--accent)" />
              <span>推理与编织任务台（Run Studio）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              加载示例预设或自定义 YAML，调用后台 <span className="mono">orthoweave run</span> 子进程流式执行，实时回传日志并支持强制取消。
            </div>
          </div>
          <div className="field-row">
            <button
              type="button"
              className={`btn btn-sm ${yamlMode === "editor" ? "btn-primary" : ""}`}
              onClick={() => setYamlMode("editor")}
            >
              在线编辑 YAML
            </button>
            <button
              type="button"
              className={`btn btn-sm ${yamlMode === "file" ? "btn-primary" : ""}`}
              onClick={() => setYamlMode("file")}
            >
              指定本地 YAML
            </button>
          </div>
        </div>

        <div className="grid-2" style={{ gap: 16 }}>
          {/* Left: Model YAML */}
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="field">
              <label className="field-label">从内置示例快速加载（configs/examples）</label>
              <select
                className="select mono"
                value={selectedPresetId}
                onChange={(e) => handleSelectPreset(e.target.value)}
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.filename} — {p.task} ({p.backend_type}
                    {p.formula ? `:${p.formula}` : ""})
                  </option>
                ))}
              </select>
            </div>

            {yamlMode === "editor" ? (
              <div className="field">
                <label className="field-label">model.yaml（提交前自动校验 Pydantic 契约）</label>
                <textarea
                  className="textarea"
                  value={yamlText}
                  onChange={(e) => setYamlText(e.target.value)}
                  spellCheck={false}
                />
              </div>
            ) : (
              <div className="field">
                <label className="field-label">本地 model.yaml 文件路径</label>
                <div className="field-row">
                  <input
                    className="input mono"
                    value={yamlPath}
                    onChange={(e) => setYamlPath(e.target.value)}
                    placeholder="选择本地 .yaml 模型配置..."
                  />
                  <button type="button" className="btn" onClick={() => setPicker("yaml")}>
                    <FolderOpen size={14} />
                    <span>浏览</span>
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Right: Raster / Mask / Output paths */}
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {(
              [
                { key: "t1", label: "T1 主影像（必填）", value: t1, set: setT1, ph: "GeoTIFF 路径..." },
                { key: "t2", label: "T2 对比影像（双时相必填）", value: t2, set: setT2, ph: "可选，双期变化检测必填..." },
                { key: "mask1", label: "T1 云掩膜（可选，如 20m SCL）", value: mask1, set: setMask1, ph: "可选外置云掩膜 GeoTIFF..." },
                { key: "mask2", label: "T2 云掩膜（可选，如 20m SCL）", value: mask2, set: setMask2, ph: "可选外置云掩膜 GeoTIFF..." },
                { key: "out_dir", label: "输出目录（必填）", value: outDir, set: setOutDir, ph: "将写出 prob_map.tif / result.gpkg / run_manifest.json" },
              ] as const
            ).map((row) => (
              <div className="field" key={row.key}>
                <label className="field-label">{row.label}</label>
                <div className="field-row">
                  <input
                    className="input mono"
                    value={row.value}
                    onChange={(e) => row.set(e.target.value)}
                    placeholder={row.ph}
                  />
                  <button type="button" className="btn" onClick={() => setPicker(row.key)}>
                    <FolderOpen size={14} />
                    <span>浏览</span>
                  </button>
                </div>
              </div>
            ))}

            <div className="field-row" style={{ marginTop: 4 }}>
              <button
                type="button"
                className="btn btn-primary"
                disabled={submitting || activeStatus === "running"}
                onClick={() => void handleStart()}
              >
                <Play size={14} />
                <span>{submitting ? "启动中..." : "启动流式推理任务"}</span>
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={!activeJobId || activeStatus !== "running"}
                onClick={() => void handleCancel()}
              >
                <Square size={13} />
                <span>强制取消任务</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">任务操作提示</div>
          <div className="mono" style={{ fontSize: 12 }}>
            {error}
          </div>
        </div>
      )}

      {/* Live Console */}
      <div className="panel">
        <div className="panel-head">
          <div className="panel-title">
            <Terminal size={15} color="var(--accent)" />
            <span>实时任务日志</span>
            {activeJobId && <span className="mono dim">#{activeJobId}</span>}
            {badge && <span className={`badge ${badge.cls}`}>{badge.text}</span>}
          </div>
          <div className="field-row mono muted" style={{ fontSize: 12 }}>
            {activeJobId && <span>耗时：{activeElapsed.toFixed(2)} s</span>}
            {activeExitCode !== null && <span>退出码：{activeExitCode}</span>}
          </div>
        </div>

        <div className="terminal" ref={terminalRef}>
          {logs.length === 0 ? (
            <span className="dim">等待启动任务... 日志将通过增量轮询实时输出在此终端。</span>
          ) : (
            logs.map((line, idx) => {
              const cls = line.startsWith("[ui]")
                ? "term-ui"
                : line.includes("Error:") || line.includes("failed")
                  ? "term-err"
                  : line.includes("Done:") || line.includes("completed successfully")
                    ? "term-ok"
                    : "";
              return (
                <div key={idx} className={`term-line ${cls}`}>
                  {line}
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Manifest Summary */}
      {manifest && (
        <div className="panel">
          <div className="panel-head">
            <div className="panel-title">run_manifest.json 关键结果摘要</div>
            <div className="field-row">
              <span className="badge badge-ok mono">run_id={manifest.run_id}</span>
              {activeJobId && activeStatus === "succeeded" && onOpenViewer && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => onOpenViewer(activeJobId)}
                >
                  <Eye size={13} />
                  <span>打开视觉检视</span>
                </button>
              )}
            </div>
          </div>

          <div className="kpi-grid" style={{ marginBottom: 14 }}>
            <div className="kpi-card">
              <div className="kpi-label">检出图斑数</div>
              <div className="kpi-value">{manifest.detected_patches.toLocaleString()}</div>
              <div className="kpi-sub">
                瓦片：{manifest.processed_tiles} / 跳过 {manifest.skipped_empty_tiles} / 共{" "}
                {manifest.total_tiles}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">总变化面积 (m²)</div>
              <div className="kpi-value">
                {manifest.total_change_area_m2 >= 1e6
                  ? `${(manifest.total_change_area_m2 / 1e6).toFixed(2)} km²`
                  : `${manifest.total_change_area_m2.toLocaleString(undefined, {
                      maximumFractionDigits: 1,
                    })}`}
              </div>
              <div className="kpi-sub mono">
                {manifest.total_change_area_m2.toLocaleString(undefined, {
                  maximumFractionDigits: 2,
                })}{" "}
                m²
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">峰值堆内存</div>
              <div className="kpi-value">
                {manifest.peak_memory_mb !== null ? `${manifest.peak_memory_mb.toFixed(2)} MB` : "—"}
              </div>
              <div className="kpi-sub mono">
                总耗时：{manifest.stage_timings_sec?.total?.toFixed(2) ?? "—"} s
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">云掩膜剔除率</div>
              <div className="kpi-value">
                {manifest.cloud_mask_applied
                  ? `${(manifest.masked_cloud_ratio * 100).toFixed(2)}%`
                  : "未挂载"}
              </div>
              <div className="kpi-sub">{manifest.cloud_mask_mode ?? "无外置云掩膜"}</div>
            </div>
          </div>

          <div className="kv-grid">
            <div className="kv-k">工作 CRS</div>
            <div className="kv-v mono">{manifest.working_crs ?? "—"}</div>
            <div className="kv-k">prob_map.tif</div>
            <div className="kv-v mono">{artifacts.prob_map ?? manifest.outputs.prob_map ?? "—"}</div>
            <div className="kv-k">result.gpkg</div>
            <div className="kv-v mono">{artifacts.result_gpkg ?? manifest.outputs.result_gpkg ?? "—"}</div>
            <div className="kv-k">run_manifest.json</div>
            <div className="kv-v mono">
              {artifacts.run_manifest ?? manifest.outputs.run_manifest ?? "—"}
            </div>
          </div>
        </div>
      )}

      {/* Job History */}
      {jobs.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <div className="panel-title">会话任务历史（{jobs.length}）</div>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>状态</th>
                  <th>耗时</th>
                  <th>检出图斑</th>
                  <th>输出目录</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((j) => {
                  const jb = statusBadge(j.status);
                  return (
                    <tr key={j.job_id}>
                      <td className="mono">{j.job_id}</td>
                      <td>
                        <span className={`badge ${jb.cls}`}>{jb.text}</span>
                      </td>
                      <td className="mono">{j.elapsed_sec.toFixed(2)} s</td>
                      <td className="mono">{j.manifest ? j.manifest.detected_patches : "—"}</td>
                      <td className="mono muted" style={{ fontSize: 11.5 }}>
                        {j.out_dir}
                      </td>
                      <td>
                        <div className="field-row" style={{ gap: 6 }}>
                          <button type="button" className="btn btn-sm" onClick={() => selectJob(j)}>
                            查看日志
                          </button>
                          {j.status === "succeeded" && onOpenViewer && (
                            <button
                              type="button"
                              className="btn btn-sm btn-primary"
                              onClick={() => onOpenViewer(j.job_id)}
                            >
                              <Eye size={12} />
                              <span>检视</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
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
            if (picker === "yaml") setYamlPath(path);
            else if (picker === "t1") setT1(path);
            else if (picker === "t2") setT2(path);
            else if (picker === "mask1") setMask1(path);
            else if (picker === "mask2") setMask2(path);
            else if (picker === "out_dir") setOutDir(path);
          }}
        />
      )}
    </div>
  );
}
