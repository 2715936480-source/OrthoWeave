import { useCallback, useEffect, useRef, useState } from "react";
import {
  ClipboardCheck,
  FolderOpen,
  Maximize2,
  Minimize2,
  Play,
  Square,
  Terminal,
} from "lucide-react";
import {
  cancelJob,
  fetchJobLogs,
  fetchJobs,
  fetchQaReportHtml,
  startEvalJob,
  type JobStatus,
  type JobSummary,
  type QAReportMetrics,
} from "../api/client";
import { FileBrowserModal } from "../components/FileBrowserModal";

type PickerField = "pred" | "gt" | "t1" | "t2" | "out_dir";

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

export function EvalView() {
  const [pred, setPred] = useState("");
  const [gt, setGt] = useState("");
  const [t1, setT1] = useState("");
  const [t2, setT2] = useState("");
  const [outDir, setOutDir] = useState("");
  const [topK, setTopK] = useState(6);
  const [iouThr, setIouThr] = useState(0.5);

  const [picker, setPicker] = useState<PickerField | null>(null);
  const [evalJobs, setEvalJobs] = useState<JobSummary[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeStatus, setActiveStatus] = useState<JobStatus | null>(null);
  const [activeElapsed, setActiveElapsed] = useState(0);
  const [activeExitCode, setActiveExitCode] = useState<number | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [qaMetrics, setQaMetrics] = useState<QAReportMetrics | null>(null);
  const [qaHtml, setQaHtml] = useState<string | null>(null);
  const [reportExpanded, setReportExpanded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const offsetRef = useRef(0);
  const terminalRef = useRef<HTMLDivElement | null>(null);

  const refreshEvalJobs = useCallback(async () => {
    try {
      setEvalJobs(await fetchJobs("eval"));
    } catch {
      // ignore transient poll errors
    }
  }, []);

  useEffect(() => {
    void refreshEvalJobs();
  }, [refreshEvalJobs]);

  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [logs]);

  const loadReportHtml = useCallback(async (jobId: string) => {
    try {
      const html = await fetchQaReportHtml(jobId);
      setQaHtml(html);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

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
        if (res.qa_metrics) setQaMetrics(res.qa_metrics);

        if (res.status === "running") {
          timer = window.setTimeout(() => void poll(), 450);
        } else {
          void refreshEvalJobs();
          if (res.status === "succeeded" && res.artifacts.qa_report) {
            void loadReportHtml(activeJobId);
          }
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
  }, [activeJobId, refreshEvalJobs, loadReportHtml]);

  const fillFromLatestRun = async () => {
    setError(null);
    try {
      const runs = await fetchJobs("run");
      const latest = runs.find((j) => j.status === "succeeded");
      if (!latest) {
        setError("本次会话中尚未有已完成的推理任务。");
        return;
      }
      if (latest.artifacts.result_gpkg) setPred(latest.artifacts.result_gpkg);
      if (latest.t1) setT1(latest.t1);
      if (latest.t2) setT2(latest.t2);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const selectJob = (job: JobSummary) => {
    offsetRef.current = 0;
    setLogs([]);
    setQaMetrics(job.qa_metrics);
    setQaHtml(null);
    setActiveStatus(job.status);
    setActiveElapsed(job.elapsed_sec);
    setActiveExitCode(job.exit_code);
    setActiveJobId(job.job_id);
  };

  const handleStart = async () => {
    setError(null);
    if (!pred.trim() || !gt.trim() || !t1.trim() || !outDir.trim()) {
      setError("请完整选择 Pred (.gpkg)、GT (.gpkg)、T1 影像及输出目录。");
      return;
    }
    setSubmitting(true);
    try {
      const res = await startEvalJob({
        pred: pred.trim(),
        gt: gt.trim(),
        t1: t1.trim(),
        t2: t2.trim() || undefined,
        out_dir: outDir.trim(),
        top_k: topK,
        iou_threshold: iouThr,
      });
      selectJob(res.job);
      void refreshEvalJobs();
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
      void refreshEvalJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const pickerConfig: Record<
    PickerField,
    { title: string; mode: "file" | "dir"; exts?: string[]; init: string }
  > = {
    pred: { title: "选择预测结果 Pred (.gpkg)", mode: "file", exts: [".gpkg"], init: pred },
    gt: { title: "选择真值矢量 GT (.gpkg)", mode: "file", exts: [".gpkg"], init: gt || pred },
    t1: { title: "选择参考主影像 T1 (.tif)", mode: "file", exts: [".tif", ".tiff"], init: t1 },
    t2: { title: "选择对比影像 T2 (.tif，可选)", mode: "file", exts: [".tif", ".tiff"], init: t2 || t1 },
    out_dir: { title: "选择质检报告输出目录", mode: "dir", init: outDir },
  };
  const activePicker = picker ? pickerConfig[picker] : null;
  const badge = activeStatus ? statusBadge(activeStatus) : null;

  return (
    <div className="page-stack">
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <ClipboardCheck size={16} color="var(--accent)" />
              <span>离线定量质检工作台（Eval QA）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              调用后台 <span className="mono">orthoweave eval</span> 计算像素级混淆矩阵、对象级 IoU 匹配，并在页面内嵌离线误差图集 <span className="mono">qa_report.html</span>。
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => void fillFromLatestRun()}>
            从最近推理任务填入
          </button>
        </div>

        <div className="grid-2" style={{ gap: 12 }}>
          {(
            [
              { key: "pred", label: "预测结果 Pred (.gpkg，必填)", val: pred, set: setPred },
              { key: "gt", label: "真值矢量 GT (.gpkg，必填)", val: gt, set: setGt },
              { key: "t1", label: "T1 参考影像 (.tif，必填)", val: t1, set: setT1 },
              { key: "t2", label: "T2 对比影像 (.tif，可选)", val: t2, set: setT2 },
              { key: "out_dir", label: "报告输出目录（必填）", val: outDir, set: setOutDir },
            ] as const
          ).map((row) => (
            <div className="field" key={row.key}>
              <label className="field-label">{row.label}</label>
              <div className="field-row">
                <input
                  className="input mono"
                  value={row.val}
                  onChange={(e) => row.set(e.target.value)}
                  placeholder="点击浏览或粘贴本地路径..."
                />
                <button type="button" className="btn" onClick={() => setPicker(row.key)}>
                  <FolderOpen size={14} />
                  <span>浏览</span>
                </button>
              </div>
            </div>
          ))}

          <div className="grid-2" style={{ gap: 10 }}>
            <div className="field">
              <label className="field-label">Top-K 误差切片数</label>
              <input
                className="input mono"
                type="number"
                min={0}
                max={30}
                value={topK}
                onChange={(e) => setTopK(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>
            <div className="field">
              <label className="field-label">对象匹配 IoU 阈值</label>
              <input
                className="input mono"
                type="number"
                min={0.05}
                max={1}
                step={0.05}
                value={iouThr}
                onChange={(e) => setIouThr(Number(e.target.value) || 0.5)}
              />
            </div>
          </div>
        </div>

        <div className="field-row" style={{ marginTop: 12 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={submitting || activeStatus === "running"}
            onClick={() => void handleStart()}
          >
            <Play size={14} />
            <span>{submitting ? "启动中..." : "开始离线定量质检"}</span>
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

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">质检任务提示</div>
          <div className="mono">{error}</div>
        </div>
      )}

      {/* Live Logs */}
      <div className="panel">
        <div className="panel-head">
          <div className="panel-title">
            <Terminal size={15} color="var(--accent)" />
            <span>质检日志输出</span>
            {activeJobId && <span className="mono dim">#{activeJobId}</span>}
            {badge && <span className={`badge ${badge.cls}`}>{badge.text}</span>}
          </div>
          <div className="field-row mono muted" style={{ fontSize: 12 }}>
            {activeJobId && <span>耗时：{activeElapsed.toFixed(2)} s</span>}
            {activeExitCode !== null && <span>退出码：{activeExitCode}</span>}
          </div>
        </div>

        <div className="terminal" ref={terminalRef} style={{ height: 190 }}>
          {logs.length === 0 ? (
            <span className="dim">等待启动质检任务...</span>
          ) : (
            logs.map((line, idx) => (
              <div
                key={idx}
                className={`term-line ${
                  line.startsWith("[ui]")
                    ? "term-ui"
                    : line.includes("Error:") || line.includes("failed")
                      ? "term-err"
                      : line.includes("completed successfully")
                        ? "term-ok"
                        : ""
                }`}
              >
                {line}
              </div>
            ))
          )}
        </div>
      </div>

      {/* Key Metrics */}
      {qaMetrics && (
        <div className="panel">
          <div className="panel-head">
            <div className="panel-title">qa_metrics.json 定量精度指标</div>
            <span className="badge badge-info mono">
              {qaMetrics.reference_crs} · valid {qaMetrics.valid_pixels.toLocaleString()} px
            </span>
          </div>

          <div className="kpi-grid" style={{ marginBottom: 12 }}>
            <div className="kpi-card">
              <div className="kpi-label">像素级 IoU / F1</div>
              <div className="kpi-value">{qaMetrics.pixel_metrics.iou.toFixed(4)}</div>
              <div className="kpi-sub mono">
                F1={qaMetrics.pixel_metrics.f1_score.toFixed(4)} · Kappa=
                {qaMetrics.pixel_metrics.kappa.toFixed(4)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">UA / PA (精确率/召回率)</div>
              <div className="kpi-value">{qaMetrics.pixel_metrics.user_accuracy.toFixed(4)}</div>
              <div className="kpi-sub mono">
                PA={qaMetrics.pixel_metrics.producer_accuracy.toFixed(4)} · OA=
                {qaMetrics.pixel_metrics.overall_accuracy.toFixed(4)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">像素混淆矩阵 (TP / FP / FN)</div>
              <div className="kpi-value" style={{ fontSize: 15 }}>
                {qaMetrics.confusion_matrix.tp.toLocaleString()} /{" "}
                {qaMetrics.confusion_matrix.fp.toLocaleString()} /{" "}
                {qaMetrics.confusion_matrix.fn.toLocaleString()}
              </div>
              <div className="kpi-sub mono">
                TN={qaMetrics.confusion_matrix.tn.toLocaleString()} · 排除 NoData=
                {qaMetrics.excluded_nodata_pixels.toLocaleString()}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">对象级 F1 (IoU≥{qaMetrics.object_metrics.iou_threshold})</div>
              <div className="kpi-value">{qaMetrics.object_metrics.f1_score.toFixed(4)}</div>
              <div className="kpi-sub mono">
                TP={qaMetrics.object_metrics.matched_tp} · FP={qaMetrics.object_metrics.fp_count} ·
                FN={qaMetrics.object_metrics.fn_count}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Embedded Offline QA HTML Report */}
      {qaHtml && (
        <div className={reportExpanded ? "qa-iframe-expanded" : "panel"}>
          <div className="panel-head">
            <div className="panel-title">离线误差图集报告（qa_report.html）</div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setReportExpanded((v) => !v)}
            >
              {reportExpanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
              <span>{reportExpanded ? "退出全宽" : "全宽展开"}</span>
            </button>
          </div>
          <iframe
            title="OrthoWeave Offline QA Report"
            sandbox="allow-scripts"
            srcDoc={qaHtml}
            className="qa-iframe"
            style={{ height: reportExpanded ? "calc(100vh - 96px)" : 640 }}
          />
        </div>
      )}

      {/* Eval Job History */}
      {evalJobs.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <div className="panel-title">质检任务历史（{evalJobs.length}）</div>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>状态</th>
                  <th>耗时</th>
                  <th>像素 IoU</th>
                  <th>输出目录</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {evalJobs.map((j) => {
                  const jb = statusBadge(j.status);
                  return (
                    <tr key={j.job_id}>
                      <td className="mono">{j.job_id}</td>
                      <td>
                        <span className={`badge ${jb.cls}`}>{jb.text}</span>
                      </td>
                      <td className="mono">{j.elapsed_sec.toFixed(2)} s</td>
                      <td className="mono">
                        {j.qa_metrics ? j.qa_metrics.pixel_metrics.iou.toFixed(4) : "—"}
                      </td>
                      <td className="mono muted" style={{ fontSize: 11.5 }}>
                        {j.out_dir}
                      </td>
                      <td>
                        <button type="button" className="btn btn-sm" onClick={() => selectJob(j)}>
                          查看报告
                        </button>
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
            if (picker === "pred") setPred(path);
            else if (picker === "gt") setGt(path);
            else if (picker === "t1") setT1(path);
            else if (picker === "t2") setT2(path);
            else if (picker === "out_dir") setOutDir(path);
          }}
        />
      )}
    </div>
  );
}
