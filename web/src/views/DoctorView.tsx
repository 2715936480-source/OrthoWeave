import { useCallback, useEffect, useState } from "react";
import { Activity, CheckCircle2, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import { fetchDoctor, type DoctorReport } from "../api/client";

export function DoctorView() {
  const [report, setReport] = useState<DoctorReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setReport(await fetchDoctor());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const ortProviders = Array.isArray(report?.libraries?.onnxruntime?.available_providers)
    ? (report?.libraries?.onnxruntime?.available_providers as string[]).join(", ")
    : "—";

  return (
    <div className="page-stack">
      <div className="panel">
        <div className="panel-head" style={{ marginBottom: 4 }}>
          <div>
            <div className="panel-title">
              <Activity size={16} color="var(--accent)" />
              <span>工作台总览 &amp; 离线环境体检（Doctor）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              实时探测 Python、GDAL、PROJ、GEOS、ONNX Runtime 提供器、断网锁及 64×64 端到端冒烟测试。
            </div>
          </div>
          <button type="button" className="btn btn-primary" disabled={loading} onClick={() => void load()}>
            <RefreshCw size={13} className={loading ? "spin" : ""} />
            <span>{loading ? "体检中..." : "重新体检"}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">环境体检请求失败</div>
          <div>{error}</div>
        </div>
      )}

      {report && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">环境健康状态</div>
              <div className="kpi-value" style={{ color: report.healthy ? "var(--ok)" : "var(--err)" }}>
                {report.healthy ? "HEALTHY" : "UNHEALTHY"}
              </div>
              <div className="kpi-sub">Engine v{report.engine_version}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">PROJ 离线断网锁</div>
              <div
                className="kpi-value"
                style={{ color: !report.proj_network_enabled ? "var(--ok)" : "var(--err)" }}
              >
                {!report.proj_network_enabled ? "LOCKED" : "OPEN"}
              </div>
              <div className="kpi-sub">network_enabled={String(report.proj_network_enabled)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">微缩端到端冒烟测试</div>
              <div
                className="kpi-value"
                style={{ color: report.smoke_test_passed ? "var(--ok)" : "var(--err)" }}
              >
                {report.smoke_test_passed ? "PASS" : "FAIL"}
              </div>
              <div className="kpi-sub mono">
                {report.smoke_test_elapsed_ms.toFixed(1)} ms · 临时清理:{" "}
                {report.smoke_test_temp_cleaned ? "是" : "否"}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Python / OS</div>
              <div className="kpi-value">{report.python_version}</div>
              <div className="kpi-sub">
                {report.platform_system} {report.platform_release} ({report.architecture})
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-head">
                <div className="panel-title">
                  <ShieldCheck size={15} color="var(--ok)" />
                  <span>运行环境详情</span>
                </div>
              </div>
              <div className="kv-grid">
                <div className="kv-k">Python 可执行文件</div>
                <div className="kv-v mono">{report.python_executable}</div>
                <div className="kv-k">操作系统</div>
                <div className="kv-v">
                  {report.platform_system} {report.platform_release} ({report.architecture})
                </div>
                <div className="kv-k">ORT Providers</div>
                <div className="kv-v mono">{ortProviders}</div>
                <div className="kv-k">GDAL (rasterio)</div>
                <div className="kv-v mono">
                  {String(report.libraries?.rasterio?.gdal_version ?? "—")}
                </div>
                <div className="kv-k">PROJ (pyproj)</div>
                <div className="kv-v mono">
                  {String(report.libraries?.pyproj?.proj_version ?? "—")}
                </div>
                <div className="kv-k">GEOS (shapely)</div>
                <div className="kv-v mono">
                  {String(report.libraries?.shapely?.geos_version ?? "—")}
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <div className="panel-title">核心依赖版本</div>
              </div>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>组件</th>
                      <th>版本</th>
                      <th>状态</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(report.libraries).map(([name, info]) => {
                      const hasErr = "error" in info;
                      return (
                        <tr key={name}>
                          <td className="mono">{name}</td>
                          <td className="mono">{hasErr ? "—" : String(info.version ?? "—")}</td>
                          <td>
                            <span className={`badge ${hasErr ? "badge-err" : "badge-ok"}`}>
                              {hasErr ? "FAIL" : "OK"}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head">
              <div className="panel-title">逐项体检清单（{report.checks.length} 项）</div>
            </div>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th style={{ width: 90 }}>结果</th>
                    <th style={{ width: 190 }}>检查项</th>
                    <th>详细信息</th>
                  </tr>
                </thead>
                <tbody>
                  {report.checks.map((chk) => (
                    <tr key={chk.name}>
                      <td>
                        <span className={`badge ${chk.ok ? "badge-ok" : "badge-err"}`}>
                          {chk.ok ? <CheckCircle2 size={12} /> : <XCircle size={12} />}
                          {chk.ok ? "OK" : "FAIL"}
                        </span>
                      </td>
                      <td className="mono">{chk.name}</td>
                      <td className="muted mono" style={{ fontSize: 12 }}>
                        {chk.detail}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
