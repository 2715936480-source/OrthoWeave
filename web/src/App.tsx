import { useEffect, useState } from "react";
import {
  Activity,
  ClipboardCheck,
  Eye,
  Layers,
  Moon,
  Satellite,
  ScanSearch,
  ShieldCheck,
  Sun,
  Workflow,
} from "lucide-react";
import { apiBootstrap, type BootstrapInfo } from "./api/client";
import { DoctorView } from "./views/DoctorView";
import { EvalView } from "./views/EvalView";
import { InspectView } from "./views/InspectView";
import { ProfilesView } from "./views/ProfilesView";
import { ResultViewerView, type ViewerTarget } from "./views/ResultViewerView";
import { RunStudioView } from "./views/RunStudioView";

type NavKey = "doctor" | "profiles" | "inspect" | "run" | "viewer" | "eval";

const NAV_ITEMS: { key: NavKey; label: string; icon: typeof Activity }[] = [
  { key: "doctor", label: "总览与环境体检", icon: Activity },
  { key: "profiles", label: "传感器档案库", icon: Satellite },
  { key: "inspect", label: "影像流式体检", icon: ScanSearch },
  { key: "run", label: "推理与编织台", icon: Workflow },
  { key: "viewer", label: "结果检视 (Viewer)", icon: Eye },
  { key: "eval", label: "定量质检 (Eval QA)", icon: ClipboardCheck },
];

export function App() {
  const [nav, setNav] = useState<NavKey>("doctor");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [boot, setBoot] = useState<BootstrapInfo | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [viewerTarget, setViewerTarget] = useState<ViewerTarget | null>(null);

  const openViewerForJob = (jobId: string) => {
    setViewerTarget({ jobId });
    setNav("viewer");
  };

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    void apiBootstrap()
      .then(setBoot)
      .catch((err) => setBootError(err instanceof Error ? err.message : String(err)));
  }, []);

  const currentNav = NAV_ITEMS.find((n) => n.key === nav) ?? NAV_ITEMS[0];

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Layers size={17} />
          </div>
          <div>
            <div className="brand-title">OrthoWeave</div>
            <div className="brand-sub">离线遥感工作台</div>
          </div>
        </div>

        <nav className="nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.key}
                type="button"
                className={`nav-btn ${nav === item.key ? "active" : ""}`}
                onClick={() => setNav(item.key)}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-foot">
          <span className="mono">UI Wave 2 · Localhost</span>
          <span>零 CDN · 零外部瓦片</span>
          <span>仅监听 127.0.0.1</span>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="topbar-left">
            <span>{currentNav.label}</span>
          </div>
          <div className="topbar-right">
            <span className="badge mono">v{boot?.version ?? "0.1.0"}</span>
            {boot ? (
              <span
                className={`badge ${!boot.proj_network_enabled ? "badge-ok" : "badge-err"}`}
                title="PROJ 离线断网锁状态"
              >
                <span className="dot" />
                <ShieldCheck size={12} />
                <span>{!boot.proj_network_enabled ? "PROJ Offline" : "PROJ Network ON"}</span>
              </span>
            ) : bootError ? (
              <span className="badge badge-err">API 未连接</span>
            ) : (
              <span className="badge">初始化中...</span>
            )}
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              title="切换深色/浅色主题"
            >
              {theme === "dark" ? <Sun size={13} /> : <Moon size={13} />}
              <span>{theme === "dark" ? "浅色" : "深色"}</span>
            </button>
          </div>
        </header>

        <main className="content">
          {bootError ? (
            <div className="alert alert-error">
              <div className="alert-title">无法初始化本地会话（/api/bootstrap）</div>
              <div className="mono">{bootError}</div>
            </div>
          ) : !boot ? (
            <div className="panel empty-state">正在连接本地 OrthoWeave 离线服务...</div>
          ) : (
            <>
              {nav === "doctor" && <DoctorView />}
              {nav === "profiles" && <ProfilesView />}
              {nav === "inspect" && <InspectView />}
              {nav === "run" && <RunStudioView onOpenViewer={openViewerForJob} />}
              {nav === "viewer" && (
                <ResultViewerView
                  initialTarget={viewerTarget}
                  onTargetConsumed={() => setViewerTarget(null)}
                />
              )}
              {nav === "eval" && <EvalView />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
