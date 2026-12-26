import { useCallback, useEffect, useState } from "react";
import { ArrowUp, File, Folder, HardDrive, RefreshCw, X } from "lucide-react";
import { fetchFsList, type FsEntry, type FsListResponse } from "../api/client";

interface FileBrowserModalProps {
  open: boolean;
  title: string;
  mode: "file" | "dir";
  extensions?: string[];
  initialPath?: string;
  onClose: () => void;
  onSelect: (path: string) => void;
}

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function joinChildPath(baseDir: string, childName: string): string {
  const sep = baseDir.includes("\\") ? "\\" : "/";
  const trimmed = baseDir.endsWith("\\") || baseDir.endsWith("/") ? baseDir.slice(0, -1) : baseDir;
  return `${trimmed}${sep}${childName}`;
}

export function FileBrowserModal({
  open,
  title,
  mode,
  extensions,
  initialPath,
  onClose,
  onSelect,
}: FileBrowserModalProps) {
  const [data, setData] = useState<FsListResponse | null>(null);
  const [pathInput, setPathInput] = useState("");
  const [selected, setSelected] = useState<FsEntry | null>(null);
  const [newSubdir, setNewSubdir] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDir = useCallback(
    async (targetPath?: string) => {
      setLoading(true);
      setError(null);
      setSelected(null);
      try {
        const res = await fetchFsList({
          path: targetPath,
          mode: mode === "dir" ? "dirs" : "all",
          exts: mode === "file" ? extensions : undefined,
        });
        setData(res);
        setPathInput(res.current_path);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [extensions, mode],
  );

  useEffect(() => {
    if (!open) return;
    setNewSubdir("");
    const startDir = initialPath?.trim()
      ? initialPath.trim().replace(/[\\/][^\\/]+\.[A-Za-z0-9]+$/, "")
      : undefined;
    void loadDir(startDir);
  }, [open, initialPath, loadDir]);

  if (!open) return null;

  const confirmDisabled = mode === "file" ? !selected || selected.is_dir : !data;

  const handleConfirm = () => {
    if (mode === "file") {
      if (selected && !selected.is_dir) {
        onSelect(selected.path);
        onClose();
      }
      return;
    }
    if (!data) return;
    const base = selected && selected.is_dir ? selected.path : data.current_path;
    const sub = newSubdir.trim();
    onSelect(sub ? joinChildPath(base, sub) : base);
    onClose();
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div className="panel-title">
            <HardDrive size={16} />
            <span>{title}</span>
          </div>
          <button className="btn btn-sm" onClick={onClose} type="button">
            <X size={14} />
          </button>
        </div>

        <div className="modal-body">
          {data && (
            <div className="chip-row">
              {data.drives.map((drv) => (
                <button
                  key={drv}
                  type="button"
                  className="btn btn-sm mono"
                  onClick={() => void loadDir(drv)}
                >
                  {drv}
                </button>
              ))}
              {data.shortcuts.map((sc) => (
                <button
                  key={sc.path}
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void loadDir(sc.path)}
                >
                  {sc.label}
                </button>
              ))}
            </div>
          )}

          <div className="field-row">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!data?.parent_path || loading}
              onClick={() => data?.parent_path && void loadDir(data.parent_path)}
              title="返回上一级"
            >
              <ArrowUp size={14} />
            </button>
            <input
              className="input mono"
              value={pathInput}
              onChange={(e) => setPathInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void loadDir(pathInput);
              }}
              placeholder="输入本地目录路径后回车跳转..."
            />
            <button
              type="button"
              className="btn btn-sm"
              disabled={loading}
              onClick={() => void loadDir(pathInput)}
            >
              <RefreshCw size={13} className={loading ? "spin" : ""} />
              <span>前往</span>
            </button>
          </div>

          {error && (
            <div className="alert alert-error">
              <div className="alert-title">无法读取目录</div>
              <div>{error}</div>
            </div>
          )}

          <div className="modal-list">
            {loading && <div className="empty-state">正在读取本地目录...</div>}
            {!loading && data && data.entries.length === 0 && (
              <div className="empty-state">当前目录无匹配的子目录或受支持文件。</div>
            )}
            {!loading &&
              data?.entries.map((entry) => {
                const isSelected = selected?.path === entry.path;
                return (
                  <div
                    key={entry.path}
                    className={`fs-item ${isSelected ? "selected" : ""}`}
                    onClick={() => setSelected(entry)}
                    onDoubleClick={() => {
                      if (entry.is_dir) {
                        void loadDir(entry.path);
                      } else if (mode === "file") {
                        onSelect(entry.path);
                        onClose();
                      }
                    }}
                  >
                    {entry.is_dir ? (
                      <Folder size={15} color="var(--warn)" />
                    ) : (
                      <File size={15} color="var(--accent)" />
                    )}
                    <span className="fs-name">{entry.name}</span>
                    <span className="fs-meta">
                      {entry.is_dir ? "DIR" : formatBytes(entry.size_bytes)}
                    </span>
                  </div>
                );
              })}
          </div>

          {mode === "dir" && (
            <div className="field">
              <label className="field-label">可选：在选中目录下新建子目录名</label>
              <input
                className="input mono"
                value={newSubdir}
                onChange={(e) => setNewSubdir(e.target.value)}
                placeholder="例如：run_out_s2（留空则直接使用当前目录）"
              />
            </div>
          )}
        </div>

        <div className="modal-foot">
          <div className="dim mono" style={{ fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            {mode === "file"
              ? selected && !selected.is_dir
                ? `已选：${selected.path}`
                : `允许后缀：${(extensions ?? data?.allowed_extensions ?? []).join(" ")}`
              : `输出目标：${
                  selected?.is_dir
                    ? newSubdir.trim()
                      ? joinChildPath(selected.path, newSubdir.trim())
                      : selected.path
                    : data
                      ? newSubdir.trim()
                        ? joinChildPath(data.current_path, newSubdir.trim())
                        : data.current_path
                      : ""
                }`}
          </div>
          <div className="field-row">
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={confirmDisabled}
              onClick={handleConfirm}
            >
              {mode === "file" ? "选择文件" : "选择此目录"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
