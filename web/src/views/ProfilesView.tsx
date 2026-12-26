import { useEffect, useMemo, useState } from "react";
import { CloudOff, Satellite, Search } from "lucide-react";
import { fetchProfiles, type SensorProfile } from "../api/client";

export function ProfilesView() {
  const [profiles, setProfiles] = useState<SensorProfile[]>([]);
  const [keyword, setKeyword] = useState("");
  const [onlyCloud, setOnlyCloud] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void fetchProfiles()
      .then(setProfiles)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const filtered = useMemo(() => {
    const q = keyword.trim().toLowerCase();
    return profiles.filter((p) => {
      if (onlyCloud && !p.has_cloud_mask_preset) return false;
      if (!q) return true;
      const hay = [
        p.name,
        p.display_name,
        p.resolution_m,
        p.description,
        ...Object.keys(p.band_mapping),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [profiles, keyword, onlyCloud]);

  return (
    <div className="page-stack">
      <div className="panel">
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <div className="panel-title">
              <Satellite size={16} color="var(--accent)" />
              <span>内置卫星传感器档案库（{profiles.length} 种）</span>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
              离线预置国内外主流光学卫星标准波段索引（1-based）、量化位数、推荐缩放因子与云掩膜预设。
            </div>
          </div>
          <span className="badge badge-info mono">
            显示 {filtered.length} / {profiles.length}
          </span>
        </div>

        <div className="field-row">
          <div style={{ position: "relative", flex: 1 }}>
            <Search
              size={14}
              style={{
                position: "absolute",
                left: 10,
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--text-dim)",
              }}
            />
            <input
              className="input"
              style={{ paddingLeft: 32 }}
              value={keyword}
              onChange={(e) => setKeyword(e.target.value)}
              placeholder="检索传感器名称、代号（如 sentinel2、gf2、jl1）或波段名（NIR、SWIR2、RE1）..."
            />
          </div>
          <button
            type="button"
            className={`btn ${onlyCloud ? "btn-primary" : ""}`}
            onClick={() => setOnlyCloud((v) => !v)}
          >
            <CloudOff size={13} />
            <span>仅看含云掩膜预设</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <div className="alert-title">加载传感器档案失败</div>
          <div>{error}</div>
        </div>
      )}

      <div className="grid-profiles">
        {filtered.map((p) => (
          <div className="panel" key={p.name} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 14 }}>{p.display_name}</div>
                <div className="mono dim" style={{ fontSize: 11.5 }}>
                  {p.name}
                </div>
              </div>
              {p.has_cloud_mask_preset ? (
                <span className="badge badge-ok">
                  <CloudOff size={11} />
                  {p.cloud_mask_mode}
                </span>
              ) : (
                <span className="badge">无内置云预设</span>
              )}
            </div>

            <div className="muted" style={{ fontSize: 12 }}>
              {p.description}
            </div>

            <div className="kv-grid" style={{ gridTemplateColumns: "110px minmax(0,1fr)" }}>
              <div className="kv-k">空间分辨率</div>
              <div className="kv-v mono">{p.resolution_m}</div>
              <div className="kv-k">量化 / 缩放</div>
              <div className="kv-v mono">
                {p.bit_depth}-bit / scale={p.default_scale_factor}
              </div>
              {p.has_cloud_mask_preset && (
                <>
                  <div className="kv-k">无效云类别</div>
                  <div className="kv-v mono">[{p.cloud_mask_invalid_values.join(", ")}]</div>
                </>
              )}
            </div>

            <div>
              <div className="field-label" style={{ marginBottom: 5 }}>
                波段映射（1-based）
              </div>
              <div className="chip-row">
                {Object.entries(p.band_mapping).map(([band, idx]) => (
                  <span className="chip" key={band}>
                    {band}
                    <span className="chip-idx">:{idx}</span>
                  </span>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>

      {filtered.length === 0 && !error && (
        <div className="panel empty-state">未找到匹配「{keyword}」的传感器档案。</div>
      )}
    </div>
  );
}
