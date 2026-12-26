"""End-to-end tests for OrthoWeave offline local workbench server (`orthoweave ui`)."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from typer.testing import CliRunner

from orthoweave import __version__
from orthoweave.cli import app
from orthoweave.schemas.doctor import DoctorReport
from orthoweave.schemas.inspect import InspectReport
from orthoweave.ui.server import TOKEN_HEADER, OrthoWeaveUIServer, create_ui_server

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = REPO_ROOT / "src" / "orthoweave" / "ui" / "static" / "index.html"
SAMPLE_YAML = REPO_ROOT / "configs" / "examples" / "sample_spectral_dndvi.yaml"

runner = CliRunner()


class _RunningServer:
    def __init__(self, server: OrthoWeaveUIServer) -> None:
        self.server = server
        self.url = server.url
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="test-ui-server",
            daemon=True,
        )

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.server.shutdown_gracefully()
        self._thread.join(timeout=3.0)


def _http_request(
    url: str,
    *,
    method: str = "GET",
    json_body: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data: Optional[bytes] = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), resp_headers, exc.read()


def test_ui_static_and_offline_guarantees() -> None:
    assert STATIC_INDEX.is_file(), f"Missing built UI index: {STATIC_INDEX}"
    index_text = STATIC_INDEX.read_text(encoding="utf-8")
    assert len(index_text.strip()) > 0
    assert "http://" not in index_text.lower()
    assert "https://" not in index_text.lower()

    # Check referenced local JS asset exists and is served with JavaScript MIME type.
    js_refs = re.findall(r'src="(/assets/[^"]+\.js)"', index_text)
    assert js_refs, f"No local /assets/*.js script found in {STATIC_INDEX}"

    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        status, headers, body = _http_request(f"{srv.url}/")
        assert status == 200
        assert "text/html" in headers.get("content-type", "").lower()
        assert b"OrthoWeave" in body
        assert headers.get("x-content-type-options") == "nosniff"

        js_status, js_headers, js_body = _http_request(f"{srv.url}{js_refs[0]}")
        assert js_status == 200
        assert "javascript" in js_headers.get("content-type", "").lower()
        assert len(js_body) > 100

        # SPA route fallback serves index.html
        spa_status, spa_headers, spa_body = _http_request(f"{srv.url}/run-studio")
        assert spa_status == 200
        assert "text/html" in spa_headers.get("content-type", "").lower()
        assert b"<div id=\"root\">" in spa_body


def test_ui_read_endpoints_and_host_guard(tmp_path: Path) -> None:
    # Create an allowlisted file and a disallowed file to verify fs filtering.
    (tmp_path / "sample.tif").write_bytes(b"fake")
    (tmp_path / "secret.exe").write_bytes(b"fake")
    (tmp_path / "nested").mkdir()

    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        # 1. bootstrap
        st, _, raw = _http_request(f"{srv.url}/api/bootstrap")
        assert st == 200
        boot = json.loads(raw.decode("utf-8"))
        assert boot["version"] == __version__
        assert boot["token"] == server.session_token
        assert boot["proj_network_enabled"] is False
        assert boot["has_static_build"] is True

        # 2. doctor
        st, _, raw = _http_request(f"{srv.url}/api/doctor")
        assert st == 200
        doc = DoctorReport.model_validate_json(raw.decode("utf-8"))
        assert doc.healthy is True
        assert doc.proj_network_enabled is False

        # 3. profiles
        st, _, raw = _http_request(f"{srv.url}/api/profiles")
        assert st == 200
        profiles = json.loads(raw.decode("utf-8"))["profiles"]
        assert len(profiles) == 8
        assert any(p["name"] == "sentinel2_l2a" for p in profiles)

        # 4. presets
        st, _, raw = _http_request(f"{srv.url}/api/presets")
        assert st == 200
        presets = json.loads(raw.decode("utf-8"))["presets"]
        assert any(p["filename"] == "sample_spectral_dndvi.yaml" for p in presets)

        # 5. fs/list with extension allowlist
        import urllib.parse

        q_path = urllib.parse.quote(str(tmp_path), safe="")
        st, _, raw = _http_request(f"{srv.url}/api/fs/list?path={q_path}")
        assert st == 200
        fs_data = json.loads(raw.decode("utf-8"))
        names = [e["name"] for e in fs_data["entries"]]
        assert "nested" in names
        assert "sample.tif" in names
        assert "secret.exe" not in names
        assert len(fs_data["drives"]) >= 1

        # 6. Host guard blocks non-loopback Host headers
        st, _, _ = _http_request(
            f"{srv.url}/api/bootstrap",
            headers={"Host": "evil.example:80"},
        )
        assert st == 403


def test_ui_post_token_enforcement(aligned_utm_pair: tuple[Path, Path], tmp_path: Path) -> None:
    t1, t2 = aligned_utm_pair
    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        # Missing token
        for route, body in (
            ("/api/inspect", {"t1": str(t1), "t2": str(t2)}),
            (
                "/api/jobs/run",
                {
                    "model_yaml_path": str(SAMPLE_YAML),
                    "t1": str(t1),
                    "t2": str(t2),
                    "out_dir": str(tmp_path / "blocked"),
                },
            ),
            ("/api/jobs/nonexistent/cancel", {}),
        ):
            st, _, _ = _http_request(f"{srv.url}{route}", method="POST", json_body=body)
            assert st == 403, f"Expected 403 without token on {route}, got {st}"

            st_bad, _, _ = _http_request(
                f"{srv.url}{route}",
                method="POST",
                json_body=body,
                headers={TOKEN_HEADER: "wrong-token"},
            )
            assert st_bad == 403, f"Expected 403 with wrong token on {route}, got {st_bad}"


def test_ui_inspect_and_run_job_e2e(
    aligned_utm_pair: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    t1, t2 = aligned_utm_pair
    out_dir = tmp_path / "ui_run_out"

    # CLI help smoke check
    cli_res = runner.invoke(app, ["ui", "--help"])
    assert cli_res.exit_code == 0, cli_res.output
    assert "--no-browser" in cli_res.stdout

    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        st, _, raw = _http_request(f"{srv.url}/api/bootstrap")
        assert st == 200
        token = json.loads(raw.decode("utf-8"))["token"]
        auth = {TOKEN_HEADER: token}

        # 1. POST /api/inspect
        st, _, raw = _http_request(
            f"{srv.url}/api/inspect",
            method="POST",
            json_body={"t1": str(t1), "t2": str(t2)},
            headers=auth,
        )
        assert st == 200, raw.decode("utf-8", errors="replace")
        inspect_report = InspectReport.model_validate_json(raw.decode("utf-8"))
        assert inspect_report.mode == "pair"
        assert inspect_report.comparison is not None
        assert inspect_report.comparison.crs_match is True

        # 2. POST /api/jobs/run
        st, _, raw = _http_request(
            f"{srv.url}/api/jobs/run",
            method="POST",
            json_body={
                "model_yaml_text": SAMPLE_YAML.read_text(encoding="utf-8"),
                "t1": str(t1),
                "t2": str(t2),
                "out_dir": str(out_dir),
            },
            headers=auth,
        )
        assert st == 200, raw.decode("utf-8", errors="replace")
        job_id = json.loads(raw.decode("utf-8"))["job_id"]
        assert isinstance(job_id, str) and len(job_id) > 0

        # 3. Poll incremental logs until terminal status
        offset = 0
        collected_lines: list[str] = []
        final_payload: Optional[dict[str, Any]] = None
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            st, _, raw = _http_request(f"{srv.url}/api/jobs/{job_id}/logs?offset={offset}")
            assert st == 200
            payload = json.loads(raw.decode("utf-8"))
            collected_lines.extend(payload["lines"])
            offset = int(payload["next_offset"])
            if payload["status"] != "running":
                final_payload = payload
                break
            time.sleep(0.15)

        assert final_payload is not None, "UI run job timed out."
        assert final_payload["status"] == "succeeded", (
            f"Job failed: {final_payload}\nLogs:\n" + "\n".join(collected_lines)
        )
        assert final_payload["exit_code"] == 0
        assert final_payload["manifest"] is not None
        assert final_payload["manifest"]["status"] == "completed"
        assert len(collected_lines) >= 3

        assert (out_dir / "prob_map.tif").is_file()
        assert (out_dir / "result.gpkg").is_file()
        assert (out_dir / "run_manifest.json").is_file()
