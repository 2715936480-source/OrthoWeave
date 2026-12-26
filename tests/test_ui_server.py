"""End-to-end tests for OrthoWeave offline local workbench server (`orthoweave ui`)."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyogrio.raw
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import box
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
    cli_res = runner.invoke(
        app,
        ["ui", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert cli_res.exit_code == 0, cli_res.output
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", cli_res.stdout)
    assert "--host" in clean_help
    assert "--port" in clean_help
    assert "--no-browser" in clean_help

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


def _assert_valid_png_data_uri(uri: Any) -> None:
    assert isinstance(uri, str) and uri.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(uri.split(",", 1)[1])
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"


def _write_eval_gpkg(path: Path, polys: list[Any], crs: str) -> Path:
    geoms_wkb = shapely.to_wkb(np.array(polys, dtype=object))
    ids = np.arange(1, len(polys) + 1, dtype=np.int64)
    pyogrio.raw.write(
        path,
        geoms_wkb,
        [ids],
        ["id"],
        layer="detections",
        driver="GPKG",
        geometry_type="MultiPolygon",
        crs=crs,
        promote_to_multi=True,
    )
    return path


def _poll_job_to_done(srv: _RunningServer, job_id: str, timeout_sec: float = 60.0) -> tuple[dict[str, Any], list[str]]:
    offset = 0
    lines: list[str] = []
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        st, _, raw = _http_request(f"{srv.url}/api/jobs/{job_id}/logs?offset={offset}")
        assert st == 200
        payload = json.loads(raw.decode("utf-8"))
        lines.extend(payload["lines"])
        offset = int(payload["next_offset"])
        if payload["status"] != "running":
            return payload, lines
        time.sleep(0.15)
    raise AssertionError(f"Job {job_id} timed out after {timeout_sec}s")


def test_ui_preview_render_e2e(
    aligned_utm_pair: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    t1, t2 = aligned_utm_pair
    out_dir = tmp_path / "preview_run_out"
    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        st, _, raw = _http_request(f"{srv.url}/api/bootstrap")
        assert st == 200
        auth = {TOKEN_HEADER: json.loads(raw.decode("utf-8"))["token"]}

        # Missing token rejected
        st_unauth, _, _ = _http_request(
            f"{srv.url}/api/preview/render",
            method="POST",
            json_body={"t1": str(t1)},
        )
        assert st_unauth == 403

        # Disallowed file extension rejected
        bad_file = tmp_path / "not_a_raster.exe"
        bad_file.write_bytes(b"nope")
        st_bad, _, _ = _http_request(
            f"{srv.url}/api/preview/render",
            method="POST",
            json_body={"t1": str(bad_file)},
            headers=auth,
        )
        assert st_bad == 400

        # Run real bi-temporal job to produce prob_map.tif & result.gpkg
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
        assert st == 200
        run_job_id = json.loads(raw.decode("utf-8"))["job_id"]
        final_run, logs = _poll_job_to_done(srv, run_job_id)
        assert final_run["status"] == "succeeded", "\n".join(logs)

        # Render preview via job_id
        st, _, raw = _http_request(
            f"{srv.url}/api/preview/render",
            method="POST",
            json_body={"job_id": run_job_id, "max_size": 512},
            headers=auth,
        )
        assert st == 200, raw.decode("utf-8", errors="replace")
        pv = json.loads(raw.decode("utf-8"))
        assert max(pv["width"], pv["height"]) <= 512
        _assert_valid_png_data_uri(pv["t1_png"])
        _assert_valid_png_data_uri(pv["t2_png"])
        _assert_valid_png_data_uri(pv["prob_png"])
        assert pv["prob_stats"] is not None
        assert pv["total_patches"] >= 1
        assert len(pv["patches"]) == min(pv["total_patches"], pv["max_preview_patches"])
        for patch in pv["patches"]:
            bx0, by0, bx1, by1 = patch["bbox_norm"]
            assert 0.0 <= bx0 <= bx1 <= 1.0
            assert 0.0 <= by0 <= by1 <= 1.0
            assert len(patch["rings_norm"]) >= 1
            for ring in patch["rings_norm"]:
                assert len(ring) >= 3
                for px, py in ring:
                    assert 0.0 <= px <= 1.0
                    assert 0.0 <= py <= 1.0

        # Render preview via result_dir (manifest auto-discovery)
        st2, _, raw2 = _http_request(
            f"{srv.url}/api/preview/render",
            method="POST",
            json_body={"result_dir": str(out_dir), "max_size": 256},
            headers=auth,
        )
        assert st2 == 200, raw2.decode("utf-8", errors="replace")
        pv2 = json.loads(raw2.decode("utf-8"))
        assert max(pv2["width"], pv2["height"]) <= 256
        _assert_valid_png_data_uri(pv2["t1_png"])
        _assert_valid_png_data_uri(pv2["prob_png"])

        # Non-eval job cannot serve qa-report
        st_qa_404, _, _ = _http_request(
            f"{srv.url}/api/jobs/{run_job_id}/qa-report",
            headers=auth,
        )
        assert st_qa_404 == 404


def test_ui_eval_job_and_qa_report_e2e(tmp_path: Path) -> None:
    size = 128
    tf = from_origin(500000.0, 3401280.0, 10.0, 10.0)
    rng = np.random.default_rng(11)
    t1 = tmp_path / "eval_t1.tif"
    t2 = tmp_path / "eval_t2.tif"
    for p in (t1, t2):
        arr = rng.integers(300, 2800, size=(4, size, size), dtype=np.uint16)
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=4,
            dtype="uint16",
            crs="EPSG:32650",
            transform=tf,
            nodata=0,
            tiled=True,
            blockxsize=64,
            blockysize=64,
        ) as dst:
            dst.write(arr)

    def _pbox(c0: int, r0: int, c1: int, r1: int) -> shapely.Polygon:
        x0, y0 = tf @ (c0, r0)
        x1, y1 = tf @ (c1, r1)
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    gt_gpkg = _write_eval_gpkg(
        tmp_path / "gt.gpkg",
        [_pbox(20, 20, 50, 50), _pbox(75, 75, 100, 100)],
        "EPSG:32650",
    )
    pred_gpkg = _write_eval_gpkg(
        tmp_path / "pred.gpkg",
        [_pbox(25, 20, 50, 50), _pbox(10, 80, 30, 100)],
        "EPSG:32650",
    )
    eval_out = tmp_path / "qa_out"

    server = create_ui_server("127.0.0.1", 0)
    with _RunningServer(server) as srv:
        st, _, raw = _http_request(f"{srv.url}/api/bootstrap")
        assert st == 200
        auth = {TOKEN_HEADER: json.loads(raw.decode("utf-8"))["token"]}

        # Unauthenticated POST /api/jobs/eval rejected
        st_unauth, _, _ = _http_request(
            f"{srv.url}/api/jobs/eval",
            method="POST",
            json_body={
                "pred": str(pred_gpkg),
                "gt": str(gt_gpkg),
                "t1": str(t1),
                "out_dir": str(eval_out),
            },
        )
        assert st_unauth == 403

        # Start real eval job
        st, _, raw = _http_request(
            f"{srv.url}/api/jobs/eval",
            method="POST",
            json_body={
                "pred": str(pred_gpkg),
                "gt": str(gt_gpkg),
                "t1": str(t1),
                "t2": str(t2),
                "out_dir": str(eval_out),
                "top_k": 4,
                "iou_threshold": 0.5,
            },
            headers=auth,
        )
        assert st == 200, raw.decode("utf-8", errors="replace")
        eval_job_id = json.loads(raw.decode("utf-8"))["job_id"]
        final_eval, logs = _poll_job_to_done(srv, eval_job_id)
        assert final_eval["status"] == "succeeded", "\n".join(logs)
        assert final_eval["exit_code"] == 0
        assert final_eval["qa_metrics"] is not None
        assert final_eval["qa_metrics"]["object_metrics"]["matched_tp"] == 1
        assert (eval_out / "qa_metrics.json").is_file()
        assert (eval_out / "qa_report.html").is_file()

        # qa-report rejects missing token with 403
        st_no_tok, _, _ = _http_request(f"{srv.url}/api/jobs/{eval_job_id}/qa-report")
        assert st_no_tok == 403

        # qa-report returns offline HTML with embedded PNG chips when authorized
        st_ok, headers_ok, raw_html = _http_request(
            f"{srv.url}/api/jobs/{eval_job_id}/qa-report",
            headers=auth,
        )
        assert st_ok == 200
        assert "text/html" in headers_ok.get("content-type", "").lower()
        html_text = raw_html.decode("utf-8")
        assert "data:image/png;base64," in html_text
        assert "http://" not in html_text.lower()
        assert "https://" not in html_text.lower()

        # Nonexistent job returns 404
        st_404, _, _ = _http_request(
            f"{srv.url}/api/jobs/no-such-job/qa-report",
            headers=auth,
        )
        assert st_404 == 404
