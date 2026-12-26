"""Pure-stdlib local HTTP API and static asset server for OrthoWeave workbench."""

from __future__ import annotations

import json
import mimetypes
import re
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import pyproj
import yaml
from pydantic import ValidationError
from rasterio.errors import RasterioIOError

from orthoweave import __version__
from orthoweave.doctor import run_doctor
from orthoweave.io.inspector import inspect_rasters
from orthoweave.sensors import list_sensor_profiles
from orthoweave.ui.fs import list_directory
from orthoweave.ui.jobs import JobManager
from orthoweave.ui.preview import render_preview, resolve_result_dir

# Ensure PROJ network lock is strictly off whenever the UI server runs.
pyproj.network.set_network_enabled(False)

TOKEN_HEADER = "X-OrthoWeave-Token"
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024  # 2 MB

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_EXPLICIT_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}

_JOB_DETAIL_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)$")
_JOB_LOGS_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/logs$")
_JOB_CANCEL_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/cancel$")
_JOB_QA_REPORT_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/qa-report$")

_FALLBACK_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>OrthoWeave Workbench - Build Required</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; padding: 48px; }
    .card { max-width: 640px; margin: 0 auto; background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 24px; }
    code, pre { background: #0f172a; padding: 2px 6px; border-radius: 4px; color: #38bdf8; }
    pre { padding: 12px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="card">
    <h2>OrthoWeave 本地离线工作台前端尚未构建</h2>
    <p>后端本地 API 已就绪，但未在 <code>src/orthoweave/ui/static/</code> 中找到 <code>index.html</code>。</p>
    <p>请在仓库 <code>web/</code> 目录执行以下命令构建纯离线静态资源：</p>
    <pre>cd web
npm install
npm run build</pre>
  </div>
</body>
</html>
"""


def _extract_hostname(host_header: str) -> Optional[str]:
    if not host_header:
        return None
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return None
        return raw[1:end]
    return raw.split(":", 1)[0]


def _is_loopback_host(host_header: str) -> bool:
    hostname = _extract_hostname(host_header)
    return hostname in _LOOPBACK_HOSTS if hostname else False


def _is_loopback_origin(origin_header: Optional[str]) -> bool:
    if not origin_header:
        return True
    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


def _default_presets_dir() -> Optional[Path]:
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "examples"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "configs" / "examples"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return None


def _load_presets(presets_dir: Optional[Path]) -> list[dict[str, Any]]:
    if presets_dir is None or not presets_dir.is_dir():
        return []

    presets: list[dict[str, Any]] = []
    for yaml_file in sorted(presets_dir.glob("*.yaml"), key=lambda p: p.name.lower()):
        try:
            text = yaml_file.read_text(encoding="utf-8")
            parsed = yaml.safe_load(text) or {}
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        backend = parsed.get("backend") if isinstance(parsed.get("backend"), dict) else {}
        inp = parsed.get("input") if isinstance(parsed.get("input"), dict) else {}
        cloud = parsed.get("cloud_mask") if isinstance(parsed.get("cloud_mask"), dict) else {}
        presets.append(
            {
                "id": yaml_file.stem,
                "filename": yaml_file.name,
                "path": str(yaml_file.resolve()),
                "name": str(parsed.get("name", yaml_file.stem)),
                "description": str(parsed.get("description", "")),
                "task": str(parsed.get("task", "")),
                "sensor": parsed.get("sensor"),
                "backend_type": backend.get("type"),
                "formula": backend.get("formula"),
                "temporal_inputs": inp.get("temporal_inputs", 1),
                "cloud_mask_enabled": bool(cloud.get("enabled", False)),
                "yaml_text": text,
            }
        )
    return presets


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXPLICIT_MIME:
        return _EXPLICIT_MIME[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class OrthoWeaveUIServer(ThreadingHTTPServer):
    """Thread-safe local HTTP server hosting REST API and built SPA static assets."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        static_dir: Optional[Path] = None,
        presets_dir: Optional[Path] = None,
        session_token: Optional[str] = None,
    ) -> None:
        self.static_dir = (
            Path(static_dir).resolve()
            if static_dir is not None
            else (Path(__file__).resolve().parent / "static").resolve()
        )
        self.presets_dir = (
            Path(presets_dir).resolve()
            if presets_dir is not None
            else _default_presets_dir()
        )
        self.session_token = session_token or secrets.token_urlsafe(32)
        self.job_manager = JobManager()
        self._closed_once = False
        super().__init__(server_address, _OrthoWeaveRequestHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def shutdown_gracefully(self) -> None:
        if self._closed_once:
            return
        self._closed_once = True
        try:
            self.job_manager.shutdown()
        finally:
            try:
                self.shutdown()
            except Exception:
                pass
            try:
                self.server_close()
            except Exception:
                pass


class _OrthoWeaveRequestHandler(BaseHTTPRequestHandler):
    server: OrthoWeaveUIServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _add_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_bytes(
        self,
        body: bytes,
        status: int = 200,
        content_type: str = "application/octet-stream",
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._add_security_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        payload: Any,
        status: int = 200,
        *,
        no_store: bool = False,
    ) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Cache-Control": "no-store"} if no_store else None
        self._send_bytes(
            data,
            status=status,
            content_type="application/json; charset=utf-8",
            extra_headers=headers,
        )

    def _drain_request_body(self) -> None:
        """Consume small unread POST bodies so Windows Winsock avoids TCP RST on 4xx responses."""
        raw_len = self.headers.get("Content-Length")
        if not raw_len or not raw_len.strip():
            return
        try:
            length = int(raw_len)
        except ValueError:
            return
        if 0 < length <= MAX_JSON_BODY_BYTES:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message, "status": status}, status=status, no_store=True)

    def _check_local_host_and_origin(self) -> bool:
        host = self.headers.get("Host", "")
        if not _is_loopback_host(host):
            self._drain_request_body()
            self._send_error_json(HTTPStatus.FORBIDDEN, f"Forbidden Host header: {host!r}")
            return False
        origin = self.headers.get("Origin")
        if not _is_loopback_origin(origin):
            self._drain_request_body()
            self._send_error_json(HTTPStatus.FORBIDDEN, f"Forbidden Origin header: {origin!r}")
            return False
        return True

    def _check_post_token(self) -> bool:
        provided = self.headers.get(TOKEN_HEADER, "")
        if not provided or not secrets.compare_digest(provided, self.server.session_token):
            self._drain_request_body()
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                f"Missing or invalid {TOKEN_HEADER} header.",
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or not raw_len.strip():
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise ValueError(f"Request body exceeds limit ({MAX_JSON_BODY_BYTES} bytes).")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        if route.startswith("/api/"):
            if not self._check_local_host_and_origin():
                return
            self._handle_api_get(route, parse_qs(parsed.query, keep_blank_values=False))
            return
        self._serve_static(route)

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        if not self._check_local_host_and_origin():
            return
        if not self._check_post_token():
            return
        if not route.startswith("/api/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown POST endpoint.")
            return
        self._handle_api_post(route)

    def _handle_api_get(self, route: str, query: dict[str, list[str]]) -> None:
        if route == "/api/bootstrap":
            has_static = (self.server.static_dir / "index.html").is_file()
            self._send_json(
                {
                    "version": __version__,
                    "token": self.server.session_token,
                    "proj_network_enabled": bool(pyproj.network.is_network_enabled()),
                    "cwd": str(Path.cwd().resolve()),
                    "has_static_build": has_static,
                },
                no_store=True,
            )
            return

        if route == "/api/doctor":
            report = run_doctor()
            self._send_json(report.model_dump(mode="json"), no_store=True)
            return

        if route == "/api/profiles":
            profiles = [p.model_dump(mode="json") for p in list_sensor_profiles()]
            self._send_json({"profiles": profiles})
            return

        if route == "/api/presets":
            presets = _load_presets(self.server.presets_dir)
            self._send_json({"presets": presets}, no_store=True)
            return

        if route == "/api/fs/list":
            req_path = query.get("path", [None])[0]
            mode = query.get("mode", ["all"])[0] or "all"
            exts_raw = query.get("exts", [None])[0]
            exts = [s.strip() for s in exts_raw.split(",") if s.strip()] if exts_raw else None
            try:
                listing = list_directory(req_path, mode=mode, exts=exts)
            except (FileNotFoundError, NotADirectoryError) as exc:
                self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                return
            except (PermissionError, ValueError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(listing, no_store=True)
            return

        if route == "/api/jobs":
            kind_filter = query.get("kind", [None])[0]
            if kind_filter not in (None, "run", "eval"):
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid job kind: {kind_filter!r}")
                return
            self._send_json(
                {"jobs": self.server.job_manager.list_jobs(kind=kind_filter)},  # type: ignore[arg-type]
                no_store=True,
            )
            return

        m_qa = _JOB_QA_REPORT_RE.match(route)
        if m_qa:
            if not self._check_post_token():
                return
            job_id = m_qa.group(1)
            html_text = self.server.job_manager.get_qa_report_html(job_id)
            if html_text is None:
                self._send_error_json(
                    HTTPStatus.NOT_FOUND,
                    f"QA report not available for eval job: {job_id}",
                )
                return
            self._send_bytes(
                html_text.encode("utf-8"),
                status=200,
                content_type="text/html; charset=utf-8",
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        m_logs = _JOB_LOGS_RE.match(route)
        if m_logs:
            job_id = m_logs.group(1)
            raw_off = query.get("offset", ["0"])[0]
            try:
                offset = max(0, int(raw_off))
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid offset: {raw_off!r}")
                return
            payload = self.server.job_manager.get_logs(job_id, offset=offset)
            if payload is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Job not found: {job_id}")
                return
            self._send_json(payload, no_store=True)
            return

        m_detail = _JOB_DETAIL_RE.match(route)
        if m_detail:
            job_id = m_detail.group(1)
            job = self.server.job_manager.get_job(job_id)
            if job is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Job not found: {job_id}")
                return
            self._send_json({"job": job}, no_store=True)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")

    def _handle_api_post(self, route: str) -> None:
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        if route == "/api/inspect":
            t1_raw = body.get("t1")
            t2_raw = body.get("t2")
            if not t1_raw or not str(t1_raw).strip():
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 't1'.")
                return
            t1_path = Path(str(t1_raw).strip()).expanduser().resolve()
            if not t1_path.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, f"T1 raster not found: {t1_path}")
                return
            t2_path: Optional[Path] = None
            if t2_raw and str(t2_raw).strip():
                t2_path = Path(str(t2_raw).strip()).expanduser().resolve()
                if not t2_path.is_file():
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"T2 raster not found: {t2_path}")
                    return
            try:
                report = inspect_rasters(t1_path, t2_path)
            except (RasterioIOError, ValueError, OSError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(report.model_dump(mode="json"), no_store=True)
            return

        if route == "/api/jobs/run":
            t1_raw = body.get("t1")
            out_raw = body.get("out_dir")
            if not t1_raw or not str(t1_raw).strip():
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 't1'.")
                return
            if not out_raw or not str(out_raw).strip():
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 'out_dir'.")
                return
            try:
                job = self.server.job_manager.start_run_job(
                    model_yaml_path=body.get("model_yaml_path"),
                    model_yaml_text=body.get("model_yaml_text"),
                    t1=str(t1_raw),
                    t2=body.get("t2"),
                    mask1=body.get("mask1"),
                    mask2=body.get("mask2"),
                    out_dir=str(out_raw),
                )
            except FileNotFoundError as exc:
                self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                return
            except (ValidationError, ValueError, OSError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json({"job_id": job["job_id"], "job": job}, status=200, no_store=True)
            return

        if route == "/api/preview/render":
            job_id = body.get("job_id")
            result_dir = body.get("result_dir")
            t1_raw = body.get("t1")
            t2_raw = body.get("t2")
            prob_raw = body.get("prob_map")
            gpkg_raw = body.get("gpkg")
            max_size_raw = body.get("max_size", 1024)
            try:
                max_size = int(max_size_raw)
            except (TypeError, ValueError):
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid max_size: {max_size_raw!r}")
                return

            try:
                if job_id and str(job_id).strip():
                    job = self.server.job_manager.get_job(str(job_id).strip())
                    if job is None:
                        self._send_error_json(HTTPStatus.NOT_FOUND, f"Job not found: {job_id}")
                        return
                    if job.get("kind") != "run":
                        self._send_error_json(
                            HTTPStatus.BAD_REQUEST,
                            f"Job '{job_id}' is not a run job.",
                        )
                        return
                    arts = job.get("artifacts") or {}
                    t1_raw = t1_raw or job.get("t1")
                    t2_raw = t2_raw or job.get("t2")
                    prob_raw = prob_raw or arts.get("prob_map")
                    gpkg_raw = gpkg_raw or arts.get("result_gpkg")
                elif result_dir and str(result_dir).strip():
                    resolved = resolve_result_dir(str(result_dir).strip())
                    t1_raw = t1_raw or (str(resolved["t1"]) if resolved["t1"] else None)
                    t2_raw = t2_raw or (str(resolved["t2"]) if resolved["t2"] else None)
                    prob_raw = prob_raw or (str(resolved["prob_map"]) if resolved["prob_map"] else None)
                    gpkg_raw = gpkg_raw or (str(resolved["gpkg"]) if resolved["gpkg"] else None)

                payload = render_preview(
                    t1_path=t1_raw,
                    t2_path=t2_raw,
                    prob_map_path=prob_raw,
                    gpkg_path=gpkg_raw,
                    max_size=max_size,
                )
            except FileNotFoundError as exc:
                self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                return
            except (RasterioIOError, ValueError, OSError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json(payload, status=200, no_store=True)
            return

        if route == "/api/jobs/eval":
            pred_raw = body.get("pred")
            gt_raw = body.get("gt")
            t1_raw = body.get("t1")
            out_raw = body.get("out_dir")
            for field_name, val in (
                ("pred", pred_raw),
                ("gt", gt_raw),
                ("t1", t1_raw),
                ("out_dir", out_raw),
            ):
                if not val or not str(val).strip():
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        f"Missing required field '{field_name}'.",
                    )
                    return
            try:
                job = self.server.job_manager.start_eval_job(
                    pred=str(pred_raw),
                    gt=str(gt_raw),
                    t1=str(t1_raw),
                    t2=body.get("t2"),
                    out_dir=str(out_raw),
                    top_k=int(body.get("top_k", 6)),
                    iou_threshold=float(body.get("iou_threshold", 0.5)),
                )
            except FileNotFoundError as exc:
                self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
                return
            except (ValidationError, ValueError, OSError, TypeError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._send_json({"job_id": job["job_id"], "job": job}, status=200, no_store=True)
            return

        m_cancel = _JOB_CANCEL_RE.match(route)
        if m_cancel:
            job_id = m_cancel.group(1)
            job = self.server.job_manager.cancel_job(job_id)
            if job is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Job not found: {job_id}")
                return
            self._send_json({"job": job}, no_store=True)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")

    def _serve_static(self, route: str) -> None:
        static_root = self.server.static_dir
        index_file = static_root / "index.html"
        if not index_file.is_file():
            self._send_bytes(
                _FALLBACK_HTML.encode("utf-8"),
                status=200,
                content_type="text/html; charset=utf-8",
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        rel = route.lstrip("/")
        if not rel or rel == "/":
            target = index_file
        else:
            candidate = (static_root / rel).resolve()
            if not candidate.is_relative_to(static_root):
                self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path.")
                return
            if candidate.is_file():
                target = candidate
            elif Path(rel).suffix:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Asset not found: {route}")
                return
            else:
                # SPA fallback for extension-less client routes.
                target = index_file

        mime = _guess_mime(target)
        data = target.read_bytes()
        cache = (
            "no-store"
            if target.name == "index.html"
            else "public, max-age=3600"
        )
        self._send_bytes(data, status=200, content_type=mime, extra_headers={"Cache-Control": cache})


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    auto_port: bool = False,
    static_dir: Optional[Path] = None,
    presets_dir: Optional[Path] = None,
    session_token: Optional[str] = None,
) -> OrthoWeaveUIServer:
    """Create and bind an OrthoWeaveUIServer instance, optionally probing free ports."""
    if not auto_port or port == 0:
        return OrthoWeaveUIServer(
            (host, port),
            static_dir=static_dir,
            presets_dir=presets_dir,
            session_token=session_token,
        )

    last_err: Optional[OSError] = None
    for candidate in range(port, port + 21):
        try:
            return OrthoWeaveUIServer(
                (host, candidate),
                static_dir=static_dir,
                presets_dir=presets_dir,
                session_token=session_token,
            )
        except OSError as exc:
            last_err = exc
    try:
        return OrthoWeaveUIServer(
            (host, 0),
            static_dir=static_dir,
            presets_dir=presets_dir,
            session_token=session_token,
        )
    except OSError as exc:
        raise last_err or exc
