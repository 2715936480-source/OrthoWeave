"""Stdlib subprocess job scheduler with incremental logs and graceful cancellation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

from orthoweave.schemas.model_spec import ModelSpec

JobStatus = Literal["running", "succeeded", "failed", "canceled"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _creation_flags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


@dataclass
class JobRecord:
    """In-memory state for a single background `orthoweave run` subprocess."""

    job_id: str
    status: JobStatus
    created_at: str
    started_at: str
    start_monotonic: float
    model_yaml_path: str
    t1: str
    t2: Optional[str]
    mask1: Optional[str]
    mask2: Optional[str]
    out_dir: str
    command: list[str]
    finished_at: Optional[str] = None
    end_monotonic: Optional[float] = None
    exit_code: Optional[int] = None
    logs: list[str] = field(default_factory=list)
    manifest: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    _cancel_requested: bool = False
    _proc: Optional[subprocess.Popen[str]] = None
    _thread: Optional[threading.Thread] = None
    _temp_dir: Optional[Path] = None

    def elapsed_sec(self) -> float:
        end = self.end_monotonic if self.end_monotonic is not None else time.monotonic()
        return round(max(0.0, end - self.start_monotonic), 2)

    def artifacts(self) -> dict[str, str]:
        out = Path(self.out_dir)
        found: dict[str, str] = {}
        for key, filename in (
            ("prob_map", "prob_map.tif"),
            ("result_gpkg", "result.gpkg"),
            ("run_manifest", "run_manifest.json"),
        ):
            p = out / filename
            if p.is_file():
                found[key] = str(p)
        return found

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": self.elapsed_sec(),
            "exit_code": self.exit_code,
            "model_yaml_path": self.model_yaml_path,
            "t1": self.t1,
            "t2": self.t2,
            "mask1": self.mask1,
            "mask2": self.mask2,
            "out_dir": self.out_dir,
            "command": list(self.command),
            "log_count": len(self.logs),
            "artifacts": self.artifacts(),
            "manifest": self.manifest,
            "error": self.error,
        }


class JobManager:
    """Thread-safe manager for background CLI inference subprocesses."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._temp_dirs: list[Path] = []

    def _validate_existing_file(self, raw_path: str, label: str) -> Path:
        if not raw_path or not str(raw_path).strip():
            raise ValueError(f"Missing required path for {label}.")
        p = Path(str(raw_path).strip()).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
        return p

    def _prepare_model_yaml(
        self,
        model_yaml_path: Optional[str],
        model_yaml_text: Optional[str],
    ) -> tuple[Path, Optional[Path]]:
        if model_yaml_text is not None and model_yaml_text.strip():
            try:
                parsed = yaml.safe_load(model_yaml_text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML syntax: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Model YAML must be a mapping, got {type(parsed).__name__}."
                )
            # Pre-validate contract before spawning subprocess for immediate UI feedback.
            ModelSpec.model_validate(parsed)

            tmp_dir = Path(tempfile.mkdtemp(prefix="orthoweave_ui_job_"))
            tmp_yaml = tmp_dir / "model.yaml"
            tmp_yaml.write_text(model_yaml_text, encoding="utf-8")
            with self._lock:
                self._temp_dirs.append(tmp_dir)
            return tmp_yaml, tmp_dir

        if model_yaml_path is not None and model_yaml_path.strip():
            resolved = self._validate_existing_file(model_yaml_path, "model YAML")
            return resolved, None

        raise ValueError("Provide either 'model_yaml_path' or non-empty 'model_yaml_text'.")

    def start_run_job(
        self,
        *,
        model_yaml_path: Optional[str] = None,
        model_yaml_text: Optional[str] = None,
        t1: str,
        t2: Optional[str] = None,
        mask1: Optional[str] = None,
        mask2: Optional[str] = None,
        out_dir: str,
    ) -> dict[str, Any]:
        """Validate inputs and spawn a detached `orthoweave.cli run` subprocess."""
        t1_path = self._validate_existing_file(t1, "T1 raster")
        t2_path = self._validate_existing_file(t2, "T2 raster") if t2 and t2.strip() else None
        m1_path = (
            self._validate_existing_file(mask1, "T1 cloud mask")
            if mask1 and mask1.strip()
            else None
        )
        m2_path = (
            self._validate_existing_file(mask2, "T2 cloud mask")
            if mask2 and mask2.strip()
            else None
        )
        if not out_dir or not str(out_dir).strip():
            raise ValueError("Missing required 'out_dir'.")
        out_path = Path(str(out_dir).strip()).expanduser().resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        model_path, temp_dir = self._prepare_model_yaml(model_yaml_path, model_yaml_text)

        cmd = [
            sys.executable,
            "-m",
            "orthoweave.cli",
            "run",
            "--model",
            str(model_path),
            "--t1",
            str(t1_path),
            "--out",
            str(out_path),
        ]
        if t2_path is not None:
            cmd.extend(["--t2", str(t2_path)])
        if m1_path is not None:
            cmd.extend(["--mask1", str(m1_path)])
        if m2_path is not None:
            cmd.extend(["--mask2", str(m2_path)])

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["NO_COLOR"] = "1"

        job_id = uuid.uuid4().hex[:12]
        now_iso = _utc_now_iso()
        job = JobRecord(
            job_id=job_id,
            status="running",
            created_at=now_iso,
            started_at=now_iso,
            start_monotonic=time.monotonic(),
            model_yaml_path=str(model_path),
            t1=str(t1_path),
            t2=str(t2_path) if t2_path is not None else None,
            mask1=str(m1_path) if m1_path is not None else None,
            mask2=str(m2_path) if m2_path is not None else None,
            out_dir=str(out_path),
            command=cmd,
            logs=[f"[ui] Job {job_id} started: {' '.join(cmd)}"],
            _temp_dir=temp_dir,
        )

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=_creation_flags(),
        )
        job._proc = proc

        reader = threading.Thread(
            target=self._watch_job,
            args=(job,),
            name=f"orthoweave-job-{job_id}",
            daemon=True,
        )
        job._thread = reader

        with self._lock:
            self._jobs[job_id] = job
            summary = job.to_summary_dict()

        reader.start()
        return summary

    def _watch_job(self, job: JobRecord) -> None:
        proc = job._proc
        try:
            assert proc is not None
            if proc.stdout is not None:
                for line in proc.stdout:
                    cleaned = line.rstrip("\r\n")
                    with self._lock:
                        job.logs.append(cleaned)
                proc.stdout.close()

            rc = proc.wait()
            manifest_data: Optional[dict[str, Any]] = None
            manifest_path = Path(job.out_dir) / "run_manifest.json"
            if rc == 0 and manifest_path.is_file():
                try:
                    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    with self._lock:
                        job.logs.append(f"[ui] Warning: failed to parse run_manifest.json: {exc}")

            with self._lock:
                job.exit_code = int(rc)
                job.finished_at = _utc_now_iso()
                job.end_monotonic = time.monotonic()
                if job._cancel_requested:
                    job.status = "canceled"
                    job.logs.append(f"[ui] Job {job.job_id} canceled (exit_code={rc}).")
                elif rc == 0:
                    job.status = "succeeded"
                    job.manifest = manifest_data
                    job.logs.append(f"[ui] Job {job.job_id} completed successfully.")
                else:
                    job.status = "failed"
                    job.error = f"Process exited with code {rc}"
                    job.logs.append(f"[ui] Job {job.job_id} failed (exit_code={rc}).")
        except Exception as exc:
            with self._lock:
                job.finished_at = _utc_now_iso()
                job.end_monotonic = time.monotonic()
                if job._cancel_requested:
                    job.status = "canceled"
                else:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                job.logs.append(f"[ui] Supervisor error: {type(exc).__name__}: {exc}")

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(
                self._jobs.values(),
                key=lambda j: j.created_at,
                reverse=True,
            )
            return [j.to_summary_dict() for j in items]

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.to_summary_dict()

    def get_logs(self, job_id: str, offset: int = 0) -> Optional[dict[str, Any]]:
        safe_offset = max(0, int(offset))
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            total = len(job.logs)
            sliced = job.logs[safe_offset:] if safe_offset < total else []
            return {
                "job_id": job.job_id,
                "status": job.status,
                "exit_code": job.exit_code,
                "elapsed_sec": job.elapsed_sec(),
                "offset": safe_offset,
                "next_offset": total,
                "total_lines": total,
                "lines": sliced,
                "artifacts": job.artifacts(),
                "manifest": job.manifest,
                "error": job.error,
            }

    def cancel_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status != "running" or job._proc is None:
                return job.to_summary_dict()
            job._cancel_requested = True
            proc = job._proc
            job.logs.append(f"[ui] Cancellation requested for job {job_id}...")

        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception as exc:
            with self._lock:
                job.logs.append(f"[ui] Terminate error: {exc}")

        with self._lock:
            job.status = "canceled"
            if job.exit_code is None:
                job.exit_code = proc.returncode
            if job.finished_at is None:
                job.finished_at = _utc_now_iso()
            if job.end_monotonic is None:
                job.end_monotonic = time.monotonic()
            return job.to_summary_dict()

    def shutdown(self) -> None:
        """Terminate running jobs and remove temporary job YAML directories."""
        with self._lock:
            running_ids = [
                jid for jid, j in self._jobs.items() if j.status == "running"
            ]
            threads = [j._thread for j in self._jobs.values() if j._thread is not None]
            temp_dirs = list(self._temp_dirs)
            self._temp_dirs.clear()

        for jid in running_ids:
            self.cancel_job(jid)

        for th in threads:
            if th.is_alive():
                th.join(timeout=2.0)

        for td in temp_dirs:
            try:
                if td.exists():
                    shutil.rmtree(td, ignore_errors=True)
            except OSError:
                pass
