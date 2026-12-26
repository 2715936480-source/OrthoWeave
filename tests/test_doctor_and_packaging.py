"""Acceptance tests for `orthoweave doctor`, offline bundle builder, and CI workflow."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from typer.testing import CliRunner

from orthoweave import __version__
from orthoweave.cli import app
from orthoweave.schemas.doctor import DoctorReport

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_offline_bundle.py"
CI_YAML = REPO_ROOT / ".github" / "workflows" / "ci.yml"

runner = CliRunner()


def test_cli_doctor_text_and_json() -> None:
    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.glob("orthoweave_doctor_*")}

    res_text = runner.invoke(app, ["doctor"])
    assert res_text.exit_code == 0, res_text.output
    assert "[HEALTHY]" in res_text.stdout
    assert "PROJ Net Enabled : False" in res_text.stdout
    assert "Smoke Test       : PASS" in res_text.stdout

    res_json = runner.invoke(app, ["doctor", "--json"])
    assert res_json.exit_code == 0, res_json.output
    report = DoctorReport.model_validate_json(res_json.stdout)
    assert report.engine_version == __version__
    assert report.healthy is True
    assert report.proj_network_enabled is False
    assert report.smoke_test_passed is True
    assert report.smoke_test_temp_cleaned is True
    assert "rasterio" in report.libraries
    assert "onnxruntime" in report.libraries
    assert "CPUExecutionProvider" in report.libraries["onnxruntime"]["available_providers"]

    after = {p.name for p in tmp_root.glob("orthoweave_doctor_*")}
    assert after == before


def test_build_offline_bundle_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "offline_bundle"
    proc = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--out", str(out_dir), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    assert (out_dir / "wheels").is_dir()
    assert (out_dir / "SHA256SUMS.txt").is_file()
    assert (out_dir / "OFFLINE_INSTALL.md").is_file()
    assert (out_dir / "run_doctor.bat").is_file()

    install_bat_path = out_dir / "install_offline.bat"
    assert install_bat_path.is_file()
    raw_bytes = install_bat_path.read_bytes()
    # Must be strictly pure ASCII to avoid Windows GBK/UTF-8 mojibake.
    install_text = raw_bytes.decode("ascii")
    assert "--no-index" in install_text
    assert "--pre" not in install_text
    assert "--find-links=wheels" in install_text
    assert "orthoweave" in install_text
    assert "doctor" in install_text

    doc_text = (out_dir / "OFFLINE_INSTALL.md").read_text(encoding="utf-8")
    assert "--no-index" in doc_text
    assert "SHA256SUMS.txt" in doc_text
    assert "start_ui.bat" in doc_text

    start_ui_path = out_dir / "start_ui.bat"
    assert start_ui_path.is_file()
    start_ui_text = start_ui_path.read_bytes().decode("ascii")
    assert "install_offline.bat" in start_ui_text
    assert 'orthoweave.exe" ui' in start_ui_text

    sums_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    expected_sha = hashlib.sha256(start_ui_path.read_bytes()).hexdigest()
    assert f"{expected_sha}  start_ui.bat" in sums_text

    pyt_path = out_dir / "OrthoWeave.pyt"
    assert pyt_path.is_file()
    expected_pyt_sha = hashlib.sha256(pyt_path.read_bytes()).hexdigest()
    assert f"{expected_pyt_sha}  OrthoWeave.pyt" in sums_text
    assert "OrthoWeave.pyt" in doc_text

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "ui/static/*" in pyproject_text
    assert "ui/static/**/*" in pyproject_text


def test_github_ci_workflow_valid() -> None:
    assert CI_YAML.is_file()
    data = yaml.safe_load(CI_YAML.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert "jobs" in data and "test" in data["jobs"]

    job = data["jobs"]["test"]
    matrix = job["strategy"]["matrix"]
    assert "windows-latest" in matrix["os"]
    assert "ubuntu-latest" in matrix["os"]
    assert "3.11" in [str(v) for v in matrix["python-version"]]
    assert "3.12" in [str(v) for v in matrix["python-version"]]

    runs = "\n".join(str(step.get("run", "")) for step in job["steps"])
    for expected in (
        "pytest",
        "orthoweave --version",
        "orthoweave doctor",
        "orthoweave profiles",
        "orthoweave bench",
    ):
        assert expected in runs, f"Missing '{expected}' in CI workflow"
