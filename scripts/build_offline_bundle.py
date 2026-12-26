"""Build a self-contained Windows offline installation bundle for OrthoWeave."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

INSTALL_BAT = """@echo off
setlocal EnableExtensions

echo [OrthoWeave] Offline Installation (Windows x64)
echo ------------------------------------------------

set "PY_CMD=python"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ not found in PATH.
        exit /b 1
    )
    set "PY_CMD=py -3"
)

%PY_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer is required.
    exit /b 1
)

if not exist "wheels" (
    echo [ERROR] Missing wheels directory next to install_offline.bat.
    exit /b 1
)

if not exist ".venv\\Scripts\\python.exe" (
    echo [1/3] Creating local virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        exit /b 1
    )
) else (
    echo [1/3] Reusing existing .venv...
)

echo [2/3] Installing orthoweave offline from local wheels...
".venv\\Scripts\\python.exe" -m pip install --no-index --find-links=wheels orthoweave
if errorlevel 1 (
    echo [ERROR] Offline pip install failed.
    exit /b 1
)

echo [3/3] Running orthoweave doctor self-check...
".venv\\Scripts\\orthoweave.exe" doctor
if errorlevel 1 (
    echo [ERROR] orthoweave doctor reported environment issues.
    exit /b 1
)

echo ------------------------------------------------
echo [OK] OrthoWeave offline installation completed.
echo Run CLI via: .\\.venv\\Scripts\\orthoweave.exe --help
endlocal
"""

RUN_DOCTOR_BAT = """@echo off
setlocal
if not exist ".venv\\Scripts\\orthoweave.exe" (
    echo [ERROR] .venv not found. Run install_offline.bat first.
    exit /b 1
)
".venv\\Scripts\\orthoweave.exe" doctor %*
endlocal
"""

START_UI_BAT = """@echo off
setlocal
if not exist ".venv\\Scripts\\orthoweave.exe" (
    echo [ERROR] OrthoWeave is not installed yet.
    echo Please double-click install_offline.bat first to set up .venv offline.
    pause
    exit /b 1
)
echo [OrthoWeave] Starting Offline Local Workbench...
".venv\\Scripts\\orthoweave.exe" ui %*
endlocal
"""

OFFLINE_INSTALL_MD = """# OrthoWeave Windows 离线内网安装指南

本目录为 **OrthoWeave (`{version}`)** Windows x64 断网内网自包含安装包，包含本体及全部运行时预编译 Wheel，安装与运行全程 **100% 离线**。

## 目录结构

- `wheels/`：`orthoweave` 与全部运行时依赖（`rasterio`, `pyproj`, `shapely`, `pyogrio`, `onnxruntime`, `pillow`, `pydantic`, `typer`, `numpy`, `pyyaml` 及传递依赖）的预编译 `.whl` 文件。
- `SHA256SUMS.txt`：所有 `.whl` 文件的 SHA-256 校验哈希。
- `install_offline.bat`：一键离线安装脚本（检查 Python 3.10+ → 创建 `.venv` → 强制 `--no-index --find-links=wheels` 安装 → 自动运行 `orthoweave doctor`）。
- `start_ui.bat`：一键启动本地离线图形工作台（`orthoweave ui`）并自动打开系统浏览器。
- `run_doctor.bat`：随时运行离线环境与微缩端到端自检。
- `OrthoWeave.pyt`：ArcMap 10.x / ArcGIS Pro 双兼容工具箱（零依赖冲突，自动识别同级 `.venv\\Scripts\\orthoweave.exe`）。

## 安装步骤（目标断网机）

1. 确保目标机已安装 **Python 3.10~3.12（64 位）** 且加入系统 `PATH`。
2. （可选）校验压缩包或 Wheel 完整性：
   ```powershell
   Get-FileHash wheels\\*.whl -Algorithm SHA256
   ```
   与 `SHA256SUMS.txt` 逐项比对。
3. 双击或在 PowerShell/CMD 中执行：
   ```cmd
   install_offline.bat
   ```
4. 安装完成后，可直接双击 **`start_ui.bat`** 启动本地离线图形工作台，或使用以下命令调用 CLI：
   ```cmd
   .\\.venv\\Scripts\\orthoweave.exe --version
   .\\.venv\\Scripts\\orthoweave.exe doctor
   .\\.venv\\Scripts\\orthoweave.exe profiles
   .\\.venv\\Scripts\\orthoweave.exe ui
   ```
5. **ArcGIS 桌面端零配置挂载**：
   - 在 **ArcMap 10.x** 的 Catalog / ArcToolbox 中右键「Add Toolbox...」，或在 **ArcGIS Pro** 的 Catalog Pane 中右键「Toolboxes → Add Toolbox」；
   - 直接选中本离线包根目录下的 **`OrthoWeave.pyt`** 即可零配置自动发现同级 `.venv\\Scripts\\orthoweave.exe`；
   - 工具箱内含 `01 Environment Doctor` / `02 Inspect Imagery` / `03 Run Inference & Weaving` / `04 Evaluate QA Report` / `05 Launch Offline Workbench` 共 5 个地理处理工具，全程离线运行。

## 常见排障

- **找不到 Python / 版本过低**：确认运行 `python --version` 为 `3.10`~`3.12`（64 位），避免误命中 ArcGIS 自带的 Python 2.7。
- **PROJ / GDAL 路径冲突（常见于同时装有 ArcGIS 或 Conda 的机器）**：如 `doctor` 提示坐标系读取异常，可在当前终端临时清空环境变量后重试：
  ```cmd
  set PROJ_LIB=
  set PROJ_DATA=
  set GDAL_DATA=
  run_doctor.bat
  ```
- **需要 GPU 或自定义后端**：本离线包默认附带 `CPUExecutionProvider`，保证任意 Windows x64 机器开箱即用。
"""


def _read_package_version() -> str:
    init_file = REPO_ROOT / "src" / "orthoweave" / "__init__.py"
    try:
        text = init_file.read_text(encoding="utf-8")
        match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
        if match:
            return match.group(1)
    except OSError:
        pass
    return "0.1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _write_crlf(path: Path, text: str) -> None:
    normalized = text.replace("\r\n", "\n").replace("\n", "\r\n")
    path.write_bytes(normalized.encode("ascii"))


def build_bundle(
    *,
    out_dir: Path,
    python_exe: str,
    wheel_dir: Path | None = None,
    no_download: bool = False,
    make_zip: bool = False,
    dry_run: bool = False,
) -> tuple[int, float, Path | None]:
    out_dir = out_dir.resolve()
    wheels_out = out_dir / "wheels"
    wheels_out.mkdir(parents=True, exist_ok=True)

    if not dry_run:
        cmd = [
            python_exe,
            "-m",
            "pip",
            "wheel",
            "--wheel-dir",
            str(wheels_out),
        ]
        if no_download:
            cmd.append("--no-index")
        if wheel_dir is not None:
            cmd.extend(["--find-links", str(wheel_dir.resolve())])
        cmd.append(str(REPO_ROOT))
        print(f"[bundle] Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"pip wheel failed with exit code {proc.returncode}")

    _write_crlf(out_dir / "install_offline.bat", INSTALL_BAT)
    _write_crlf(out_dir / "run_doctor.bat", RUN_DOCTOR_BAT)
    _write_crlf(out_dir / "start_ui.bat", START_UI_BAT)

    pyt_src = REPO_ROOT / "integrations" / "arcgis" / "OrthoWeave.pyt"
    extra_files = ["install_offline.bat", "run_doctor.bat", "start_ui.bat"]
    if pyt_src.is_file():
        shutil.copy2(pyt_src, out_dir / "OrthoWeave.pyt")
        extra_files.append("OrthoWeave.pyt")

    (out_dir / "OFFLINE_INSTALL.md").write_text(
        OFFLINE_INSTALL_MD.format(version=_read_package_version()),
        encoding="utf-8",
    )

    whl_files = sorted(wheels_out.glob("*.whl"), key=lambda p: p.name.lower())
    sums_lines: list[str] = []
    total_bytes = 0
    for whl in whl_files:
        total_bytes += whl.stat().st_size
        sums_lines.append(f"{_sha256_file(whl)}  wheels/{whl.name}")

    for name in extra_files:
        script_path = out_dir / name
        total_bytes += script_path.stat().st_size
        sums_lines.append(f"{_sha256_file(script_path)}  {name}")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    for name in ("OFFLINE_INSTALL.md", "SHA256SUMS.txt"):
        total_bytes += (out_dir / name).stat().st_size

    zip_path: Path | None = None
    if make_zip:
        zip_path = out_dir.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(out_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=f"{out_dir.name}/{item.relative_to(out_dir).as_posix()}")

    total_mb = total_bytes / (1024.0 * 1024.0)
    print(f"[bundle] Output dir : {out_dir}")
    print(f"[bundle] Wheel count: {len(whl_files)}")
    print(f"[bundle] Bundle size: {total_mb:.2f} MB")
    if zip_path is not None:
        print(f"[bundle] Zip archive: {zip_path} ({zip_path.stat().st_size / (1024.0 * 1024.0):.2f} MB)")
    return len(whl_files), total_mb, zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a self-contained Windows offline wheel bundle for OrthoWeave."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "dist" / "orthoweave-offline-win64",
        help="Target output directory.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter to invoke `pip wheel` with.",
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        default=None,
        help="Optional local wheel cache directory passed to --find-links.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Pass --no-index to pip wheel (offline build from local cache).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Also archive the bundle directory into a .zip file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate script/doc generation without invoking pip wheel.",
    )
    args = parser.parse_args(argv)

    if args.out.exists() and not args.dry_run:
        shutil.rmtree(args.out)

    build_bundle(
        out_dir=args.out,
        python_exe=args.python,
        wheel_dir=args.wheel_dir,
        no_download=args.no_download,
        make_zip=args.zip,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
