"""Safe local filesystem browsing helpers for the offline OrthoWeave workbench."""

from __future__ import annotations

import ctypes
import os
import string
from pathlib import Path
from typing import Any, Optional

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".tif", ".tiff", ".yaml", ".yml", ".gpkg", ".onnx", ".py"}
)


def list_drives() -> list[str]:
    """Return available drive roots on Windows, or ['/'] on POSIX systems."""
    if os.name != "nt":
        return ["/"]

    drives: list[str] = []
    try:
        bitmask = int(ctypes.windll.kernel32.GetLogicalDrives())
        for idx, letter in enumerate(string.ascii_uppercase):
            if bitmask & (1 << idx):
                root = f"{letter}:\\"
                if os.path.exists(root):
                    drives.append(root)
    except Exception:
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if os.path.exists(root):
                drives.append(root)
    return drives


def _build_shortcuts() -> list[dict[str, str]]:
    shortcuts: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, path: Path) -> None:
        try:
            resolved = path.resolve()
            key = str(resolved).lower()
            if resolved.is_dir() and key not in seen:
                seen.add(key)
                shortcuts.append({"label": label, "path": str(resolved)})
        except OSError:
            pass

    cwd = Path.cwd()
    _add("Workspace", cwd)
    _add("Examples", cwd / "configs" / "examples")
    # Also check repo root relative to this module if invoked from elsewhere.
    repo_examples = Path(__file__).resolve().parents[3] / "configs" / "examples"
    _add("Built-in Examples", repo_examples)
    _add("Home", Path.home())
    return shortcuts


def _normalize_exts(exts: Optional[list[str]]) -> frozenset[str]:
    if not exts:
        return ALLOWED_EXTENSIONS
    cleaned: set[str] = set()
    for raw in exts:
        s = raw.strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = f".{s}"
        if s in ALLOWED_EXTENSIONS:
            cleaned.add(s)
    # Never widen beyond the strict allowlist.
    return frozenset(cleaned)


def list_directory(
    path: Optional[str] = None,
    *,
    mode: str = "all",
    exts: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Safely browse local directories and allowlisted geospatial/model files."""
    if mode not in ("all", "dirs"):
        raise ValueError(f"Unsupported browse mode '{mode}'. Expected 'all' or 'dirs'.")

    drives = list_drives()
    shortcuts = _build_shortcuts()
    allowed_exts = _normalize_exts(exts)

    if path is None or not str(path).strip():
        target = Path.cwd().resolve()
    else:
        target = Path(str(path).strip()).expanduser().resolve()

    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {target}")
    if not target.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {target}")

    parent = target.parent
    is_root = parent == target
    parent_path = None if is_root else str(parent)

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    try:
        with os.scandir(target) as it:
            for entry in it:
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    if is_dir:
                        stat = entry.stat(follow_symlinks=False)
                        dirs.append(
                            {
                                "name": entry.name,
                                "path": entry.path,
                                "is_dir": True,
                                "size_bytes": None,
                                "ext": None,
                                "modified_ts": stat.st_mtime,
                            }
                        )
                    elif mode == "all":
                        ext = Path(entry.name).suffix.lower()
                        if ext not in allowed_exts:
                            continue
                        stat = entry.stat(follow_symlinks=False)
                        files.append(
                            {
                                "name": entry.name,
                                "path": entry.path,
                                "is_dir": False,
                                "size_bytes": int(stat.st_size),
                                "ext": ext,
                                "modified_ts": stat.st_mtime,
                            }
                        )
                except (PermissionError, OSError):
                    continue
    except PermissionError as exc:
        raise PermissionError(f"Permission denied: {target}") from exc

    dirs.sort(key=lambda x: str(x["name"]).lower())
    files.sort(key=lambda x: str(x["name"]).lower())

    return {
        "current_path": str(target),
        "parent_path": parent_path,
        "is_root": is_root,
        "drives": drives,
        "shortcuts": shortcuts,
        "allowed_extensions": sorted(allowed_exts),
        "entries": dirs + files,
    }
