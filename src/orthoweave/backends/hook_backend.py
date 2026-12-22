"""Pluggable local Python hook backend (<path.py>:<symbol>)."""

from __future__ import annotations

import importlib.util
import inspect
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np

from orthoweave.backends.base import BaseBackend, TileBatch
from orthoweave.io.exporter import compute_sha256
from orthoweave.schemas.model_spec import ModelSpec


def _parse_entrypoint(entrypoint: str) -> tuple[str, str]:
    if ":" not in entrypoint:
        raise ValueError(
            f"Invalid python_hook entrypoint '{entrypoint}'. Expected '<path.py>:<symbol>'."
        )
    # Use rsplit so Windows drive letters (e.g. C:\path\adapter.py:predict) stay intact.
    path_part, symbol_part = entrypoint.rsplit(":", 1)
    path_part = path_part.strip()
    symbol_part = symbol_part.strip()
    if not path_part or not symbol_part:
        raise ValueError(
            f"Invalid python_hook entrypoint '{entrypoint}'. Both path and symbol are required."
        )
    return path_part, symbol_part


def _resolve_script_path(raw_path: str, base_dir: Optional[Path]) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if base_dir is not None:
        rel = (base_dir / candidate).resolve()
        if rel.exists():
            return rel
    return candidate.resolve()


def _accepts_two_args(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    return has_varargs or len(positional) >= 2


def _accepts_one_arg(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    return has_varargs or len(positional) >= 1


class PythonHookBackend(BaseBackend):
    """Loads a local Python function or class adapter directly into the streaming pipeline."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        base_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(spec)
        if not spec.backend.entrypoint:
            raise ValueError("PythonHookBackend requires backend.entrypoint")

        raw_path, symbol_name = _parse_entrypoint(spec.backend.entrypoint)
        script_path = _resolve_script_path(raw_path, base_dir)
        if not script_path.exists():
            raise FileNotFoundError(f"Python hook script not found: {script_path}")

        self.script_path = script_path
        self.symbol_name = symbol_name
        self.script_sha256 = compute_sha256(script_path)

        module_name = f"_orthoweave_hook_{uuid.uuid4().hex[:12]}"
        mod_spec = importlib.util.spec_from_file_location(module_name, script_path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not create module spec for hook: {script_path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)

        if not hasattr(module, symbol_name):
            raise AttributeError(
                f"Symbol '{symbol_name}' not found in hook script: {script_path}"
            )
        target = getattr(module, symbol_name)

        self._delegate_backend: Optional[BaseBackend] = None
        self._delegate_fn: Optional[Callable[[TileBatch], np.ndarray]] = None

        if inspect.isclass(target):
            if issubclass(target, BaseBackend):
                self._delegate_backend = target(spec)
            else:
                instance = target(spec) if _accepts_one_arg(target.__init__) else target()
                if hasattr(instance, "predict_batch"):
                    fn = instance.predict_batch
                elif callable(instance):
                    fn = instance
                else:
                    raise TypeError(
                        f"Hook class '{symbol_name}' must implement predict_batch() or __call__()."
                    )
                self._delegate_fn = fn
        elif callable(target):
            if _accepts_two_args(target):
                self._delegate_fn = lambda batch: target(batch, spec)
            else:
                self._delegate_fn = target
        else:
            raise TypeError(
                f"Hook symbol '{symbol_name}' must be a callable or class, got {type(target).__name__}"
            )

    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        if self._delegate_backend is not None:
            return self._delegate_backend.predict_batch(batch)
        assert self._delegate_fn is not None
        return self._delegate_fn(batch)

    def get_runtime_metadata(self) -> dict[str, Any]:
        return {
            "model_weights_sha256": self.script_sha256,
            "execution_provider": "PythonHook",
        }

    def close(self) -> None:
        if self._delegate_backend is not None:
            self._delegate_backend.close()
