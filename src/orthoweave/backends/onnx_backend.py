"""Offline ONNX Runtime inference backend supporting single and bi-temporal models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime as ort

from orthoweave.backends.base import BaseBackend, TileBatch
from orthoweave.io.exporter import compute_sha256
from orthoweave.schemas.model_spec import ModelSpec


def _resolve_local_path(raw_path: str, base_dir: Optional[Path]) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if base_dir is not None:
        rel_to_base = (base_dir / candidate).resolve()
        if rel_to_base.exists():
            return rel_to_base
    return candidate.resolve()


def _select_providers(spec: ModelSpec) -> list[str]:
    available = list(ort.get_available_providers())
    if spec.backend.providers:
        chosen = [p for p in spec.backend.providers if p in available]
        if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in chosen:
            chosen.append("CPUExecutionProvider")
        if chosen:
            return chosen

    device = spec.backend.device
    preferred: list[str] = []
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        preferred.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available:
        preferred.append("CPUExecutionProvider")
    return preferred or available


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32, copy=False)


def _softmax_channel(x: np.ndarray, class_idx: int) -> np.ndarray:
    """Compute numerically stable softmax along axis=1 for (B, C, H, W)."""
    if class_idx < 0 or class_idx >= x.shape[1]:
        raise ValueError(
            f"foreground_class ({class_idx}) out of bounds for output channels ({x.shape[1]})"
        )
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_vals = np.exp(np.clip(shifted, -60.0, 60.0))
    denom = np.sum(exp_vals, axis=1, keepdims=True)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    return (exp_vals[:, class_idx, :, :] / safe_denom[:, 0, :, :]).astype(
        np.float32, copy=False
    )


class ONNXBackend(BaseBackend):
    """Offline ONNX Runtime backend supporting NCHW/NHWC, dual_input/concat, and activations."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        base_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(spec)
        if not spec.backend.weights_path:
            raise ValueError("ONNXBackend requires backend.weights_path")

        weights_path = _resolve_local_path(spec.backend.weights_path, base_dir)
        if not weights_path.exists():
            raise FileNotFoundError(f"ONNX weights not found: {weights_path}")

        self.weights_path = weights_path
        self.weights_sha256 = compute_sha256(weights_path)
        self.layout = spec.backend.input_layout

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        providers = _select_providers(spec)
        self._session = ort.InferenceSession(
            str(weights_path),
            sess_options=sess_opts,
            providers=providers,
        )
        session_providers = self._session.get_providers()
        self.active_provider = (
            str(session_providers[0]) if session_providers else "CPUExecutionProvider"
        )

        model_inputs = list(self._session.get_inputs())
        if not model_inputs:
            raise ValueError(f"ONNX model has no inputs: {weights_path}")
        self._input_names = (
            list(spec.backend.input_names)
            if spec.backend.input_names
            else [inp.name for inp in model_inputs]
        )

        model_outputs = list(self._session.get_outputs())
        if not model_outputs:
            raise ValueError(f"ONNX model has no outputs: {weights_path}")
        self._output_name = spec.backend.output_name or model_outputs[0].name

        # Resolve temporal input mode.
        self._temporal_inputs = int(spec.input.temporal_inputs)
        if self._temporal_inputs == 1:
            if len(self._input_names) < 1:
                raise ValueError("Single-temporal ONNX model must have at least 1 input.")
            self._temporal_mode = "single"
        else:
            configured = spec.backend.temporal_mode
            if configured == "auto":
                self._temporal_mode = "dual_input" if len(self._input_names) >= 2 else "concat"
            else:
                self._temporal_mode = configured
            if self._temporal_mode == "dual_input" and len(self._input_names) < 2:
                raise ValueError(
                    f"temporal_mode='dual_input' requires >= 2 ONNX inputs, got {len(self._input_names)}"
                )
            if self._temporal_mode == "concat" and len(self._input_names) < 1:
                raise ValueError("temporal_mode='concat' requires at least 1 ONNX input.")

    def _to_layout(self, arr_nchw: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(arr_nchw, dtype=np.float32)
        if self.layout == "NHWC":
            return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
        return arr

    def _normalize_output_nchw(
        self,
        raw: np.ndarray,
        expected_h: int,
        expected_w: int,
    ) -> np.ndarray:
        out = np.asarray(raw, dtype=np.float32)
        if out.ndim == 3:
            return out[:, np.newaxis, :, :]
        if out.ndim == 4:
            if self.layout == "NHWC":
                return np.transpose(out, (0, 3, 1, 2))
            # Handle models returning NHWC even when input is NCHW.
            if (
                out.shape[2] != expected_h
                and out.shape[3] != expected_w
                and out.shape[1] == expected_h
                and out.shape[2] == expected_w
            ):
                return np.transpose(out, (0, 3, 1, 2))
            return out
        raise ValueError(f"Unexpected ONNX output rank {out.ndim} (shape={out.shape})")

    def predict_batch(self, batch: TileBatch) -> np.ndarray:
        b, _, h, w = batch.t1.shape
        x1 = self._to_layout(batch.t1)

        if self._temporal_mode == "single":
            feed = {self._input_names[0]: x1}
        elif self._temporal_mode == "dual_input":
            if batch.t2 is None:
                raise ValueError("Bi-temporal ONNX dual_input model requires T2 batch.")
            x2 = self._to_layout(batch.t2)
            feed = {
                self._input_names[0]: x1,
                self._input_names[1]: x2,
            }
        else:  # concat
            if batch.t2 is None:
                raise ValueError("Bi-temporal ONNX concat model requires T2 batch.")
            x2 = self._to_layout(batch.t2)
            concat_axis = -1 if self.layout == "NHWC" else 1
            feed = {self._input_names[0]: np.concatenate([x1, x2], axis=concat_axis)}

        raw_out = self._session.run([self._output_name], feed)[0]
        nchw = self._normalize_output_nchw(raw_out, h, w)
        if nchw.shape[0] != b or nchw.shape[2] != h or nchw.shape[3] != w:
            raise ValueError(
                f"ONNX output spatial/batch shape {nchw.shape} does not match input ({b}, C, {h}, {w})"
            )

        act = self.spec.backend.output_activation
        c_out = nchw.shape[1]
        fg_cls = self.spec.backend.foreground_class

        if act == "auto":
            act = "softmax" if c_out >= 2 else "none"

        if act == "sigmoid":
            ch = fg_cls if c_out > 1 else 0
            if ch >= c_out:
                raise ValueError(
                    f"foreground_class ({ch}) out of bounds for output channels ({c_out})"
                )
            return _sigmoid(nchw[:, ch, :, :])
        if act == "softmax":
            if c_out == 1:
                return _sigmoid(nchw[:, 0, :, :])
            return _softmax_channel(nchw, fg_cls)
        if act == "none":
            ch = fg_cls if c_out > 1 else 0
            if ch >= c_out:
                raise ValueError(
                    f"foreground_class ({ch}) out of bounds for output channels ({c_out})"
                )
            return nchw[:, ch, :, :]

        raise ValueError(f"Unsupported output_activation '{act}'")

    def get_runtime_metadata(self) -> dict[str, Any]:
        return {
            "model_weights_sha256": self.weights_sha256,
            "execution_provider": self.active_provider,
        }

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]
