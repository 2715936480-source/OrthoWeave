"""BYOM inference backend interfaces, spectral baseline, ONNX, and Python hook."""

from orthoweave.backends.base import BaseBackend, CallableBackend, TileBatch
from orthoweave.backends.hook_backend import PythonHookBackend
from orthoweave.backends.onnx_backend import ONNXBackend
from orthoweave.backends.registry import create_backend
from orthoweave.backends.spectral import SpectralIndexBackend

__all__ = [
    "BaseBackend",
    "CallableBackend",
    "ONNXBackend",
    "PythonHookBackend",
    "SpectralIndexBackend",
    "TileBatch",
    "create_backend",
]
