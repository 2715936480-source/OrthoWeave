"""2D blend weight kernels for seamless sliding-window weaving."""

from __future__ import annotations

import numpy as np

_EPS = 1e-5


def _hann_1d_taper(length: int, overlap: int) -> np.ndarray:
    """Build a 1D cosine-tapered Hann (Tukey) window over pixel centers."""
    if overlap <= 0:
        return np.ones(length, dtype=np.float32)

    taper = min(overlap, length // 2)
    idx = np.arange(length, dtype=np.float64) + 0.5
    if 2 * overlap >= length:
        w = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(length)))
        return np.maximum(w, _EPS).astype(np.float32)

    w = np.ones(length, dtype=np.float64)
    ramp_idx = np.arange(taper, dtype=np.float64) + 0.5
    ramp_in = 0.5 * (1.0 - np.cos(np.pi * ramp_idx / float(taper)))
    ramp_out = 0.5 * (1.0 + np.cos(np.pi * ramp_idx / float(taper)))
    w[:taper] = ramp_in
    w[length - taper :] = ramp_out
    return np.maximum(w, _EPS).astype(np.float32)


def build_blend_kernel(
    tile_size: int,
    overlap: int,
    blend_mode: str,
    *,
    is_top: bool = False,
    is_bottom: bool = False,
    is_left: bool = False,
    is_right: bool = False,
) -> np.ndarray:
    """Construct a (tile_size, tile_size) float32 weight kernel."""
    if tile_size < 1:
        raise ValueError("tile_size must be >= 1")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size})")

    mode = blend_mode.strip().lower()
    if mode == "average":
        return np.ones((tile_size, tile_size), dtype=np.float32)

    if mode == "gaussian":
        center = (tile_size - 1) / 2.0
        sigma = max(tile_size / 4.0, 1.0)
        coords = np.arange(tile_size, dtype=np.float64) - center
        g1d = np.exp(-0.5 * (coords / sigma) ** 2)
        kernel = np.outer(g1d, g1d)
        return np.maximum(kernel, _EPS).astype(np.float32)

    if mode == "hann":
        wy = _hann_1d_taper(tile_size, overlap)
        wx = _hann_1d_taper(tile_size, overlap)
        taper = min(overlap, tile_size // 2) if overlap > 0 else 0
        if taper > 0:
            if is_top:
                wy[:taper] = 1.0
            if is_bottom:
                wy[tile_size - taper :] = 1.0
            if is_left:
                wx[:taper] = 1.0
            if is_right:
                wx[tile_size - taper :] = 1.0
        kernel = np.outer(wy, wx)
        return np.maximum(kernel, _EPS).astype(np.float32)

    if mode in ("center_crop", "crop_core"):
        margin = overlap // 2
        kernel = np.zeros((tile_size, tile_size), dtype=np.float32)
        r0 = 0 if is_top else margin
        r1 = tile_size if is_bottom else tile_size - margin
        c0 = 0 if is_left else margin
        c1 = tile_size if is_right else tile_size - margin
        kernel[r0:r1, c0:c1] = 1.0
        return kernel

    raise ValueError(
        f"Unsupported blend_mode '{blend_mode}'. Expected one of: hann, gaussian, center_crop, crop_core, average."
    )
