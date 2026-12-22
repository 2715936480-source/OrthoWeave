"""Offline Pillow-based RGB error chip renderer (zero Matplotlib, zero network)."""

from __future__ import annotations

import base64
import io
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import Affine
from shapely.geometry.base import BaseGeometry

from orthoweave.io.aligner import AlignedRasterView

_GT_COLOR = (0, 230, 80)
_PRED_COLOR = (240, 45, 45)
_NODATA_RGB = (24, 24, 24)
_BG_HEADER = (20, 27, 38)
_TEXT_COLOR = (240, 244, 248)


def percentile_stretch_rgb(
    arr_chw: np.ndarray,
    valid_2d: np.ndarray,
    low_p: float = 2.0,
    high_p: float = 98.0,
) -> np.ndarray:
    """Convert a (C, H, W) float32 array to uint8 RGB using percentile stretch."""
    c, h, w = arr_chw.shape
    if c >= 3:
        rgb_src = arr_chw[:3]
    elif c == 1:
        rgb_src = np.repeat(arr_chw[:1], 3, axis=0)
    else:
        rgb_src = np.stack([arr_chw[0], arr_chw[1], arr_chw[0]], axis=0)

    out = np.empty((h, w, 3), dtype=np.uint8)
    has_valid = bool(np.any(valid_2d))
    for ch in range(3):
        plane = np.asarray(rgb_src[ch], dtype=np.float32)
        if not has_valid:
            out[:, :, ch] = _NODATA_RGB[ch]
            continue
        vals = plane[valid_2d]
        lo = float(np.percentile(vals, low_p))
        hi = float(np.percentile(vals, high_p))
        if hi <= lo:
            stretched = np.where(vals > 0.0, 128.0, 0.0)
            canvas = np.full((h, w), _NODATA_RGB[ch], dtype=np.uint8)
            canvas[valid_2d] = np.clip(stretched, 0.0, 255.0).astype(np.uint8)
            out[:, :, ch] = canvas
        else:
            scaled = (np.clip(plane, lo, hi) - lo) / (hi - lo) * 255.0
            canvas = np.full((h, w), _NODATA_RGB[ch], dtype=np.uint8)
            canvas[valid_2d] = np.clip(scaled[valid_2d], 0.0, 255.0).astype(np.uint8)
            out[:, :, ch] = canvas
    return out


def _world_to_panel_coords(
    coords: list[tuple[float, float]],
    inv_tf: Affine,
    col_off: int,
    row_off: int,
    scale_x: float,
    scale_y: float,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for wx, wy in coords:
        col, row = inv_tf @ (float(wx), float(wy))
        px = (col - col_off) * scale_x
        py = (row - row_off) * scale_y
        pts.append((px, py))
    return pts


def _draw_geometries(
    draw: ImageDraw.ImageDraw,
    geoms: list[BaseGeometry],
    inv_tf: Affine,
    col_off: int,
    row_off: int,
    scale_x: float,
    scale_y: float,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    def _draw_one(g: BaseGeometry) -> None:
        if g.is_empty:
            return
        gtype = g.geom_type
        if gtype == "Polygon":
            ext = _world_to_panel_coords(
                list(g.exterior.coords), inv_tf, col_off, row_off, scale_x, scale_y
            )
            if len(ext) >= 2:
                draw.line(ext, fill=color, width=width)
            for ring in g.interiors:
                pts = _world_to_panel_coords(
                    list(ring.coords), inv_tf, col_off, row_off, scale_x, scale_y
                )
                if len(pts) >= 2:
                    draw.line(pts, fill=color, width=width)
        elif gtype in ("MultiPolygon", "GeometryCollection"):
            for part in g.geoms:
                _draw_one(part)

    for geom in geoms:
        _draw_one(geom)


def _compute_chip_window(
    view: AlignedRasterView,
    patch_geom: BaseGeometry,
    min_side: int = 64,
    margin_ratio: float = 0.5,
) -> tuple[int, int, int, int]:
    """Compute a padded square-ish pixel window (col_off, row_off, width, height)."""
    inv_tf = ~view.transform
    minx, miny, maxx, maxy = patch_geom.bounds
    corners = [
        inv_tf @ (minx, miny),
        inv_tf @ (maxx, miny),
        inv_tf @ (maxx, maxy),
        inv_tf @ (minx, maxy),
    ]
    cols = [c[0] for c in corners]
    rows = [c[1] for c in corners]
    c_min, c_max = min(cols), max(cols)
    r_min, r_max = min(rows), max(rows)
    cx = 0.5 * (c_min + c_max)
    cy = 0.5 * (r_min + r_max)
    bw = max(1.0, c_max - c_min)
    bh = max(1.0, r_max - r_min)
    side = max(float(min_side), max(bw, bh) * (1.0 + 2.0 * margin_ratio))
    side_i = int(math.ceil(side))
    win_w = min(view.width, max(1, side_i))
    win_h = min(view.height, max(1, side_i))

    col_off = int(math.floor(cx - win_w / 2.0))
    row_off = int(math.floor(cy - win_h / 2.0))
    col_off = max(0, min(view.width - win_w, col_off))
    row_off = max(0, min(view.height - win_h, row_off))
    return col_off, row_off, win_w, win_h


def _make_panel(
    arr_chw: np.ndarray,
    valid_2d: np.ndarray,
    label: str,
    gt_geoms: list[BaseGeometry],
    pred_geoms: list[BaseGeometry],
    inv_tf: Affine,
    col_off: int,
    row_off: int,
    win_w: int,
    win_h: int,
    chip_px: int,
    font: ImageFont.ImageFont,
) -> Image.Image:
    rgb = percentile_stretch_rgb(arr_chw, valid_2d)
    img = Image.fromarray(rgb, mode="RGB")
    if win_w != chip_px or win_h != chip_px:
        img = img.resize((chip_px, chip_px), resample=Image.Resampling.NEAREST)

    scale_x = chip_px / float(win_w)
    scale_y = chip_px / float(win_h)
    draw = ImageDraw.Draw(img)
    _draw_geometries(draw, gt_geoms, inv_tf, col_off, row_off, scale_x, scale_y, _GT_COLOR, width=2)
    _draw_geometries(draw, pred_geoms, inv_tf, col_off, row_off, scale_x, scale_y, _PRED_COLOR, width=2)

    # Small corner tag inside each panel.
    draw.rectangle([4, 4, 34, 20], fill=(15, 20, 30))
    draw.text((8, 6), label, fill=_TEXT_COLOR, font=font)
    return img


def render_error_chip(
    view: AlignedRasterView,
    patch_geom_ref: BaseGeometry,
    gt_geoms_ref: list[BaseGeometry],
    pred_geoms_ref: list[BaseGeometry],
    *,
    error_type: str,
    rank: int,
    area_m2: float,
    centroid_lon: float,
    centroid_lat: float,
    chip_px: int = 256,
    band_count: Optional[int] = None,
) -> str:
    """Render a Base64-encoded PNG comparison chip with GT (green) & Pred (red) overlays."""
    col_off, row_off, win_w, win_h = _compute_chip_window(view, patch_geom_ref)
    tile_side = max(win_w, win_h)
    src_bands = band_count if band_count is not None else 3
    n_read = min(3, max(1, src_bands))
    band_indices = list(range(1, n_read + 1))

    t1_arr, t2_arr, valid_full, _, _ = view.read_tile(
        col_off=col_off,
        row_off=row_off,
        tile_size=tile_side,
        band_indices=band_indices,
        pad_mode="constant",
        nodata_policy="mask_any",
    )
    t1_crop = t1_arr[:, :win_h, :win_w]
    valid_crop = valid_full[:win_h, :win_w]
    inv_tf = ~view.transform
    font = ImageFont.load_default()

    panel1 = _make_panel(
        t1_crop,
        valid_crop,
        "T1",
        gt_geoms_ref,
        pred_geoms_ref,
        inv_tf,
        col_off,
        row_off,
        win_w,
        win_h,
        chip_px,
        font,
    )

    header_h = 26
    gap = 4
    if t2_arr is not None:
        t2_crop = t2_arr[:, :win_h, :win_w]
        panel2 = _make_panel(
            t2_crop,
            valid_crop,
            "T2",
            gt_geoms_ref,
            pred_geoms_ref,
            inv_tf,
            col_off,
            row_off,
            win_w,
            win_h,
            chip_px,
            font,
        )
        canvas = Image.new("RGB", (chip_px * 2 + gap, chip_px + header_h), _BG_HEADER)
        canvas.paste(panel1, (0, header_h))
        canvas.paste(panel2, (chip_px + gap, header_h))
    else:
        canvas = Image.new("RGB", (chip_px, chip_px + header_h), _BG_HEADER)
        canvas.paste(panel1, (0, header_h))

    draw = ImageDraw.Draw(canvas)
    title = f"{error_type} #{rank} | {area_m2:,.0f} m^2 | ({centroid_lon:.5f}, {centroid_lat:.5f})"
    draw.text((8, 7), title, fill=_TEXT_COLOR, font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
