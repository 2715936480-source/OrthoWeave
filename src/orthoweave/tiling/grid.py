"""Sliding-window tile grid generator for streaming inference."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class TilePosition:
    """Single tile coordinates and edge flags within the aligned working grid."""

    tile_index: int
    row_off: int
    col_off: int
    tile_size: int
    valid_h: int
    valid_w: int
    is_top: bool
    is_bottom: bool
    is_left: bool
    is_right: bool


def _compute_axis_offsets(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]

    offsets: list[int] = []
    pos = 0
    while pos + tile_size < length:
        offsets.append(pos)
        pos += stride
    last = length - tile_size
    if not offsets or offsets[-1] != last:
        offsets.append(last)
    return offsets


class TileGrid:
    """Deterministic sliding-window tile grid covering (height, width)."""

    def __init__(
        self,
        height: int,
        width: int,
        tile_size: int,
        overlap: int,
        batch_size: int = 1,
    ) -> None:
        if height < 1 or width < 1:
            raise ValueError(f"Raster dimensions must be positive, got {height}x{width}")
        if tile_size < 1:
            raise ValueError("tile_size must be >= 1")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size})")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self.height = int(height)
        self.width = int(width)
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.stride = self.tile_size - self.overlap
        self.batch_size = int(batch_size)

        self.row_offsets = _compute_axis_offsets(self.height, self.tile_size, self.stride)
        self.col_offsets = _compute_axis_offsets(self.width, self.tile_size, self.stride)

    @property
    def total_tiles(self) -> int:
        return len(self.row_offsets) * len(self.col_offsets)

    def iter_tiles(self) -> Iterator[TilePosition]:
        idx = 0
        last_r = len(self.row_offsets) - 1
        last_c = len(self.col_offsets) - 1
        for r_i, row_off in enumerate(self.row_offsets):
            valid_h = min(self.tile_size, self.height - row_off)
            is_top = r_i == 0
            is_bottom = r_i == last_r
            for c_i, col_off in enumerate(self.col_offsets):
                valid_w = min(self.tile_size, self.width - col_off)
                yield TilePosition(
                    tile_index=idx,
                    row_off=row_off,
                    col_off=col_off,
                    tile_size=self.tile_size,
                    valid_h=valid_h,
                    valid_w=valid_w,
                    is_top=is_top,
                    is_bottom=is_bottom,
                    is_left=(c_i == 0),
                    is_right=(c_i == last_c),
                )
                idx += 1

    def iter_batches(self) -> Iterator[list[TilePosition]]:
        batch: list[TilePosition] = []
        for tile in self.iter_tiles():
            batch.append(tile)
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
