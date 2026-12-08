"""Spatial planning: output size, regions (whole frame / SBS eyes / AR ROIs) and tiles.

Coordinate spaces
-----------------
* source:        pixels of the decoded input frame (W x H)
* model input:   a region after ``input_downscale`` (what Relay-VSR sees)
* output:        the final frame (out_w x out_h) = source * s, s = out_w / W

Every region maps a source rectangle to an output rectangle.  Tiles are cut in model-input
space (aligned to the Wan stride, as in the plugin) and mapped to region-output space; the GPU
worker resizes each tile result straight to its output size, so only final-size pixels leave
the GPU.  Overlapping tiles are blended with linear ramps.
"""

import math
from dataclasses import dataclass, field

import numpy as np


def even(value):
    return max(2, int(round(value / 2.0)) * 2)


def output_size(src_w, src_h, output_width, downscale, scale):
    """Final frame size. ``output_width`` 0 = native (source / downscale * model scale)."""
    width = even(output_width) if output_width else even(src_w / downscale * scale)
    height = even(width * src_h / src_w)
    return width, height


def size_for_height(src_w, src_h, target_h, scale):
    """(input_downscale, output_width) that give a final height of ``target_h``.

    The model output is exactly the target when the source is large enough
    (downscale = source height x model scale / target); a target above the model's native
    output keeps downscale 1 and the last step resizes up."""
    downscale = min(16.0, max(1.0, src_h * scale / target_h))
    return round(downscale, 4), even(target_h * src_w / src_h)


@dataclass
class Tile:
    index: int
    x0: int  # model-input coords
    x1: int
    y0: int
    y1: int
    ox0: int  # region-output coords
    ox1: int
    oy0: int
    oy1: int
    fade: tuple = (0, 0, 0, 0)  # left, right, top, bottom ramp lengths in output px

    @property
    def out_w(self):
        return self.ox1 - self.ox0

    @property
    def out_h(self):
        return self.oy1 - self.oy0

    def alpha(self):
        ax = _ramp(self.out_w, self.fade[0], self.fade[1])
        ay = _ramp(self.out_h, self.fade[2], self.fade[3])
        return (ay[:, None] * ax[None, :])[..., None]


@dataclass
class Region:
    name: str
    x0: int  # source coords
    y0: int
    x1: int
    y1: int
    ox0: int  # output coords
    oy0: int
    ox1: int
    oy1: int
    in_w: int  # model-input size
    in_h: int
    tiles: list = field(default_factory=list)

    @property
    def out_w(self):
        return self.ox1 - self.ox0

    @property
    def out_h(self):
        return self.oy1 - self.oy0

    def to_dict(self):
        return {
            "name": self.name,
            "src": [self.x0, self.y0, self.x1, self.y1],
            "out": [self.ox0, self.oy0, self.ox1, self.oy1],
            "model_input": [self.in_w, self.in_h],
            "tiles": len(self.tiles),
        }


def _ramp(length, fade_in, fade_out):
    alpha = np.ones(length, dtype=np.float32)
    if fade_in > 0:
        count = min(int(fade_in), length)
        alpha[:count] = (np.arange(count, dtype=np.float32) + 0.5) / count
    if fade_out > 0:
        count = min(int(fade_out), length)
        alpha[length - count:] = np.minimum(
            alpha[length - count:], (np.arange(count, dtype=np.float32)[::-1] + 0.5) / count
        )
    return alpha


def axis_tiles(size, count, overlap, stride):
    """Plugin's tiling: ``count`` equal, stride-aligned segments covering [0, size)."""
    if count <= 1 or size < stride * 2:
        return [(0, size)]
    count = min(count, size // stride)
    if count <= 1:
        return [(0, size)]
    tile = math.ceil((size + (count - 1) * overlap) / count)
    tile = min(size, math.ceil(tile / stride) * stride)
    tiles = []
    for index in range(count):
        if index == count - 1:
            start = size - tile
        else:
            start = round(index * (size - tile) / (count - 1))
            start -= start % stride
            start = min(max(start, 0), size - tile)
        if tiles and start <= tiles[-1][0]:
            continue
        tiles.append((start, start + tile))
    if tiles[-1][1] < size:
        tiles[-1] = (size - tile, size)
    return tiles


def tile_extent(size, count, overlap, stride):
    tiles = axis_tiles(size, count, overlap, stride)
    return max(end - start for start, end in tiles), len(tiles)


def auto_grid(in_w, in_h, max_tile_pixels, overlap, stride, max_tiles=256):
    """Fewest tiles whose model-input area fits ``max_tile_pixels``; ties prefer square tiles."""
    if in_w * in_h <= max_tile_pixels:
        return 1, 1
    best = None
    for total in range(2, max_tiles + 1):
        for cols in range(1, total + 1):
            if total % cols:
                continue
            rows = total // cols
            tw, ncols = tile_extent(in_w, cols, overlap, stride)
            th, nrows = tile_extent(in_h, rows, overlap, stride)
            if ncols != cols or nrows != rows:
                continue
            if tw * th <= max_tile_pixels:
                squareness = max(tw, th) / max(1, min(tw, th))
                if best is None or squareness < best[0]:
                    best = (squareness, cols, rows)
        if best is not None:
            return best[1], best[2]
    raise ValueError(
        f"Region {in_w}x{in_h} needs more than {max_tiles} tiles for the available VRAM; "
        "increase input_downscale or select a GPU with more memory"
    )


def plan_tiles(region, cols, rows, overlap, stride):
    xs = axis_tiles(region.in_w, cols, overlap, stride)
    ys = axis_tiles(region.in_h, rows, overlap, stride)
    sx = region.out_w / region.in_w
    sy = region.out_h / region.in_h
    oxs = [(round(a * sx), round(b * sx)) for a, b in xs]
    oys = [(round(a * sy), round(b * sy)) for a, b in ys]
    oxs[-1] = (oxs[-1][0], region.out_w)
    oys[-1] = (oys[-1][0], region.out_h)
    tiles = []
    for row, (y0, y1) in enumerate(ys):
        for col, (x0, x1) in enumerate(xs):
            ox0, ox1 = oxs[col]
            oy0, oy1 = oys[row]
            fade = (
                oxs[col - 1][1] - ox0 if col > 0 else 0,
                ox1 - oxs[col + 1][0] if col + 1 < len(xs) else 0,
                oys[row - 1][1] - oy0 if row > 0 else 0,
                oy1 - oys[row + 1][0] if row + 1 < len(ys) else 0,
            )
            tiles.append(Tile(len(tiles), x0, x1, y0, y1, ox0, ox1, oy0, oy1, tuple(max(0, f) for f in fade)))
    region.tiles = tiles
    return region


def make_region(name, rect, src_w, src_h, out_w, out_h, downscale, stride):
    x0, y0, x1, y1 = (int(v) for v in rect)
    sx, sy = out_w / src_w, out_h / src_h
    ox0, oy0 = round(x0 * sx), round(y0 * sy)
    ox1 = out_w if x1 >= src_w else round(x1 * sx)
    oy1 = out_h if y1 >= src_h else round(y1 * sy)
    in_w = max(stride, int(round((x1 - x0) / downscale)))
    in_h = max(stride, int(round((y1 - y0) / downscale)))
    return Region(name, x0, y0, x1, y1, ox0, oy0, ox1, oy1, in_w, in_h)


def base_regions(mode, src_w, src_h):
    """Source rectangles before ROI detection."""
    if mode == "2d":
        return [("full", (0, 0, src_w, src_h))]
    half = src_w // 2
    return [("left", (0, 0, half, src_h)), ("right", (half, 0, src_w, src_h))]


def plan_regions(rects, src_w, src_h, out_w, out_h, downscale, stride, overlap, grid, max_tile_pixels):
    """rects: [(name, (x0,y0,x1,y1))]; grid: (cols, rows) with 0 meaning auto."""
    regions = []
    for name, rect in rects:
        region = make_region(name, rect, src_w, src_h, out_w, out_h, downscale, stride)
        cols, rows = grid
        if not cols or not rows:
            auto_cols, auto_rows = auto_grid(region.in_w, region.in_h, max_tile_pixels, overlap, stride)
            cols, rows = cols or auto_cols, rows or auto_rows
        regions.append(plan_tiles(region, cols, rows, overlap, stride))
    return regions


def compose_region(tile_frames, region):
    """Blend one frame's tile outputs (HWC uint8) into the region's output (HWC uint8)."""
    if len(region.tiles) == 1:
        return tile_frames[0]
    pixels = np.zeros((region.out_h, region.out_w, 3), dtype=np.float32)
    weights = np.zeros((region.out_h, region.out_w, 1), dtype=np.float32)
    for tile, frame in zip(region.tiles, tile_frames):
        alpha = tile.alpha()
        area = (slice(tile.oy0, tile.oy1), slice(tile.ox0, tile.ox1))
        pixels[area] += frame.astype(np.float32) * alpha
        weights[area] += alpha
    return np.clip(pixels / np.maximum(weights, 1e-6) + 0.5, 0, 255).astype(np.uint8)
