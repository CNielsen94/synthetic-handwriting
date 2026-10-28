"""Shaped text rendering: harfbuzz picks and positions the glyphs, freetype draws them.

Both come as pip wheels, so Arabic joining, Indic conjuncts and Thai marks work
without a system libraqm.
"""
import math
from functools import lru_cache

import freetype
import numpy as np
import uharfbuzz as hb


@lru_cache(maxsize=None)
def _hb_face(path):
    with open(path, "rb") as fh:
        return hb.Face(fh.read())


@lru_cache(maxsize=None)
def _ft_face(path):
    return freetype.Face(path)


@lru_cache(maxsize=4096)
def get_font(path, size):
    return ShapedFont(path, size)


class ShapedFont:
    def __init__(self, path, size):
        self.path, self.size = path, size
        face = _hb_face(path)
        self.hb = hb.Font(face)                 # default scale: font units
        self.scale = size / face.upem
        ft = _ft_face(path)
        self.ascent = ft.ascender * self.scale
        self.descent = -ft.descender * self.scale

    def shape(self, text):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()          # script and direction; RTL comes out in visual order
        hb.shape(self.hb, buf, {})
        return buf.glyph_infos, buf.glyph_positions

    def advance(self, text):
        _, pos = self.shape(text)
        return sum(p.x_advance for p in pos) * self.scale

    def render(self, text):
        """Returns (mask float32 0..1, origin_x, baseline_y): the pen starts at
        origin_x on row baseline_y of the mask."""
        infos, pos = self.shape(text)
        pad = int(self.size * 0.6)               # room for marks above/below and overhangs
        width = int(sum(p.x_advance for p in pos) * self.scale) + 2 * pad
        baseline = pad + math.ceil(self.ascent)
        height = baseline + math.ceil(self.descent) + pad
        canvas = np.zeros((height, width), np.uint8)
        ft = _ft_face(self.path)
        ft.set_char_size(int(self.size * 64))
        pen = float(pad)
        for info, p in zip(infos, pos):
            ft.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            bm = ft.glyph.bitmap
            if bm.rows and bm.width:
                g = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width]
                x0 = int(round(pen + p.x_offset * self.scale)) + ft.glyph.bitmap_left
                y0 = int(round(baseline - p.y_offset * self.scale)) - ft.glyph.bitmap_top
                # clip to canvas
                gx0, gy0 = max(0, -x0), max(0, -y0)
                x1, y1 = min(width, x0 + bm.width), min(height, y0 + bm.rows)
                if x1 > max(x0, 0) and y1 > max(y0, 0):
                    region = canvas[max(y0, 0):y1, max(x0, 0):x1]
                    np.maximum(region, g[gy0:gy0 + (y1 - max(y0, 0)), gx0:gx0 + (x1 - max(x0, 0))], out=region)
            pen += p.x_advance * self.scale
        return canvas.astype(np.float32) / 255, pad, baseline

    def extent(self, text):
        """(height above baseline, depth below baseline) of the ink of text."""
        mask, _, baseline = self.render(text)
        rows = np.nonzero(mask.max(axis=1) > 0.3)[0]
        if not len(rows):
            return self.size * 0.5, 0.0
        return float(baseline - rows[0]), float(rows[-1] - baseline)
