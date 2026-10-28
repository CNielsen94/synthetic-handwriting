"""Centre-line strokes of shaped glyphs, for the simulated pen to redraw.

A glyph (or a shaped word, for joining scripts) is rendered as a mask, thinned
to a one-pixel skeleton, and traced into ordered polylines: one per path
between endpoints and junctions, plus closed loops. Short side branches
(spurs, mostly from stroke ends of the font) are pruned first.
"""
import os
from functools import lru_cache

import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from ..fonts import load_registry
from ..shaping import get_font

# brush fonts thin to strange skeletons; plain fonts add no handwriting realism
PEN_EXCLUDED_FONTS = frozenset({"MaShanZheng-Regular.ttf", "ZhiMangXing-Regular.ttf"})

ORTHO = [(0, -1), (0, 1), (-1, 0), (1, 0)]
DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def pen_ok(font_path):
    name = os.path.basename(font_path)
    if name in PEN_EXCLUDED_FONTS:
        return False
    info = load_registry(os.path.dirname(font_path)).get(name)
    return bool(info and info["handwriting"])


def _neighbours(pixels, p):
    """8-neighbours, but a diagonal one only if no orthogonal pixel already
    bridges to it; otherwise staircase corners look like junctions."""
    y, x = p
    out = [(y + dy, x + dx) for dy, dx in ORTHO if (y + dy, x + dx) in pixels]
    for dy, dx in DIAG:
        q = (y + dy, x + dx)
        if q in pixels and (y + dy, x) not in pixels and (y, x + dx) not in pixels:
            out.append(q)
    return out


def _walk(pixels, start, first, used):
    """Follow degree-2 pixels from start via first until a node or a dead end."""
    path, prev, cur = [start, first], start, first
    used.add(frozenset((start, first)))
    while True:
        nbs = [q for q in _neighbours(pixels, cur) if q != prev]
        if len(_neighbours(pixels, cur)) != 2 or not nbs:
            return path
        nxt = nbs[0]
        edge = frozenset((cur, nxt))
        if edge in used:
            return path
        used.add(edge)
        path.append(nxt)
        prev, cur = cur, nxt


def _prune(pixels, spur_len):
    """Remove branches shorter than spur_len that run from an endpoint to a junction."""
    for p in [p for p in pixels if len(_neighbours(pixels, p)) == 1]:
        if p not in pixels:
            continue
        branch, prev, cur = [p], None, p
        while True:
            nbs = [q for q in _neighbours(pixels, cur) if q != prev]
            if len(nbs) != 1:
                break
            prev, cur = cur, nbs[0]
            if len(_neighbours(pixels, cur)) != 2:
                break
            branch.append(cur)
        reached_junction = len(_neighbours(pixels, cur)) >= 3
        if reached_junction and len(branch) < spur_len:
            pixels.difference_update(branch)


def trace(mask, threshold=0.5):
    """Ordered strokes, each an (N, 2) float32 array of (x, y) points, N >= 2."""
    skel = skeletonize(mask > threshold)
    ys, xs = np.nonzero(skel)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    if not pixels:
        return []
    _prune(pixels, max(3, round(0.02 * mask.shape[0])))
    used, strokes = set(), []
    nodes = [p for p in pixels if len(_neighbours(pixels, p)) != 2]
    for node in sorted(nodes):
        for nb in _neighbours(pixels, node):
            if frozenset((node, nb)) not in used:
                strokes.append(_walk(pixels, node, nb, used))
    # what is left are closed loops without any node (an "o")
    for p in sorted(pixels):
        nbs = _neighbours(pixels, p)
        free = [q for q in nbs if frozenset((p, q)) not in used]
        if len(nbs) == 2 and len(free) == 2:
            loop = _walk(pixels, p, free[0], used)
            loop.append(p)
            strokes.append(loop)
    strokes = [s for s in strokes if len(s) >= 3]
    strokes += _dots(mask > threshold, strokes)
    h = mask.shape[0]
    strokes.sort(key=lambda s: (min(y for y, _ in s) // max(1, h // 4), min(x for _, x in s)))
    return [np.array([(x, y) for y, x in s], np.float32) for s in strokes]


def _dots(ink, strokes):
    """Ink blobs no stroke passes through (i-dots, Arabic and Indic dots) thin to
    a pixel or two and get lost; give each a tiny stroke at its centre."""
    labels = label(ink, connectivity=2)
    touched = {labels[y, x] for s in strokes for y, x in s}
    out = []
    for region in regionprops(labels):
        if region.label not in touched:
            cy, cx = region.centroid
            out.append([(cy, cx), (cy, cx + 0.5)])
    return out


@lru_cache(maxsize=20000)
def strokes_for(font_path, text, size):
    """(strokes, origin_x, baseline_y) in the pixel frame of shaping.render(text)."""
    mask, origin_x, baseline = get_font(font_path, size).render(text)
    return trace(mask), origin_x, baseline
