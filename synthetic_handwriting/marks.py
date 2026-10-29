"""Marks on the page that are not text: doodles, underlines, insertion carets.

Each shape is a list of strokes in a unit box (x right, y down, 0..1), drawn by
the same simulated pen as the writing so its line matches the letter's. None
of them is part of the transcription; they are labelled separately.
"""
import math

import numpy as np
from PIL import Image

from .pen.pen import draw as pen_draw


def _arc(cx, cy, rx, ry, a0, a1, n=40):
    t = np.linspace(a0, a1, n)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


def _heart(rng):
    t = np.linspace(0, 2 * math.pi, 80)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    pts = np.stack([(x + 17) / 34, (y + 18) / 32], axis=1)
    return [pts]


def _star(rng):
    turn = rng.uniform(-0.2, 0.2)
    pts = [(0.5 + 0.5 * math.sin(turn + k * 4 * math.pi / 5), 0.52 - 0.5 * math.cos(turn + k * 4 * math.pi / 5))
           for k in range(6)]
    return [np.array(pts)]


def _smiley(rng):
    face = _arc(0.5, 0.5, 0.48, 0.48, -1.9, -1.9 + 2 * math.pi + rng.uniform(0, 0.4), 70)
    eyes = [np.array([[0.35, 0.36], [0.35, 0.42]]), np.array([[0.65, 0.36], [0.65, 0.42]])]
    smile = _arc(0.5, 0.52, 0.25, 0.2 * rng.uniform(0.7, 1.2), 0.3, math.pi - 0.3, 25)
    return [face] + eyes + [smile]


def _flower(rng):
    n = rng.choice([5, 6, 7])
    strokes = [_arc(0.5, 0.36, 0.09, 0.09, 0, 2 * math.pi, 24)]
    for k in range(n):
        a = 2 * math.pi * k / n
        cx, cy = 0.5 + 0.24 * math.cos(a), 0.36 + 0.24 * math.sin(a)
        petal = _arc(0, 0, 0.16, 0.09, 0, 2 * math.pi, 24)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        strokes.append(petal @ rot.T + [cx, cy])
    strokes.append(np.array([[0.5, 0.6], [0.48, 0.8], [0.5, 1.0]]))
    return strokes


def _sun(rng):
    strokes = [_arc(0.5, 0.5, 0.22, 0.22, 0, 2 * math.pi + 0.3, 40)]
    n = rng.choice([7, 8, 10, 12])
    for k in range(n):
        a = 2 * math.pi * k / n + rng.uniform(-0.1, 0.1)
        strokes.append(np.array([[0.5 + 0.3 * math.cos(a), 0.5 + 0.3 * math.sin(a)],
                                 [0.5 + 0.48 * math.cos(a), 0.5 + 0.48 * math.sin(a)]]))
    return strokes


def _spiral(rng):
    t = np.linspace(0, rng.uniform(3, 5) * math.pi, 120)
    r = 0.48 * t / t[-1]
    return [np.stack([0.5 + r * np.cos(t), 0.5 + r * np.sin(t)], axis=1)]


def _arrow(rng):
    y = rng.uniform(0.4, 0.6)
    shaft = np.array([[0.0, y + rng.uniform(-0.1, 0.1)], [0.5, y + rng.uniform(-0.05, 0.05)], [1.0, y]])
    head = np.array([[0.75, y - 0.22], [1.0, y], [0.75, y + 0.22]])
    return [shaft, head]


def _cloud(rng):
    """Scalloped outline: round bumps meeting in inward cusps, flatter underneath."""
    n = rng.choice([5, 6, 7])
    t = np.linspace(0, 2 * math.pi, 240)
    bump = np.abs(np.sin(n * t / 2))
    r = 1 + 0.38 * bump
    x = 0.5 + 0.34 * r * np.cos(t)
    y = 0.55 + 0.24 * r * np.sin(t) * np.where(np.sin(t) > 0, 0.75, 1.0)
    return [np.stack([x, y], axis=1)]


def _tree(rng):
    """A fir: stacked zigzag tiers, widest at the bottom, and a trunk."""
    tiers = rng.choice([2, 3, 3, 4])
    right = [(0.5, 0.0)]
    for k in range(tiers):
        y = 0.82 * (k + 1) / tiers
        w = 0.48 * (k + 1) / tiers
        right.append((0.5 + w, y))
        if k < tiers - 1:
            right.append((0.5 + w * 0.45, y))
    right = np.array(right)
    left = right[::-1].copy()
    left[:, 0] = 1 - left[:, 0]
    outline = np.vstack([right, left])
    trunk = np.array([[0.43, 0.82], [0.43, 1.0], [0.57, 1.0], [0.57, 0.82]])
    return [outline, np.array([[0.02, 0.82], [0.98, 0.82]]), trunk]


def _check(rng):
    return [np.array([[0.0, 0.55], [0.35, 0.95], [1.0, 0.05]])]


def _squiggle(rng):
    """Loops a writer makes to get a pen going."""
    t = np.linspace(0, rng.uniform(3, 6) * 2 * math.pi, 220)
    # the hand speeds up and slows down: uneven loop spacing and height
    drift = np.cumsum(np.random.default_rng(rng.randint(0, 2**31)).uniform(0.4, 1.6, len(t)))
    x = drift / drift[-1] * 0.8 + 0.1 + 0.1 * np.cos(t)
    y = 0.5 + 0.35 * np.sin(t) * (1 + 0.25 * np.sin(t / rng.uniform(3, 6)))
    return [np.stack([x, y], axis=1)]


def _dots(rng):
    return [np.array([[rng.random(), rng.random()]]) for _ in range(rng.randint(2, 5))]


# kind: (strokes, width / height of its box, relative frequency)
DOODLES = {
    "heart": (_heart, 1.0, 25), "star": (_star, 1.0, 18), "smiley": (_smiley, 1.0, 14),
    "flower": (_flower, 0.75, 10), "sun": (_sun, 1.0, 8), "spiral": (_spiral, 1.0, 6),
    "arrow": (_arrow, 2.0, 6), "cloud": (_cloud, 1.5, 5), "tree": (_tree, 0.75, 6),
    "check": (_check, 1.0, 4), "squiggle": (_squiggle, 2.5, 6), "dots": (_dots, 1.0, 4),
}


def underline(length, wavy, rng):
    """Strokes of a line under a word, in pixels from its left end."""
    n = max(2, int(length / 12))
    x = np.linspace(0, length, n)
    y = np.full(n, 0.0) + np.linspace(0, rng.uniform(-6, 6), n)
    if wavy:
        y += 4 * np.sin(x / rng.uniform(9, 15))
    strokes = [np.stack([x, y], axis=1)]
    if rng.random() < 0.15:                                   # underlined twice
        strokes.append(strokes[0] + [rng.uniform(-6, 6), rng.uniform(7, 11)])
    return strokes


def caret(width, height):
    return [np.array([[0, height], [width / 2, 0], [width, height]], np.float64)]


def draw_strokes(layer, strokes, x, y, size, pen_writer, ink, rng, grain=None):
    """Draw pixel strokes (relative to x, y) onto an RGBA page layer with the simulated pen.
    Returns the page box (x0, y0, x1, y1) of the ink, or None."""
    pts = np.vstack(strokes)
    pad = int(pen_writer["nib"] * size / 100 * 2) + 8
    ox, oy = pts[:, 0].min() - pad, pts[:, 1].min() - pad
    w = int(pts[:, 0].max() - ox + pad) + 1
    h = int(pts[:, 1].max() - oy + pad) + 1
    arr = pen_draw([s - [ox, oy] for s in strokes], (h, w), size, pen_writer, rng)
    px, py = int(round(x + ox)), int(round(y + oy))
    if grain is not None:
        gx, gy = rng.randint(0, max(0, grain.shape[1] - w)), rng.randint(0, max(0, grain.shape[0] - h))
        g = grain[gy:gy + h, gx:gx + w]
        arr[:g.shape[0], :g.shape[1]] *= g
    alpha = (arr * ink[3]).astype(np.uint8)
    ys, xs = np.nonzero(alpha > 8)
    if not len(ys):
        return None
    W, H = layer.size
    patch = Image.new("RGBA", (w, h), ink)
    patch.putalpha(Image.fromarray(alpha))
    c0, r0 = max(0, -px), max(0, -py)
    c1, r1 = min(w, W - px), min(h, H - py)
    if c1 <= c0 or r1 <= r0:
        return None
    layer.alpha_composite(patch.crop((c0, r0, c1, r1)), (px + c0, py + r0))
    return (max(0, px + int(xs.min())), max(0, py + int(ys.min())),
            min(W, px + int(xs.max()) + 1), min(H, py + int(ys.max()) + 1))


def doodle_strokes(kind, side, rng):
    """Strokes of a doodle `side` px tall, jittered so no two match, and its width."""
    make, aspect, _ = DOODLES[kind]
    w, h = side * aspect, side
    out = []
    nr = np.random.default_rng(rng.randint(0, 2**31))
    for s in make(rng):
        s = np.asarray(s, np.float64) * [w, h]
        # a slow drift along the stroke, not per-point noise (which looks scratchy)
        knots = nr.normal(0, side * 0.02, (max(2, len(s) // 25 + 2), 2))
        u = np.linspace(0, len(knots) - 1, len(s))
        drift = np.stack([np.interp(u, np.arange(len(knots)), knots[:, k]) for k in (0, 1)], axis=1)
        out.append(s + drift)
    return out, w


def overlaps(box, boxes, pad):
    x0, y0, x1, y1 = box
    return any(x0 < b[2] + pad and b[0] - pad < x1 and y0 < b[3] + pad and b[1] - pad < y1 for b in boxes)


def place_doodles(layer, n, taken, size, pen_writer, ink, rng, grain=None, bounds=None):
    """Draw n doodles in free space on the page, away from the boxes in `taken`.
    Returns [{"kind", "page_box"}]."""
    W, H = layer.size
    x_lo, y_lo, x_hi, y_hi = bounds or (50, 70, W - 50, H - 70)
    placed, taken = [], list(taken)
    for _ in range(n):
        kind = rng.choices(list(DOODLES), weights=[v[2] for v in DOODLES.values()])[0]
        # never so small that the nib fills it in
        side = max(size * rng.uniform(0.6, 1.8), 14 * pen_writer["nib"] * size / 100)
        strokes, w = doodle_strokes(kind, side, rng)
        for _try in range(40):
            x, y = rng.uniform(x_lo, x_hi - w), rng.uniform(y_lo, y_hi - side)
            if not overlaps((x, y, x + w, y + side), taken, 25):
                break
        else:
            continue
        box = draw_strokes(layer, strokes, x, y, size, pen_writer, ink, rng, grain)
        if box:
            taken.append(box)
            # padded: the ink layer is softened afterwards
            placed.append({"kind": kind, "page_box": [max(0, box[0] - 2), max(0, box[1] - 2),
                                                      min(W, box[2] + 2), min(H, box[3] + 2)]})
    return placed
