"""A simulated pen that redraws skeleton strokes in a given writer's hand.

A writer is a handful of numbers fixed for a whole letter: how much the
trajectory wobbles, tremor, overshoot at stroke ends, nib width, pressure,
how much fast strokes thin out, and how much sharp corners round off.
`child_like` shifts wobble, tremor and rounding upward. Every stroke then
gets its own noise on top, so no two copies of a letter match.
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw

OVERSAMPLE = 2          # draw at 2x and downsample, for anti-aliased edges


def sample_pen_writer(rng, child_like):
    c = min(1.0, max(0.0, child_like))
    return {
        "wobble": min(1.0, rng.uniform(0, 0.6) + 0.3 * c),
        "tremor": min(1.0, rng.uniform(0, 0.5) + 0.4 * c),
        "overshoot": rng.uniform(0, 1),
        "nib": round(rng.uniform(3, 10) + 2 * c * rng.random(), 2),
        "speed_width": rng.uniform(0, 1),
        "pressure": rng.uniform(0.6, 1.2),
        "rounding": min(1.0, rng.uniform(0, 0.6) + 0.4 * c),
        "attack": rng.uniform(0, 1),     # pressing harder as a stroke starts
        "release": rng.uniform(0, 1),    # easing off towards its end: a lighter tail
        "child_like": c,
    }


def _tone(u, writer, wave):
    """Ink darkness at positions u (0..1) along the letter's whole pen path: a
    firmer start, a lighter tail, and a slow pressure wave. One curve for the
    whole letter, so darkness changes gradually where one stroke continues another."""
    ease = np.clip((u - 0.45) / 0.55, 0, 1)
    ease = ease * ease * (3 - 2 * ease)                       # smoothstep over the last half
    tone = 0.85 + 0.15 * writer.get("attack", 0) * (1 - u) ** 3 - 0.55 * writer.get("release", 0) * ease
    amp, freq, phase = wave
    tone = tone * (1 + amp * np.sin(2 * math.pi * freq * u + phase))
    return np.clip(tone, 0.15, 1.0)


def _resample(pts, step=1.0):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    if arc[-1] < step:
        return pts[:1].copy(), arc[-1]
    s = np.arange(0, arc[-1], step)
    return np.stack([np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])], axis=1), arc[-1]


def _smooth(pts, window):
    if window < 2 or len(pts) < 3:
        return pts
    pad = window // 2
    padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid")[:len(pts)] for k in (0, 1)], axis=1)


def _speed(n):
    """Sigma-lognormal-like speed over a stroke: slow start, fast middle, slow end."""
    u = np.linspace(0.01, 0.99, n)
    v = np.exp(-(np.log(u) - math.log(0.4)) ** 2 / (2 * 0.5 ** 2))
    return v / v.max()


def draw(strokes, shape, size, writer, rng):
    """Ink coverage in [0, 1], float32, of the given (h, w) shape, in the strokes' pixel frame."""
    h, w = shape
    canvas = Image.new("L", (w * OVERSAMPLE, h * OVERSAMPLE), 0)
    nr = np.random.default_rng(rng.randint(0, 2**31))
    # where each stroke starts along the whole pen path, for one continuous pressure curve
    lengths = [float(np.linalg.norm(np.diff(np.asarray(s, np.float64), axis=0), axis=1).sum()) for s in strokes]
    total = max(1.0, sum(lengths))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    wave = (nr.uniform(0, 0.12), nr.uniform(0.5, 2.0), nr.uniform(0, 2 * math.pi))
    for k, stroke in enumerate(strokes):
        pts, _ = _resample(np.asarray(stroke, np.float64))
        pts = _smooth(pts, 1 + int(writer["rounding"] * size * 0.04))
        n = len(pts)
        # each stroke is a separate pen movement: it lands a little off and a little
        # larger or smaller, so joins overlap or leave gaps as in real handwriting
        loose = 0.2 + 0.6 * writer["wobble"]
        centre = pts.mean(axis=0)
        pts = centre + (pts - centre) * (1 + nr.normal(0, 0.05 * loose))
        pts = pts + nr.normal(0, loose * size * 0.012, 2)
        if n >= 2:
            # smooth wobble: a few slow sines along the stroke
            s = np.arange(n) / max(1.0, size)
            amp = writer["wobble"] * size * 0.02
            for _ in range(3):
                f, phase = nr.uniform(0.5, 2.0), nr.uniform(0, 2 * math.pi, 2)
                pts[:, 0] += amp * np.sin(2 * math.pi * f * s + phase[0])
                pts[:, 1] += amp * np.sin(2 * math.pi * f * s + phase[1])
            # overshoot past the end along the last tangent
            tangent = pts[-1] - pts[max(0, n - 4)]
            norm = np.linalg.norm(tangent)
            if norm > 0:
                extra = writer["overshoot"] * size * 0.05 * nr.uniform(0.3, 1.0)
                steps = int(extra)
                if steps:
                    pts = np.vstack([pts, pts[-1] + np.outer(np.arange(1, steps + 1), tangent / norm)])
            # tremor: small, fast jitter
            jitter = nr.normal(0, writer["tremor"] * size * 0.006, pts.shape)
            pts = pts + _smooth(jitter, 3)
        speed = _speed(len(pts))
        width = writer["nib"] * size / 100 * writer["pressure"] * (1 - writer["speed_width"] * speed * 0.6)
        tone = _tone(np.clip((offsets[k] + np.arange(len(pts))) / total, 0, 1), writer, wave)
        # each stroke on its own layer, merged by taking the darker ink where strokes cross
        layer = Image.new("L", canvas.size, 0)
        ld = ImageDraw.Draw(layer)
        for (x, y), wd, t in zip(pts * OVERSAMPLE, width * OVERSAMPLE, tone):
            r = max(0.6, wd / 2)
            ld.ellipse([x - r, y - r, x + r, y + r], fill=int(255 * t))
        canvas = ImageChops.lighter(canvas, layer)
    small = canvas.resize((w, h), Image.Resampling.BOX)
    return np.asarray(small, np.float32) / 255
