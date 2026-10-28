"""What use does to a sheet of paper: stains, wrinkles, tears, texture.

Every effect is built from smooth random noise rather than drawn shapes, so
nothing comes out as a clean circle or a straight line. Each function takes
the page (RGBA, alpha = the sheet's outline) and an rng, and returns the new
page plus a small dict for the render metadata.
"""
import math

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates

from .writing import H, W


def smooth_noise(shape, cells, rng, octaves=3):
    """Smooth random field in about [-1, 1]: random values on a coarse grid of
    `cells` across the shorter side, upsampled bicubically, summed over octaves."""
    h, w = shape
    r = np.random.default_rng(rng.randint(0, 2**31))
    out = np.zeros(shape, np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = max(2, int(cells * 2 ** o))
        gh, gw = (n, max(2, round(n * w / h))) if h <= w else (max(2, round(n * h / w)), n)
        grid = Image.fromarray(r.uniform(-1, 1, (gh, gw)).astype(np.float32), "F")
        out += amp * np.asarray(grid.resize((w, h), Image.Resampling.BICUBIC))
        total += amp
        amp *= 0.5
    return out / total


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _blur(a, radius):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255


# ---------------------------------------------------------------- stains

STAIN_KINDS = {"ring": 3, "splash": 3, "water": 2, "fingerprint": 2, "eraser": 1}
COFFEE = [(140, 95, 50), (120, 80, 45), (160, 120, 75)]


def _ring(rng):
    r = rng.uniform(95, 165)
    size = int(2 * r + 60)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2
    dist, ang = np.hypot(xx, yy), np.arctan2(yy, xx)
    # the rim's radius wanders around the circle
    wob = np.zeros_like(ang)
    for k in range(1, 6):
        wob += rng.uniform(0.2, 1.0) / k * np.sin(k * ang + rng.uniform(0, 2 * math.pi))
    radius = r * (1 + 0.045 * wob)
    # the rim is thicker and darker where more coffee dried, thinner elsewhere
    along = np.zeros_like(ang)
    for k in range(2, 7):
        along += rng.uniform(0.3, 1.0) * np.sin(k * ang + rng.uniform(0, 2 * math.pi)) / k
    along = 0.55 + 0.45 * np.tanh(2 * along)
    width = rng.uniform(2.5, 6) * (0.6 + 0.8 * along)
    rim = np.exp(-((dist - radius) / width) ** 2) * along
    if rng.random() < 0.45:                       # the mug stood half off the page or was lifted early
        start, span = rng.uniform(0, 2 * math.pi), rng.uniform(math.pi * 0.6, math.pi * 1.6)
        a = (ang - start) % (2 * math.pi)
        rim *= _smoothstep(a, 0, 0.5) * _smoothstep(span - a, 0, 0.5)
    # a faint, mottled film inside, fading towards the middle; never cut along a straight line
    inside = 0.08 * _smoothstep(radius - dist, 0, 20) * _smoothstep(dist / radius, 0.2, 1.0)
    inside *= 0.5 + 0.5 * smooth_noise((size, size), 4, rng)
    alpha = 0.9 * rim + np.clip(inside, 0, 1)
    return np.clip(alpha, 0, 1) * rng.uniform(0.5, 0.85), rng.choice(COFFEE)


def _blob(rng, size, radius, rough):
    """A ragged blob: a soft disc pushed around by noise, stretched in one direction."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2
    stretch, turn = rng.uniform(1.0, 1.8), rng.uniform(0, math.pi)
    u = xx * math.cos(turn) + yy * math.sin(turn)
    v = -xx * math.sin(turn) + yy * math.cos(turn)
    d = np.hypot(u / stretch, v) / radius
    field = 1 - d + rough * smooth_noise((size, size), 4, rng)
    return _smoothstep(field, 0.0, 0.12)


def _splash(rng):
    size = int(rng.uniform(220, 380))
    mask = _blob(rng, size, size * 0.25, 0.55)
    # a few droplets thrown off around it
    for _ in range(rng.randint(2, 8)):
        t, dd = rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 0.44) * size
        cx, cy = int(size / 2 + dd * math.cos(t)), int(size / 2 + dd * math.sin(t))
        drop_size = int(rng.uniform(10, 26))
        drop = _blob(rng, drop_size, drop_size * 0.3, 0.35)          # small but ragged, not a dot
        y0, x0 = cy - drop_size // 2, cx - drop_size // 2
        if 0 <= y0 and 0 <= x0 and y0 + drop_size <= size and x0 + drop_size <= size:
            region = mask[y0:y0 + drop_size, x0:x0 + drop_size]
            np.maximum(region, drop, out=region)
    # dried liquid is darker at its edge (the coffee-ring effect)
    edge = np.clip(mask - _blur(mask, 6), 0, 1)
    alpha = 0.55 * mask + 1.6 * edge
    return np.clip(alpha, 0, 1) * rng.uniform(0.45, 0.8), rng.choice(COFFEE)


def _water(rng):
    size = int(rng.uniform(260, 460))
    mask = _blob(rng, size, size * 0.3, 0.45)
    edge = np.clip(mask - _blur(mask, 8), 0, 1)
    # dried water leaves the inside faintly yellowed and a brownish tide line;
    # the fill must stay visibly darker than the paper, or the patch reads as bleached
    fill = 0.14 * mask * (0.7 + 0.3 * smooth_noise((size, size), 5, rng))
    alpha = fill + 1.0 * edge
    return np.clip(alpha, 0, 1) * rng.uniform(0.4, 0.65), (175, 145, 95)


def _fingerprint(rng):
    h, w = int(rng.uniform(130, 180)), int(rng.uniform(95, 130))     # a thumb at about 200 dpi
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (xx - w / 2) / (w / 2), (yy - h * rng.uniform(0.45, 0.6)) / (h / 2)
    # loop pattern: ridges follow arches that bend round a core, warped by noise
    bend = rng.uniform(0.8, 1.6)
    field = y + bend * x * x - 0.6 * np.exp(-(x * x + (y - 0.1) ** 2) * 6)
    field = field * (h / 2) + 5 * smooth_noise((h, w), 3, rng)
    ridges = 0.5 + 0.5 * np.sin(2 * math.pi * field / rng.uniform(5, 7))
    envelope = _smoothstep(1 - np.hypot(x / 1.0, (yy - h / 2) / (h / 2)), 0, 0.4)
    # pressed unevenly and smudged: whole patches missing, edges soft
    smear = _smoothstep(0.3 + 0.7 * smooth_noise((h, w), 2, rng), 0.0, 0.6)
    alpha = _blur(envelope * ridges * smear, 0.8)
    im = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).rotate(
        rng.uniform(0, 360), expand=True, resample=Image.Resampling.BICUBIC)
    tint = rng.choice([(85, 55, 35), (110, 100, 90)])          # chocolate or grease
    return np.asarray(im, np.float32) / 255 * rng.uniform(0.25, 0.45), tint


def _eraser(rng):
    w, h = int(rng.uniform(180, 420)), int(rng.uniform(50, 110))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # rubbed back and forth: streaks along the stroke, an outline that frays out
    streaks = Image.fromarray(((smooth_noise((h // 4 + 2, 12), 2, rng) + 1) * 127).astype(np.uint8))
    streaks = np.asarray(streaks.resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255
    u, v = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    outline = 1 - np.hypot(u ** 1, v * 1.0) + 0.35 * smooth_noise((h, w), 3, rng)
    envelope = _smoothstep(outline, 0.0, 0.35)
    grain = np.random.default_rng(rng.randint(0, 2**31)).uniform(0.7, 1, (h, w))
    alpha = _blur(envelope * streaks * grain, 1.2)
    im = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).rotate(
        rng.uniform(-12, 12), expand=True, resample=Image.Resampling.BICUBIC)
    return np.asarray(im, np.float32) / 255 * rng.uniform(0.12, 0.22), (115, 115, 120)


def stain_patch(kind, rng):
    """(alpha patch in [0, 1], tint RGB, kind) for one stain, centred in its patch."""
    make = {"ring": _ring, "splash": _splash, "water": _water, "fingerprint": _fingerprint, "eraser": _eraser}
    alpha, tint = make[kind](rng)
    return alpha.astype(np.float32), tint, kind


def add_stains(page, rng):
    arr = np.asarray(page, np.float32).copy()
    stains = []
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        kind = rng.choices(list(STAIN_KINDS), weights=list(STAIN_KINDS.values()))[0]
        alpha, tint, _ = stain_patch(kind, rng)
        ph, pw = alpha.shape
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
        # clip the patch to the page
        px0, py0 = max(0, -x0), max(0, -y0)
        px1, py1 = min(pw, W - x0), min(ph, H - y0)
        if px1 <= px0 or py1 <= py0:
            continue
        a = alpha[py0:py1, px0:px1, None]
        region = arr[y0 + py0:y0 + py1, x0 + px0:x0 + px1, :3]
        # a stain darkens what is under it, ink included
        region[:] = region * (1 - a) + np.array(tint, np.float32) * a * (region / 255) ** 0.5
        stains.append({"kind": kind, "center": [round(cx), round(cy)], "size": [pw, ph]})
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA"), stains


# ---------------------------------------------------------------- wrinkles

WRINKLE_LEVELS = {"flat": 45, "light": 35, "crumpled": 20}
MAX_SHIFT = 2.0                  # px; line boxes carry a 5 px pad, so the writing stays inside them


def _upsample(a):
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((W, H), Image.Resampling.BILINEAR))


def crease_count(rng, level):
    return {"light": rng.randint(3, 7), "crumpled": rng.randint(10, 24)}[level]


def wrinkle_field(rng, level, creases=None):
    """(height, dx, dy) over the page. Height is in rough pixel units: creases are
    sharp ridges and valleys along bent lines, bumps a slow swell under them.
    dx, dy is how far each point appears to move once the sheet is no longer flat."""
    h2, w2 = H // 2, W // 2                       # built at half size, then upsampled
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    n = creases or crease_count(rng, level)
    height = np.zeros((h2, w2), np.float32)
    bend = smooth_noise((h2, w2), 3, rng)
    for _ in range(n):
        px, py, t = rng.uniform(0, w2), rng.uniform(0, h2), rng.uniform(0, math.pi)
        nx, ny = -math.sin(t), math.cos(t)
        across = (xx - px) * nx + (yy - py) * ny + rng.uniform(10, 40) * bend
        along = (xx - px) * ny - (yy - py) * nx
        length = rng.uniform(0.2, 0.8) * max(w2, h2)
        reach = _smoothstep(length / 2 - np.abs(along), 0, length * 0.25)     # creases die out at the ends
        width = rng.uniform(6, 25)
        height += rng.choice([-1, 1]) * rng.uniform(1.5, 4) * reach * np.exp(-np.abs(across) / width)
    swell = {"light": 4, "crumpled": 10}[level]
    height += swell * smooth_noise((h2, w2), 2, rng)
    height = _upsample(height)
    # the camera sees raised paper shifted a little away from the lens axis
    ang = rng.uniform(0, 2 * math.pi)
    shift = np.clip(height * 0.25, -MAX_SHIFT, MAX_SHIFT)
    dx, dy = shift * math.cos(ang), shift * math.sin(ang)
    return height, dx, dy


def add_wrinkles(page, rng, level=None):
    """Light the sheet's creases and bumps and bend what is on it with them."""
    level = level or rng.choices(list(WRINKLE_LEVELS), weights=list(WRINKLE_LEVELS.values()))[0]
    if level == "flat":
        return page, {"level": "flat", "creases": 0}
    creases = crease_count(rng, level)
    height, dx, dy = wrinkle_field(rng, level, creases)
    gy, gx = np.gradient(height)
    light = rng.uniform(0, 2 * math.pi)
    shade = 1 + 0.6 * (gx * math.cos(light) + gy * math.sin(light))
    shade = np.clip(shade, 0.78, 1.08)
    arr = np.asarray(page, np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    coords = [yy - dy, xx - dx]
    out = np.stack([map_coordinates(arr[..., c], coords, order=1, mode="nearest") for c in range(4)], -1)
    out[..., :3] *= shade[..., None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGBA"), {"level": level, "creases": creases}
