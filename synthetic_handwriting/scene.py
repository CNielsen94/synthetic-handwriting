"""What the sheet lies on, and what lies next to it.

surface_texture() builds a table top in the table's own plane, so
photograph() can send it through the same perspective as the page: wood
grain and tablecloth checks shrink towards the far edge like the paper does.
add_clutter() puts a few objects around the sheet in the photo, never on
it, each casting its shadow the same way the sheet does.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .wear import _blob, _smoothstep, _wave, smooth_noise

SURFACES = {"wood": 30, "laminate": 20, "counter": 12, "cloth": 15, "carpet": 10, "painted": 13}
CLUTTER = {"pencil": 30, "pen": 20, "mug": 15, "crumbs": 15, "book": 10, "eraser": 10}
TEXELS_PER_PAGE_PX = 0.6        # the table texture's resolution in the page's plane


def pick_surface(rng):
    return rng.choices(list(SURFACES), weights=list(SURFACES.values()))[0]


def _np(rng):
    return np.random.default_rng(rng.randint(0, 2**31))


def _stretched(h, w, cells_y, cells_x, rng):
    """Smooth noise in about [-1, 1] with its own number of cells down and across,
    so it can be long and thin (grain, pile, brush strokes)."""
    grid = _np(rng).uniform(-1, 1, (cells_y + 1, cells_x + 1)).astype(np.float32)
    return np.asarray(Image.fromarray(grid, "F").resize((w, h), Image.Resampling.BICUBIC))


def _blur_arr(a, sigma):
    return gaussian_filter(a.astype(np.float32), sigma)


def _fine(h, w, rng, sigma=0.6):
    return gaussian_filter(_np(rng).normal(0, 1, (h, w)).astype(np.float32), sigma)


# ---------------------------------------------------------------- surfaces

WOODS = [(170, 125, 80), (105, 70, 45), (200, 160, 110), (80, 55, 40), (150, 100, 60), (195, 185, 170)]


def _wood_tone(h, w, rng):
    """Brightness of planked wood running along x, about 1 on average."""
    tone = np.ones((h, w), np.float32)
    xx = np.arange(w, dtype=np.float32)[None, :]
    y0 = -rng.randint(0, 200)
    while y0 < h:
        ph = rng.randint(300, 600)
        a, b = max(y0, 0), min(y0 + ph, h)
        n = b - a
        if n > 4:
            yy = np.arange(a - y0, b - y0, dtype=np.float32)[:, None]
            period = rng.uniform(9, 24)
            # the growth rings: wavy lines along the plank, arching where it was cut across them
            g = yy + 0.5 * ph * rng.uniform(0.2, 0.8) * _stretched(n, w, 3, max(2, w // 900), rng)
            g = g + rng.uniform(-1, 1) * ph * 0.8 * ((xx - rng.uniform(0, w)) / w) ** 2
            g = g + 3 * _stretched(n, w, max(2, n // 30), max(2, w // 200), rng)
            spot = None
            if rng.random() < 0.3:                    # a knot bends the rings round itself
                kx, ky, kr = rng.uniform(0, w), rng.uniform(0, n), rng.uniform(10, 30)
                r2 = ((xx - kx) / (kr * 2.5)) ** 2 + ((yy - ky) / kr) ** 2
                g = g + period * 3 * np.exp(-r2)
                spot = np.exp(-r2 * 6)
            ring = (g / period) % 1.0
            pores = _stretched(n, w, max(2, n // 3), max(2, w // 60), rng)
            t = 1 - 0.2 * ring ** 3 - 0.05 * pores + 0.06 * _stretched(n, w, 2, 3, rng)
            t *= rng.uniform(0.88, 1.1)                # every plank its own shade
            if spot is not None:
                t *= 1 - 0.45 * spot
            if rng.random() < 0.4:                    # an end joint where two boards meet
                jx = rng.randint(0, w - 1)
                t[:, max(0, jx - 1):jx + 2] *= 0.6
            tone[a:b] = t
        if 0 <= y0 < h:
            tone[y0:y0 + 3] *= 0.5                    # the seam, with a lit bevel beside it
            tone[y0 + 3:y0 + 5] *= 1.06
        y0 += ph
    return tone


def _scratches(h, w, rng, n):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for _ in range(n):
        x, y, t, l = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, math.pi), rng.uniform(20, 160)
        d.line([(x, y), (x + l * math.cos(t), y + l * math.sin(t))], fill=rng.randint(60, 160), width=1)
    return np.asarray(m, np.float32) / 255


def _wood(h, w, rng):
    planks = rng.choice(["horizontal", "vertical"])
    hh, ww = (h, w) if planks == "horizontal" else (w, h)
    tone = _wood_tone(hh, ww, rng)
    tone += 0.06 * _scratches(hh, ww, rng, rng.randint(0, 40))
    if planks == "vertical":
        tone = tone.T
    base = np.array(rng.choice(WOODS), np.float32)
    return base * tone[..., None], {"planks": planks, "gloss": round(rng.uniform(0.1, 0.8), 2)}


def _laminate(h, w, rng):
    base = np.array(rng.choice([(225, 222, 215), (190, 190, 188), (60, 60, 64), (215, 205, 185),
                                (170, 175, 180)]), np.float32)
    tone = 1 + 0.02 * smooth_noise((h, w), 4, rng) + 0.02 * _fine(h, w, rng)
    tone += 0.05 * _scratches(h, w, rng, rng.randint(0, 25))
    return base * tone[..., None], {"gloss": round(rng.uniform(0.4, 1.0), 2)}


def _counter(h, w, rng):
    """Stone or composite worktop: a mottled ground full of small flecks."""
    ground = np.array(rng.choice([(200, 195, 185), (90, 90, 95), (180, 170, 155), (235, 232, 225)]), np.float32)
    img = ground * (1 + 0.05 * smooth_noise((h, w), 6, rng) + 0.02 * _fine(h, w, rng))[..., None]
    palette = [ground * 0.45, ground * 1.15, ground * 0.75, np.array((160, 140, 120), np.float32)]
    r = _np(rng)
    for colour in palette:
        n = int(h * w / rng.uniform(250, 900))
        layer = np.zeros((h, w), np.float32)
        layer[r.integers(0, h, n), r.integers(0, w, n)] = 1
        layer = np.clip(gaussian_filter(layer, rng.uniform(0.7, 1.6)) * 6, 0, 1)
        img = img * (1 - layer[..., None]) + np.minimum(colour, 255) * layer[..., None]
    return img, {"gloss": round(rng.uniform(0.3, 0.9), 2)}


def _cloth(h, w, rng):
    pattern = rng.choice(["gingham", "stripes", "plain"])
    colour = np.array(rng.choice([(190, 40, 45), (40, 70, 140), (60, 120, 70), (230, 200, 90), (140, 60, 120)]),
                      np.float32)
    white = np.array((238, 235, 228), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # a cloth never lies perfectly straight: the pattern wanders with the fabric
    xx = xx + 6 * smooth_noise((h, w), 3, rng)
    yy = yy + 6 * smooth_noise((h, w), 3, rng)
    c = rng.uniform(28, 70)
    a = _smoothstep(np.sin(math.pi * xx / c), -0.12, 0.12)
    b = _smoothstep(np.sin(math.pi * yy / c), -0.12, 0.12)
    if pattern == "gingham":
        mix = (a + b) / 2
    elif pattern == "stripes":
        mix = a if rng.random() < 0.5 else b
    else:
        colour = np.array(rng.choice([(215, 200, 175), (200, 195, 190), (230, 225, 215)]), np.float32)
        mix = np.ones((h, w), np.float32)
    img = white * (1 - mix[..., None]) + colour * mix[..., None]
    t = rng.uniform(3.5, 6)
    weave = 0.07 * np.sin(2 * math.pi * xx / t) * np.sin(2 * math.pi * yy / t)
    slubs = 0.04 * _stretched(h, w, max(2, h // 4), 3, rng) + 0.03 * _stretched(h, w, 3, max(2, w // 4), rng)
    # soft folds in the cloth, lit from one side
    height = 25 * smooth_noise((h, w), 3, rng)
    gy, gx = np.gradient(height)
    shade = 1 + 0.5 * (gx * 0.7 + gy * 0.7)
    img *= ((1 + weave + slubs) * shade)[..., None]
    return img, {"pattern": pattern, "gloss": 0.0}


def _carpet(h, w, rng):
    base = np.array(rng.choice([(140, 40, 40), (70, 90, 120), (110, 110, 100), (150, 130, 100), (60, 70, 60)]),
                    np.float32)
    pile = 0.14 * _fine(h, w, rng, 0.8) + 0.06 * _fine(h, w, rng, 2.0)
    mottle = 0.06 * smooth_noise((h, w), 5, rng)
    lanes = 0.04 * _stretched(h, w, 2, max(3, w // 150), rng)      # where it was last vacuumed
    return base * (1 + pile + mottle + lanes)[..., None], {"gloss": 0.0}


def _painted(h, w, rng):
    paint = np.array(rng.choice([(238, 236, 228), (90, 120, 150), (110, 140, 110), (200, 80, 70),
                                 (60, 60, 65)]), np.float32)
    grain = _wood_tone(h, w, rng)
    brush = 0.03 * _stretched(h, w, max(2, h // 6), 4, rng)
    img = paint * (1 + 0.25 * (grain - 1) + brush)[..., None]
    # worn through to the wood where hands and plates rub: thin, along the grain, and rare
    rub = _stretched(h, w, max(2, h // 25), max(2, w // 250), rng) + 0.5 * smooth_noise((h, w), 3, rng)
    wear = _smoothstep(rub + 0.2 * _fine(h, w, rng, 1.0), 0.8, 0.95) * rng.uniform(0.3, 0.8)
    wood = np.array(rng.choice(WOODS), np.float32) * grain[..., None]
    img = img * (1 - wear[..., None]) + wood * wear[..., None]
    return img, {"gloss": round(rng.uniform(0.1, 0.4), 2)}


def surface_texture(kind, h, w, rng):
    """(h x w x 3 float image, metadata) of one table top, in the table's plane."""
    make = {"wood": _wood, "laminate": _laminate, "counter": _counter, "cloth": _cloth,
            "carpet": _carpet, "painted": _painted}
    img, meta = make[kind](h, w, rng)
    return np.clip(img, 0, 255).astype(np.float32), {"kind": kind, **meta}


# ---------------------------------------------------------------- clutter

def _rgba(rgb, alpha):
    return np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 1) * 255]).astype(np.uint8)


def _stick(rng, unit, length_cm, width_cm):
    n_len, d = int(length_cm * unit), width_cm * unit
    h = int(d * 1.8) + 4
    yy, xx = np.mgrid[0:h, 0:n_len].astype(np.float32)
    return yy - h / 2, xx, d, h, n_len


PENCIL_MARKS = ["HB", "2B", "B", "H", "No. 2", "HB  2", "4B"]


def _hex_profile(y, r):
    """For a hexagonal pencil lying on a face, seen from above: which face each
    visible offset y belongs to (-1 left slant, 0 top, 1 right slant) and how far
    that surface point is from the pencil's axis, as a share of r (corner radius)."""
    ay = np.abs(y)
    apothem = r * math.sqrt(3) / 2
    face = np.where(ay < r / 2, 0, np.sign(y))
    z = np.where(ay < r / 2, apothem, apothem * (r - ay) / (r / 2))
    return face, np.hypot(ay, z) / r


def _pencil(rng, unit):
    y, x, d, h, n = _stick(rng, unit, rng.uniform(7, 18), 0.72)
    r = d / 2
    paint = np.array(rng.choice([(222, 172, 38), (190, 45, 40), (40, 105, 68), (38, 66, 140), (32, 32, 36),
                                 (120, 70, 140)]), np.float32)
    paint = 0.85 * paint + 0.15 * paint.mean()           # real paint is never poster-bright
    face, radius = _hex_profile(y, r)
    # the surface normal across the pencil, as an angle from straight up: flat faces
    # with the corners between them rounded off
    col = np.where(face[:, :1] == 0, 0.0, face[:, :1] * math.pi / 3)
    theta = gaussian_filter1d(col, 0.07 * d, axis=0) * np.ones((1, n), np.float32)
    tilt = rng.uniform(-0.6, 0.6)                          # where the light comes from, across the pencil
    diffuse = np.clip(np.cos(theta - tilt), 0, 1)
    peel = _fine(h, n, rng, 1.8)                           # the orange-peel texture of sprayed lacquer
    streaks = _stretched(h, n, max(2, h // 2), 3, rng)
    # gloss: each point reflects whatever lies in its mirror direction, mostly a window
    # with its bars and whatever stands in front of it, so the highlight breaks up
    phi = 2 * theta
    centre, width = rng.uniform(-0.9, 0.9), rng.uniform(0.15, 0.45)
    window = _smoothstep(width - np.abs(phi - centre), -0.1, 0.1)
    along = np.clip(0.55 + 0.7 * _wave(n, rng.randint(3, 9), rng), 0, 1)
    bars = _smoothstep(np.abs(_wave(n, rng.randint(2, 5), rng)), 0.0, 0.12)
    window = window * (along * bars)[None, :] + 0.08
    fresnel = 0.05 + 0.95 * (1 - np.cos(theta)) ** 5
    gloss = rng.uniform(0.2, 0.5) * window * (0.6 + 3 * fresnel) * np.clip(1 + 0.12 * peel, 0, 2)
    body = paint * (0.28 + 0.78 * diffuse * (1 + 0.02 * peel + 0.015 * streaks))[..., None] + 255 * gloss[..., None]
    # chipped corners showing the wood underneath, and the odd scratch
    chips = (_fine(h, n, rng, 1.0) > 2.3 * rng.uniform(0.6, 1.0)) * (
        np.exp(-((np.abs(y) - r / 2) / 1.3) ** 2) + np.exp(-((np.abs(y) - r) / 1.3) ** 2))
    chips = np.clip(gaussian_filter(chips.astype(np.float32), 0.6) * 2, 0, 1)
    body = body * (1 - chips[..., None]) + np.array((215, 180, 135), np.float32) * chips[..., None]
    nicks = _scratches(h, n, rng, rng.randint(0, 6)) * (np.abs(y) < r)
    body = body + (230 - body) * 0.25 * nicks[..., None]
    shade = diffuse
    ly = math.sin(tilt)

    tip = rng.uniform(1.6, 2.4) * unit
    end = 0 if rng.random() < 0.35 else rng.uniform(1.3, 1.8) * unit
    # sharpened end: the cone cuts the faces closer to the point at their middles than at
    # their corners, which gives the scalloped edge of the paint
    cut = tip * radius
    half = np.where(x < tip, r * np.clip(x / tip, 0.02, 1), r)
    alpha = _smoothstep(half - np.abs(y), -0.7, 0.7) * _smoothstep(n - 1.5 - x, 0, 1.5)
    cone_y = y / np.maximum(half, 1e-3)
    roll = np.sqrt(np.clip(1 - cone_y ** 2, 0, 1))
    grain = _stretched(h, n, max(2, h // 2), max(2, n // 25), rng)
    # the sharpener's blade leaves fine ridges spiralling round the cone
    around = np.arcsin(np.clip(cone_y, -1, 1))
    ridges = np.sin(16 * around + x / (0.12 * unit))
    wood = np.array((224, 186, 138), np.float32) * (0.55 + 0.45 * roll + 0.25 * cone_y * ly + 0.06 * grain
                                                     + 0.05 * ridges + 0.04 * _fine(h, n, rng, 0.7))[..., None]
    # graphite dust smudged on the wood next to the lead
    wood *= (1 - 0.35 * np.exp(-np.maximum(x - tip * 0.25, 0) / (0.25 * unit)))[..., None]
    rgb = np.where((x < cut)[..., None], wood, body)
    lead = tip * rng.uniform(0.18, 0.28)
    graphite = np.array((58, 58, 62), np.float32) * (0.75 + 0.35 * roll)[..., None]
    graphite = graphite + 90 * np.exp(-((cone_y - 0.35 * np.sign(ly + 1e-6)) / 0.18) ** 2)[..., None]
    rgb = np.where((x < lead)[..., None], graphite, rgb)
    # printed lettering in foil near the back
    mark = Image.new("L", (n, h), 0)
    size = max(6, int(r * 0.75))
    font = ImageFont.load_default(size=size)
    ImageDraw.Draw(mark).text((n - end - rng.uniform(2.5, 4.5) * unit, h / 2 - size * 0.6),
                              rng.choice(PENCIL_MARKS), fill=255, font=font)
    mark = np.asarray(mark, np.float32) / 255 * (np.abs(y) < r / 2)
    foil = np.array(rng.choice([(205, 170, 85), (230, 230, 225), (30, 30, 30)]), np.float32)
    rgb = np.where((x > cut + 2)[..., None], rgb * (1 - mark[..., None]) + foil * (0.8 + 0.4 * shade)[..., None] * mark[..., None], rgb)
    if end:
        rgb, alpha = _pencil_end(rgb, alpha, x, y, n, r, end, unit, tilt, centre, width, along * bars, rng)
    return _rgba(rgb, alpha), 1.0


def _pencil_end(rgb, alpha, x, y, n, r, end, unit, tilt, centre, width, window_along, rng):
    """The metal ferrule and the eraser at the back of a pencil, both round. The ferrule
    is a mirror: it shows the same window as the lacquer, squeezed into a narrow band,
    with the crimped grooves catching the light on one side."""
    f0, f1 = n - end, n - end * 0.45
    theta = np.arcsin(np.clip(y / r, -0.999, 0.999))
    phi = 2 * theta
    window = _smoothstep(width * 0.6 - np.abs(phi - centre), -0.06, 0.06) * window_along[None, :]
    # the room reflected in it: brighter towards the ceiling, darker at the grazing sides
    room = 0.42 + 0.3 * np.cos(phi * 0.8) + 0.2 * np.clip(np.cos(theta - tilt), 0, 1)
    env = room + 0.8 * window - 0.15 * _smoothstep(np.abs(phi), 1.3, 1.9)
    flen = f1 - f0
    grooves = np.zeros_like(x)
    for start in (f0 + 0.12 * flen, f1 - 0.3 * flen):
        for k in range(rng.randint(2, 3)):
            xc, sg = start + k * 0.07 * unit, 0.018 * unit
            u = (x - xc) / sg
            grooves += -u * np.exp(-u * u / 2) * 0.35 - 0.2 * np.exp(-u * u / 2)
    brushed = 0.06 * _stretched(*x.shape, 3, max(2, int(flen / 2)), rng)
    metal = np.array(rng.choices([(200, 200, 196), (212, 178, 95), (150, 160, 170), (175, 60, 55)],
                                 weights=[6, 3, 1, 1])[0], np.float32)
    shine = np.clip(env * (1 + grooves + brushed), 0.05, 1.6)
    ferrule = metal * shine[..., None] + 60 * window[..., None]
    # a thin shadowed lip where the metal is crimped onto the paint
    ferrule *= (1 - 0.35 * np.exp(-((x - f0) / (0.03 * unit)) ** 2))[..., None]
    in_ferrule = (x > f0) & (x < f1)
    rgb = np.where(in_ferrule[..., None], ferrule, rgb)

    # the eraser: matte rubber, worn down at a slant and grey with graphite at its tip
    rubber_len = n - f1
    slant = rng.uniform(-0.6, 0.6)
    worn = rubber_len * rng.uniform(0.3, 0.5)
    tail = np.clip((x - (n - worn) - slant * y) / worn, 0, 1)
    half = r * 0.95 * np.sqrt(np.clip(1 - tail ** 2, 0, 1))
    colour = np.array(rng.choice([(214, 146, 140), (200, 128, 126), (222, 168, 150)]), np.float32)
    matte = 0.5 + 0.38 * np.clip(np.cos(theta - tilt), 0, 1) + 0.1 * np.cos(theta)
    speckle = 1 + 0.035 * _fine(*x.shape, rng, 0.6) + 0.04 * smooth_noise(x.shape, 3, rng)
    rubber = colour * (matte * speckle)[..., None]
    grime = np.clip(tail ** 0.7 * (0.55 + 0.3 * smooth_noise(x.shape, 4, rng)), 0, 0.8)
    rubber = rubber * (1 - grime[..., None]) + np.array((128, 118, 118), np.float32) * grime[..., None]
    rubber *= (1 - 0.3 * np.exp(-np.maximum(x - f1, 0) / (0.07 * unit)))[..., None]   # in the ferrule's shadow
    is_rubber = x >= f1
    rgb = np.where(is_rubber[..., None], rubber, rgb)
    alpha = np.where(is_rubber, _smoothstep(half - np.abs(y), -0.7, 0.7), alpha)
    return rgb, alpha


def _pen(rng, unit):
    y, x, d, h, n = _stick(rng, unit, rng.uniform(13, 15), 0.9)
    colour = np.array(rng.choice([(30, 50, 140), (25, 25, 30), (235, 235, 235), (180, 30, 35)]), np.float32)
    tip = 1.4 * unit
    half = np.where(x < tip, d / 2 * (0.25 + 0.75 * np.clip(x / tip, 0, 1)), d / 2)
    alpha = _smoothstep(half - np.abs(y), -0.7, 0.7)
    roll = np.clip(np.cos(np.pi * y / (2 * half + 1e-3)), 0, 1)
    shade = 0.45 + 0.65 * roll + 0.5 * np.exp(-((y + d * 0.18) / (d * 0.07)) ** 2)
    rgb = colour * shade[..., None]
    metal = np.array((175, 175, 180), np.float32) * shade[..., None]
    rgb = np.where((x < tip)[..., None], metal, rgb)
    # the cap's clip runs along the top
    clip = (x > n - 5.5 * unit) & (x < n - 0.6 * unit) & (np.abs(y + d * 0.55) < d * 0.13)
    rgb = np.where(clip[..., None], metal * 1.1, rgb)
    alpha = np.maximum(alpha, clip.astype(np.float32))
    return _rgba(rgb, alpha), 1.3


def _mug(rng, unit):
    """A mug seen from above: a rounded rim, the inside wall falling into shadow down to
    the coffee (or the bottom), which sits off-centre because the camera is not straight
    above it, and a rounded handle."""
    r = rng.uniform(3.8, 4.6) * unit
    wall = 0.45 * unit
    size = int(2 * r + 3.0 * unit)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = r + 6
    dist = np.hypot(xx - cx, yy - cy)
    ang = np.arctan2(yy - cy, xx - cx)
    glaze = np.array(rng.choice([(235, 232, 225), (60, 90, 140), (180, 60, 50), (90, 90, 95), (220, 200, 120)]),
                     np.float32)
    light = rng.uniform(0, 2 * math.pi)
    inner_r = r - wall
    # rim: a rounded lip, brightest on its crest and on the side facing the light
    across = np.clip((dist - inner_r) / wall, 0, 1)
    crest = np.sin(np.pi * across)
    rim = glaze * (0.75 + 0.25 * crest + 0.1 * np.cos(ang - light))[..., None]
    rim += 120 * np.exp(-((across - 0.35) / 0.12) ** 2)[..., None] * np.clip(np.cos(ang - light), 0, 1)[..., None]
    # inside: the wall seen at a slant, dark at the far side, down to the liquid
    off = rng.uniform(0.04, 0.12) * r
    ox, oy = cx + off * math.cos(light + math.pi), cy + off * math.sin(light + math.pi)
    level = inner_r * rng.uniform(0.82, 0.94)
    ld = np.hypot(xx - ox, yy - oy)
    wall_shade = 0.35 + 0.35 * np.clip((dist - ld) / (2 * off + 1) + 0.5, 0, 1)
    inner = glaze * wall_shade[..., None]
    if rng.random() < 0.6:
        liquid = np.array(rng.choice([(55, 35, 20), (120, 80, 50), (70, 45, 25)]), np.float32)
        surface = liquid * (1 + 0.08 * smooth_noise((size, size), 4, rng))[..., None]
        # a soft reflection of the window on the coffee, and a dark meniscus at its edge
        hx, hy = ox + 0.35 * level * math.cos(light), oy + 0.35 * level * math.sin(light)
        surface += 90 * np.exp(-(((xx - hx) / (0.25 * level)) ** 2 + ((yy - hy) / (0.12 * level)) ** 2))[..., None]
        surface *= (1 - 0.35 * np.exp(-((ld - level) / 3) ** 2))[..., None]
        inner = np.where((ld < level)[..., None], surface, inner)
    rgb = np.where((dist < inner_r)[..., None], inner, rim)
    alpha = _smoothstep(r - dist, -0.7, 0.7)
    # the handle: a rounded loop on one side
    hcx, hr, ht = cx + r + 0.9 * unit, 1.3 * unit, 0.42 * unit
    hd = np.hypot(xx - hcx, (yy - cy) * 1.15)
    loop = _smoothstep(ht / 2 - np.abs(hd - hr), -0.7, 0.7) * (xx > cx + r - 0.3 * unit)
    roll = np.clip(np.cos(np.pi * (hd - hr) / ht), 0, 1)
    handle = glaze * (0.6 + 0.45 * roll)[..., None]
    rgb = np.where((loop > alpha)[..., None], handle, rgb)
    alpha = np.maximum(alpha, loop)
    rgb *= (1 + 0.03 * smooth_noise((size, size), 6, rng))[..., None]
    return _rgba(rgb, alpha), 3.0


def _crumbs(rng, unit):
    size = int(rng.uniform(3, 6) * unit)
    rgb = np.zeros((size, size, 3), np.float32)
    alpha = np.zeros((size, size), np.float32)
    for _ in range(rng.randint(6, 30)):
        s = rng.randint(10, 34)
        m = _blob(rng, s, s * rng.uniform(0.12, 0.32), 0.5)
        x, y = rng.randint(0, size - s), rng.randint(0, size - s)
        colour = np.array(rng.choice([(200, 160, 100), (150, 100, 55), (225, 200, 150), (110, 70, 40)]), np.float32)
        # lit from one side, with a porous surface
        gy, gx = np.gradient(_blur_arr(m, 1.5))
        lit = 0.85 + 2.5 * (-gx - gy) + 0.12 * _np(rng).normal(0, 1, (s, s))
        region = alpha[y:y + s, x:x + s]
        rgb[y:y + s, x:x + s] = np.where((m > region)[..., None], colour * np.clip(lit, 0.5, 1.4)[..., None],
                                         rgb[y:y + s, x:x + s])
        np.maximum(region, m, out=region)
    return _rgba(rgb, alpha), 0.3


def _bevel(h, w, width, rng):
    """Shading of a block's top face whose edges round off: lit edges facing the
    light, shaded ones away from it, plus the distance to the nearest edge."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    left, right, top, bottom = xx, w - 1 - xx, yy, h - 1 - yy
    edge = np.minimum(np.minimum(left, right), np.minimum(top, bottom))
    ramp = 1 - _smoothstep(edge, 0, width)
    lit = np.where(np.minimum(left, top) <= np.minimum(right, bottom), 1.0, -1.0)
    return 1 + 0.18 * lit * ramp, edge


def _book(rng, unit):
    w, h = int(rng.uniform(14, 20) * unit), int(rng.uniform(19, 25) * unit)
    depth = rng.uniform(0.6, 2.5)                       # how thick the book is, in cm
    thick = max(2, int(depth * unit * rng.uniform(0.12, 0.3)))   # how much of the page edge the camera sees
    cover = np.array(rng.choice([(150, 40, 40), (40, 60, 110), (40, 100, 80), (210, 190, 140), (30, 30, 35)]),
                     np.float32)
    shade, edge = _bevel(h, w, 0.25 * unit, rng)
    # cloth or paper board: a fine weave, a few scuffs, the corners rubbed pale
    cloth = 1 + 0.05 * _fine(h, w, rng, 0.7) + 0.04 * smooth_noise((h, w), 4, rng)
    scuff = _smoothstep(smooth_noise((h, w), 8, rng), 0.75, 0.95) * 0.12
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    corner = np.zeros((h, w), np.float32)
    for cx, cy in ((0, 0), (w, 0), (0, h), (w, h)):
        corner = np.maximum(corner, np.exp(-np.hypot(xx - cx, yy - cy) / (0.4 * unit)))
    top = cover * (shade * cloth)[..., None]
    top = top + (255 - top) * np.clip(scuff + 0.35 * corner, 0, 1)[..., None]
    top[:, :int(0.3 * unit)] *= 0.82                  # the spine's hinge
    # the block of pages seen along one edge, under the cover's overhang
    py = np.arange(thick, dtype=np.float32)[:, None]
    pages = 228 * (0.9 + 0.05 * np.sin(py * 2.3) + 0.03 * _fine(thick, w, rng, 0.5))
    pages = pages * np.clip(0.75 + py / max(thick, 1) * 0.3, 0, 1)
    page_rgb = pages[..., None] * np.array((1.0, 0.98, 0.92), np.float32)
    rgb = np.concatenate([top, page_rgb], axis=0)
    alpha = np.ones((h + thick, w), np.float32)
    alpha[h:, :int(0.15 * unit)] = 0                  # the pages sit inside the cover
    alpha[h:, w - int(0.15 * unit):] = 0
    return _rgba(rgb, alpha), 1.0 + depth


def _eraser(rng, unit):
    w, h = int(rng.uniform(3.5, 5) * unit), int(rng.uniform(1.6, 2.2) * unit)
    colour = np.array(rng.choice([(240, 240, 235), (235, 160, 160), (120, 160, 210)]), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade, edge = _bevel(h, w, 0.2 * unit, rng)
    # the end that has been used is rounded off and grey with graphite
    used = rng.random() < 0.7
    rounded = np.hypot(np.maximum(xx - (w - 0.5 * h), 0), yy - h / 2) if used else None
    alpha = _smoothstep(edge, -0.5, 1.5)
    if used:
        alpha = np.minimum(alpha, _smoothstep(h / 2 - rounded, -0.7, 0.7))
    dirt = 1 - (0.3 * np.clip(0.5 + smooth_noise((h, w), 3, rng), 0, 1) * _smoothstep(xx / w, 0.55, 1.0) if used
                else 0)
    rgb = colour * (shade * dirt * (1 + 0.03 * _fine(h, w, rng, 0.8)))[..., None]
    return _rgba(rgb, alpha), 1.0


def _shift(a, dx, dy):
    """a moved by (dx, dy) pixels; what moves in from outside is empty."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def _place(rng, ow, oh, fw, fh, reach=0.2):
    """Centre for an object near a random edge of the frame, partly outside it;
    reach is how far past the edge (as a share of its size) its centre may lie."""
    side = rng.choice(["top", "bottom", "left", "right"])
    if side in ("top", "bottom"):
        cx = rng.uniform(0, fw)
        cy = rng.uniform(-reach * oh, 0.35 * oh)
        cy = cy if side == "top" else fh - cy
    else:
        cy = rng.uniform(0, fh)
        cx = rng.uniform(-reach * ow, 0.35 * ow)
        cx = cx if side == "left" else fw - cx
    return cx, cy


def add_clutter(img, page_alpha, rng, shadow, unit=55.0):
    """Lay a few objects on the table around the sheet. img: the table (h x w x 3),
    page_alpha: where the sheet will be, shadow: (dx, dy) the sheet's shadow offset,
    unit: photo pixels per centimetre. Returns (image, items, object mask)."""
    fh, fw = page_alpha.shape
    n = rng.choices([0, 1, 2, 3], weights=[40, 35, 20, 5])[0]
    items, out = [], img
    mask = np.zeros((fh, fw), np.float32)
    keep_off = gaussian_filter(page_alpha, 6) > 0.002          # the sheet plus a small gap
    make = {"pencil": _pencil, "pen": _pen, "mug": _mug, "crumbs": _crumbs, "book": _book, "eraser": _eraser}
    for _ in range(n):
        kind = rng.choices(list(CLUTTER), weights=list(CLUTTER.values()))[0]
        patch, height = make[kind](rng, unit)
        big = kind == "book"
        # a book lies roughly square to the table edge and mostly out of the picture
        angle = rng.choice([0, 90, 180, 270]) + rng.uniform(-12, 12) if big else rng.uniform(0, 360)
        im = Image.fromarray(patch, "RGBA").rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        obj = np.asarray(im, np.float32)
        oh, ow = obj.shape[:2]
        for _try in range(10):
            cx, cy = _place(rng, ow, oh, fw, fh, reach=0.48 if big else 0.2)
            x0, y0 = int(cx - ow / 2), int(cy - oh / 2)
            fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(fw, x0 + ow), min(fh, y0 + oh)
            if fx1 - fx0 < 8 or fy1 - fy0 < 8:
                continue
            a = obj[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0, 3] / 255
            if a.sum() < (0.04 if big else 0.15) * (obj[..., 3] / 255).sum():
                continue                                       # mostly outside the frame
            if ((a > 0.02) & keep_off[fy0:fy1, fx0:fx1]).any() or (mask[fy0:fy1, fx0:fx1] * a > 0.05).any():
                continue
            break
        else:
            continue
        if out is img:
            out = img.copy()
        full = np.zeros((fh, fw), np.float32)
        full[fy0:fy1, fx0:fx1] = a
        # the shadow falls the same way as the sheet's, longer for taller things
        sx, sy = shadow[0] * height, shadow[1] * height
        cast = _shift(full, int(round(sx)), int(round(sy)))
        cast = gaussian_filter(cast, 3 + 2 * height) * (1 - full)
        # and right where it touches the table, a tight dark contact shadow
        contact = gaussian_filter(_shift(full, int(np.sign(sx) * 2), int(np.sign(sy) * 2)), 1.6) * (1 - full)
        out *= (1 - np.clip(0.45 * cast + 0.5 * contact, 0, 0.85))[..., None]
        region = out[fy0:fy1, fx0:fx1]
        rgb = obj[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0, :3].copy()
        # the table lights the object's shaded side with its own colour
        around = region[a < 0.05]
        if around.size:
            table = around.reshape(-1, 3).mean(axis=0)
            dark = 1 - rgb.mean(axis=2, keepdims=True) / 255
            rgb += 0.18 * dark * (table - rgb)
        region[:] = region * (1 - a[..., None]) + rgb * a[..., None]
        mask = np.maximum(mask, full)
        items.append({"kind": kind, "center": [round(cx), round(cy)], "angle": round(angle)})
    return out, items, mask
