"""The writer's hand: break the letter into rows (left-to-right or right-to-left)
and draw every piece of it with its own deformation, the corrections the writer
makes on the way, and the doodles around it."""
import math
import os
import unicodedata

import numpy as np
from PIL import Image, ImageFilter

from . import marks
from .fonts import MID_CHAR, RTL, SIZE_PROBES, WORD_LEVEL, char_script, covers, fallback_font
from .letterforms import LetterSources, add_crossbar, sample_letterforms
from .pen.pen import draw as pen_draw
from .pen.pen import sample_pen_writer
from .pen.skeleton import strokes_for
from .shaping import get_font

W, H = 1700, 2200          # page, roughly A4 at 200 dpi
LEFT_MARGIN = 230
BOTTOM_LIMIT = H - 90

PEN_HAND_SHARE = 0.7

# letters young children often write mirrored; the ground truth stays unmirrored
MIRRORABLE = set("sSzZjJNdb2379")

# CJK characters fill their whole square, unlike Latin letters with ascenders/descenders
SCRIPT_HEIGHT = {"han": 0.72, "japanese": 0.72, "hangul": 0.8}


class LayoutOverflow(Exception):
    pass


def bilinear(src, u, v):
    """Sample src (H, W[, C]) at float coords; outside the image reads as 0."""
    h, w = src.shape[:2]
    inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    u0 = np.clip(u, 0, w - 2); v0 = np.clip(v, 0, h - 2)
    x0 = u0.astype(int); y0 = v0.astype(int)
    fx = u0 - x0; fy = v0 - y0
    if src.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]; inside = inside[..., None]
    out = (src[y0, x0] * (1 - fx) * (1 - fy) + src[y0, x0 + 1] * fx * (1 - fy)
           + src[y0 + 1, x0] * (1 - fx) * fy + src[y0 + 1, x0 + 1] * fx * fy)
    return out * inside


def make_writer(rng):
    """One child's hand: fixed for the whole letter, so it reads as one person."""
    return {
        "mess": round(rng.uniform(0.2, 1.0), 3),
        "slant": round(rng.uniform(-4, 4), 2),
        "sx": round(rng.uniform(0.85, 1.2), 3),        # narrow or wide letters
        "sy": round(rng.uniform(0.9, 1.1), 3),
        "weight": round(rng.uniform(-0.8, 1.5), 3),    # light touch or pressing hard
        "spacing": round(rng.uniform(0.92, 1.12), 3),
        "mirror_p": rng.choice([0, 0, 0, 0.04, 0.1]),
        "retrace_p": round(rng.uniform(0, 0.06), 3),
        "blob_p": round(rng.uniform(0, 0.04), 3),
        # most letters are drawn by the simulated pen; the rest by distorting font glyphs
        "hand": "pen" if rng.random() < PEN_HAND_SHARE else "glyph",
        "pen": sample_pen_writer(rng, rng.random()),
        "letterforms": sample_letterforms(rng),
        # spacing and size: some writers leave wide gaps, some barely any; letters
        # grow or shrink along a row and down the page; the last word gets crammed in
        "gap_mean": round(rng.uniform(1.0, 2.0), 3),
        "gap_sd": round(rng.uniform(0.08, 0.4), 3),
        "size_drift": round(rng.choice([0, 0.03, 0.06, 0.09]), 3),
        "size_trend": round(rng.uniform(-0.12, 0.12), 3),
        "cap_scale": round(rng.uniform(0.85, 1.2), 3),
        "bounce": round(rng.uniform(0.5, 1.6), 3),
        "squeeze": rng.choice([0, 0, 0.06, 0.12]),
        # corrections made while writing, and marks that are not text
        "fix_p": rng.choice([0, 0, 0.01, 0.025, 0.05]),
        "cross_style": rng.choice(["strike", "double", "loops", "fill"]),
        "underline_p": rng.choice([0, 0, 0, 0.015, 0.04]),
        "doodles": rng.choices([0, 1, 2, 3, 5], weights=[50, 22, 14, 9, 5])[0],
        "signoff_p": rng.choice([0, 0, 0.3]),
        # how this writer's pen fades: how often it runs dry, and how faint it gets
        # (mostly a little; now and then nearly gone, which is worth having too)
        "dry_rate": rng.choice([0, 0.5, 1, 1, 2, 4]),
        "dry_floor": rng.choices([0.7, 0.5, 0.3], weights=[5, 3, 1])[0],
    }


# writers made before these existed draw as they did
HAND_DEFAULTS = {"gap_mean": 1.45, "gap_sd": 0.2, "size_drift": 0, "size_trend": 0, "cap_scale": 1.0, "bounce": 1.0,
                 "squeeze": 0, "fix_p": 0, "cross_style": None, "underline_p": 0, "doodles": 0, "signoff_p": 0,
                 "dry_rate": 1, "dry_floor": 0.5}

# what the writer holds: share of letters, nib width (pen hand) and weight (glyph hand)
# relative to a ballpoint, opacity range, final softening, how often it runs dry, colours,
# and how much bigger people write with it (a thick pen makes small writing illegible)
PEN_KINDS = {
    "ballpoint": {"share": 34, "nib": 1.0, "weight": 0.0, "opacity": (0.75, 1.0), "blur": 0.7, "dry": 0.0012,
                  "colours": [(28, 40, 110), (20, 20, 25), (60, 30, 120), (150, 30, 40), (20, 90, 50)]},
    "gel": {"share": 14, "nib": 1.1, "weight": 0.3, "opacity": (0.92, 1.0), "blur": 0.6, "dry": 0.0006,
            "colours": [(15, 15, 20), (25, 35, 140), (120, 30, 140), (200, 40, 110), (0, 110, 120), (30, 120, 60)]},
    "felt": {"share": 12, "size": 1.05, "nib": 1.5, "weight": 0.8, "opacity": (0.85, 1.0), "blur": 1.1, "dry": 0.001,
             "colours": [(20, 20, 25), (30, 50, 160), (190, 30, 40), (30, 130, 60), (110, 40, 150), (230, 110, 20)]},
    "marker": {"share": 4, "size": 1.15, "nib": 1.7, "weight": 0.6, "opacity": (0.9, 1.0), "blur": 1.0, "dry": 0.0,
               "colours": [(20, 20, 25), (30, 60, 170), (200, 30, 40), (20, 140, 70), (150, 50, 170)]},
    "pencil": {"share": 28, "nib": 0.9, "weight": -0.2, "opacity": (0.6, 0.9), "blur": 0.6, "dry": 0.0,
               "colours": [(75, 75, 80), (75, 75, 80), (85, 82, 80)]},
    "crayon": {"share": 8, "size": 1.12, "nib": 1.9, "weight": 1.1, "opacity": (0.7, 0.95), "blur": 0.5, "dry": 0.0,
               "colours": [(210, 40, 40), (40, 90, 200), (40, 150, 60), (240, 140, 30), (140, 60, 170),
                           (60, 40, 30), (230, 80, 140)]},
}


def choose_pen(rng):
    kind = rng.choices(list(PEN_KINDS), weights=[k["share"] for k in PEN_KINDS.values()])[0]
    return {"type": kind, "colour": rng.choice(PEN_KINDS[kind]["colours"])}


def pen_kind(pen):
    """The kind's settings; "pen" in older labels was a ballpoint."""
    return PEN_KINDS.get(pen["type"], PEN_KINDS["ballpoint"])


def ink_grain(kind, rng):
    """Where the paper's tooth breaks up the line: graphite fine and even, crayon
    wax coarse and patchy. None for inks."""
    nr = np.random.default_rng(rng.randint(0, 2**31))
    if kind == "pencil":
        return np.clip(nr.normal(0.8, 0.25, (H, W)), 0, 1).astype(np.float32)
    if kind == "crayon":
        coarse = Image.fromarray(nr.normal(0, 1, (H // 6, W // 6)).astype(np.float32), "F")
        coarse = np.asarray(coarse.resize((W, H), Image.Resampling.BICUBIC))
        return np.clip(nr.normal(0.8, 0.35, (H, W)) + 0.25 * coarse, 0, 1).astype(np.float32)
    return None


# ---------------------------------------------------------------- text structure

def is_mark(ch):
    return unicodedata.category(ch).startswith("M") or ch in "‍‌️"


def clusters(text):
    """Base character plus the marks and joiners that belong to it."""
    out = []
    for ch in text:
        if out and (is_mark(ch) or out[-1].endswith("‍")):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def units_of(chars):
    """Drawing units of a word, as [(text, crossed)]: whole runs for scripts whose
    letters join or reshape (split only where a crossing-out starts or ends, so
    the scribble covers exactly the crossed letters), otherwise one cluster at a time."""
    text = "".join(c for c, _ in chars)
    if any(char_script(c) in WORD_LEVEL for c in text):
        runs = []
        for ch, crossed in chars:
            if runs and (runs[-1][1] == crossed or is_mark(ch)):
                runs[-1] = (runs[-1][0] + ch, runs[-1][1])
            else:
                runs.append((ch, crossed))
        return runs
    units, i = [], 0
    for cl in clusters(text):
        crossed = any(x for _, x in chars[i:i + len(cl)])
        units.append((cl, crossed))
        i += len(cl)
    return units


def direction(text):
    """'R' for right-to-left words, 'L' for words with other letters, 'N' for digits/punctuation."""
    scripts = {char_script(c) for c in text} - {None}
    if scripts & RTL:
        return "R"
    return "L" if scripts else "N"


def visual_order(dirs, rtl_para):
    """Left-to-right display order of a row's words (word-level bidi): runs of the
    paragraph's opposite direction keep their own order inside the row."""
    n = len(dirs)
    own, other = ("R", "L") if rtl_para else ("L", "R")
    d = list(dirs)
    for i in range(n):
        if d[i] == "N":
            prev = next((dirs[j] for j in range(i - 1, -1, -1) if dirs[j] != "N"), None)
            nxt = next((dirs[j] for j in range(i + 1, n) if dirs[j] != "N"), None)
            d[i] = other if prev == other and nxt == other else own
    order = list(range(n))[::-1] if rtl_para else list(range(n))
    i = 0
    while i < n:
        if d[order[i]] == ("L" if rtl_para else "R"):
            j = i
            while j < n and d[order[j]] == d[order[i]]:
                j += 1
            order[i:j] = order[i:j][::-1]
            i = j
        else:
            i += 1
    return order


# ---------------------------------------------------------------- drawing

def draw_unit(layer, text, x, baseline, font, ink, writer, mess, rng, grain, crossbar=False, sx_scale=1.0, skips=0.0):
    """Draw one unit (a character, or a whole word for joining scripts) with its
    pen origin at (x, baseline), deformed so that no two copies match.
    With the pen hand the glyph's skeleton is redrawn by the simulated pen;
    if tracing gives nothing for a glyph with ink, the font glyph is used.
    sx_scale narrows a letter crammed into the end of a row; skips > 0 breaks
    the line where a drying ballpoint stops laying down ink.
    Returns (drawn mirrored, fell back to the font glyph, page box of the ink
    drawn as (x0, y0, x1, y1), or None if nothing visible was drawn)."""
    arr, ox, by = font.render(text)
    h, w = arr.shape
    rows = np.nonzero(arr.max(axis=1) > 0)[0]
    cols = np.nonzero(arr.max(axis=0) > 0)[0]
    if not len(rows):
        return False, False, None
    pen_drawn = fell_back = False
    if writer.get("hand") == "pen":
        strokes, _, _ = strokes_for(font.path, text, font.size)
        if strokes:
            arr, pen_drawn = pen_draw(strokes, arr.shape, font.size, writer["pen"], rng), True
        else:
            fell_back = True
    if crossbar:                                     # this writer crosses their 7s (or z, or 0)
        arr = add_crossbar(np.array(arr, np.float32), text, font.size)
    cx, cy = (cols[0] + cols[-1]) / 2, (rows[0] + rows[-1]) / 2

    # per-unit affine: rotation, stretch, shear (and sometimes a mirror)
    ang = math.radians(writer["slant"] + rng.gauss(0, 2.2 * mess))
    sx = writer["sx"] * sx_scale * (1 + rng.gauss(0, 0.06 * mess))
    sy = writer["sy"] * (1 + rng.gauss(0, 0.06 * mess))
    mirrored = text in MIRRORABLE and rng.random() < writer["mirror_p"]
    if mirrored:
        sx = -sx
    shear = rng.gauss(0, 0.08 * mess)
    M = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) @ np.array([[sx, shear], [0, sy]])
    Mi = np.linalg.inv(M)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # stretched about its centre, then moved so it still starts at the pen
    # (the layout already advanced by width * sx)
    dx, dy = xx - (ox + (cx - ox) * abs(sx)), yy - cy
    u = Mi[0, 0] * dx + Mi[0, 1] * dy + cx
    v = Mi[1, 0] * dx + Mi[1, 1] * dy + cy

    # elastic wobble: a smooth random displacement field bends the strokes
    r = np.random.default_rng(rng.randint(0, 2**31))
    amp = font.size * 0.05 * mess
    grid = (4, max(4, round(4 * w / h)))
    for coords in (u, v):
        coarse = Image.fromarray(r.normal(0, 1, grid).astype(np.float32), "F")
        coords += np.asarray(coarse.resize((w, h), Image.Resampling.BICUBIC)) * amp
    out = bilinear(arr, u, v)
    if skips > 0:
        # a dry ballpoint skips: patches along the strokes where the ball laid down nothing
        cells = Image.fromarray(r.normal(0, 1, (max(2, h // 6), max(2, w // 6))).astype(np.float32), "F")
        n = np.asarray(cells.resize((w, h), Image.Resampling.BICUBIC))
        out = out * np.clip((n + 1.6 - 1.8 * skips) / 0.5, 0.15, 1)

    # stroke weight: re-threshold a blurred glyph at a lower/higher level
    # (the pen sets its own width and pressure, and thresholding would flatten its tones)
    wt = writer["weight"] + rng.gauss(0, 0.4 * mess)
    if not pen_drawn:
        blurred = np.asarray(Image.fromarray((out * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
        level = 0.5 - 0.12 * wt
        thick = np.clip((blurred - level) / 0.22 + 0.5, 0, 1)
        # a light touch fades thin strokes but must not erase them (i-dots, å rings, ø bars)
        out = np.maximum(thick, out * 0.75)

    # went over the letter twice
    if rng.random() < writer["retrace_p"] * (0.5 + mess):
        out = np.maximum(out, np.roll(out, (rng.randint(-3, 3), rng.randint(1, 3)), axis=(0, 1)) * 0.8)
    # pen blob where a stroke starts
    if grain is None and rng.random() < writer["blob_p"]:
        ys, xs = np.nonzero(out > 0.5)
        if len(ys):
            k = rng.randrange(len(ys))
            rad = rng.uniform(2, 4.5)
            out = np.maximum(out, np.clip(1.5 - np.hypot(xx - xs[k], yy - ys[k]) / rad, 0, 1))

    if grain is not None:
        gx, gy = rng.randint(0, max(0, W - w)), rng.randint(0, max(0, H - h))
        g = grain[gy:gy + h, gx:gx + w]
        out[:g.shape[0], :g.shape[1]] *= g
    colour = Image.new("RGBA", (w, h), ink)
    alpha = (out * ink[3]).astype(np.uint8)
    colour.putalpha(Image.fromarray(alpha))
    px, py = int(round(x - ox)), int(round(baseline - by))
    ys, xs = np.nonzero(alpha > 8)
    ink_box = (px + xs.min(), py + ys.min(), px + xs.max() + 1, py + ys.max() + 1) if len(ys) else None
    if px < 0 or py < 0 or px + w > W or py + h > H:
        colour = colour.crop((max(0, -px), max(0, -py), min(w, W - px), min(h, H - py)))
        px, py = max(px, 0), max(py, 0)
    layer.alpha_composite(colour, (px, py))
    return mirrored, fell_back, ink_box


def cross_strokes(x0, x1, y, h, rng, style=None):
    """Strokes that cross out x0..x1 around height y (the middle of the letters), in the
    writer's own way if style is given: strike, double, loops or fill. Drawn by the
    pen, so they wobble and carry the same ink as the writing."""
    style = style or rng.choice(["strike", "double", "loops"])
    strokes = []
    if style in ("strike", "double"):
        # through the letters' middle: a line low enough to read as an underline would mislead
        for k in range(1 if style == "strike" else 2):
            yy = y + rng.uniform(-0.15, 0.15) * h + (k - 0.5 * (style == "double")) * h * 0.4
            xa, xb = x0 - rng.uniform(0, 10), x1 + rng.uniform(0, 12)
            n = max(3, int((xb - xa) / 25))
            xs = np.linspace(xa, xb, n)
            ys = yy + np.linspace(rng.uniform(-4, 4), rng.uniform(-6, 6), n) + np.random.default_rng(
                rng.randint(0, 2**31)).normal(0, 1.2, n)
            strokes.append(np.stack([xs, ys], axis=1))
    else:
        # back-and-forth: loose loops in two passes, or tight zigzags until the word is a dark mass
        fill = style == "fill"
        for _ in range(3 if fill else 2):
            pts, x, up = [], x0 - rng.uniform(0, 8), rng.random() < 0.5
            while x < x1 + 6:
                amp = rng.uniform(0.35, 0.9) if fill else rng.uniform(0.4, 1.1)
                pts.append((x, y + (-1 if up else 1) * h * amp + rng.uniform(-3, 3)))
                x += h * rng.uniform(0.12, 0.3) if fill else rng.uniform(4, 14)
                up = not up
            if len(pts) > 1:
                strokes.append(np.array(pts, np.float64))
    return strokes


# ---------------------------------------------------------------- the letter

def union(box, other):
    return [min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])]


def page_slope(rng, kind):
    """How much a writer's rows climb or sink across the page. One value for the
    whole letter, so rows stay parallel; children follow ruled lines closely
    and drift more on plain paper."""
    return rng.uniform(-0.02, 0.02) if kind == "plain" else rng.uniform(-0.004, 0.004)


def row_drift(rng, kind, gap, slope):
    """Vertical offset of a row's baseline at x (px from the left margin): the
    page's shared slope plus this row's own wave and tilt, which stay within
    12% of the line gap so neighbouring rows cannot run into each other."""
    loose = 1.6 if kind == "plain" else 1.0
    amp, phase = rng.uniform(3, 9) * loose, rng.uniform(0, 2 * math.pi)
    tilt = rng.uniform(-0.004, 0.004) * loose
    limit = 0.12 * gap

    def drift(x):
        own = amp * math.sin(phase + x / 180) + tilt * x
        return slope * x + max(-limit, min(limit, own))
    return drift


def unit_text(units, deletions=False):
    """Visible text of a run of units; with deletions, crossed-out stretches kept as ~~...~~."""
    s, open_ = "", False
    for t, crossed, *_ in units:
        if crossed and not deletions:
            continue
        if deletions and crossed != open_:
            s += "~~"
            open_ = crossed
        s += t
    return s + ("~~" if open_ else "")


def row_text(items, deletions=False):
    """A row's visible text in logical (reading) order: crossed-out units left out
    (or marked ~~...~~ with deletions), a space wherever the row had a word gap."""
    out = ""
    for it in items:
        out += unit_text(it["units"], deletions)
        if it.get("space", it["gap"]):
            out += " "
    return " ".join(out.split())


def font_sizes(path, script, text_height):
    """Fonts differ a lot in proportions (some have lowercase as tall as caps);
    scale each so the probe text's full height matches the target."""
    up, down = get_font(path, 100).extent(SIZE_PROBES.get(script, SIZE_PROBES["latin"]))
    base = max(20, int(text_height / ((up + down) / 100)))
    return base, list(range(int(base * 0.9), int(base * 1.1) + 1))


# ---------------------------------------------------------------- corrections

FIXES = ["false_start", "overwrite", "caret", "ghost"]
INSERT_SCALE = 0.6            # a word squeezed in above the line is written smaller
LOOKALIKE = {"a": "o", "o": "a", "e": "c", "c": "e", "i": "l", "l": "i", "n": "m", "m": "n",
             "u": "v", "v": "u", "b": "d", "d": "b", "p": "q", "q": "p", "h": "n", "r": "n"}


def misspell(cls, rng):
    """A wrong first go at a word (a list of clusters): broken off, two letters
    swapped, one left out or one doubled."""
    n = len(cls)
    op = rng.choice(["stop", "swap", "drop", "double"])
    if op == "stop":
        return cls[:rng.randint(1, n - 1)]
    i = rng.randrange(n - 1)
    if op == "swap" and cls[i] != cls[i + 1]:
        return cls[:i] + [cls[i + 1], cls[i]] + cls[i + 2:]
    if op == "drop":
        return cls[:i] + cls[i + 1:]
    return cls[:i + 1] + [cls[i]] + cls[i + 1:]


def pad_box(box, pad):
    return [max(0, int(box[0]) - pad), max(0, int(box[1]) - pad),
            min(W, int(math.ceil(box[2])) + pad), min(H, int(math.ceil(box[3])) + pad)]


# ---------------------------------------------------------------- the letter

def write_text(lines, font_path, script, paper, pen, writer, rng):
    """Draw the letter onto a transparent layer. Raises LayoutOverflow if it runs off the page."""
    gap, top = paper["line_gap"], paper["top"]
    kind = pen_kind(pen)
    text_height = gap * min(0.9, rng.uniform(0.6, 0.85) * kind.get("size", 1.0)) * SCRIPT_HEIGHT.get(script, 1.0)
    base_size, _ = font_sizes(font_path, script, text_height)
    base_font = get_font(font_path, base_size)
    xh = base_font.extent(MID_CHAR.get(script, "x"))[0]
    space = base_font.advance(" ") or base_size * 0.3
    # a wide nib spreads ink past each letter's advance: words need more room to stay apart
    space += 0.6 * writer["pen"]["nib"] * pen_kind(pen)["nib"] * base_size / 100
    grain = ink_grain(pen["type"], rng)
    insert_scale = min(0.7, INSERT_SCALE * kind.get("size", 1.0) ** 2)
    # the hand as this pen draws it: a marker's line is wider than a ballpoint's
    hand = {**HAND_DEFAULTS, **writer}
    hand["weight"] = writer["weight"] + kind["weight"]
    hand["pen"] = dict(writer["pen"], nib=writer["pen"]["nib"] * kind["nib"])
    advance = writer["sx"] * writer["spacing"]
    rtl_letter = script in RTL
    margin_l = LEFT_MARGIN if not rtl_letter else rng.randint(120, 220)
    margin_r = W - rng.randint(120, 220) if not rtl_letter else W - LEFT_MARGIN
    avail = margin_r - margin_l

    fallbacks = {}
    forms = writer.get("letterforms") or {"mix": 0, "slip": 0, "crossed": [], "big_lower_p": 0}
    donors = [os.path.join(os.path.dirname(font_path), n) for n in writer.get("donors", [])]
    sources = LetterSources(font_path, donors, forms, base_size, script)

    def font_for(text):
        """The letter's font, or for a character it lacks, the best font that has it."""
        if covers(font_path, text):
            return font_path
        if text not in fallbacks:
            fallbacks[text] = fallback_font(text, os.path.dirname(font_path), script) or font_path
        return fallbacks[text]

    def new_row(rtl, indent):
        return {"items": [], "used": 0.0, "rtl": rtl, "indent": indent, "phase": rng.uniform(0, 2 * math.pi)}

    rows = []
    row = None

    def measure(text, mess):
        """Size and advance of one unit, and how it will be drawn: (font, text drawn, size).
        Deciding the letter's form here keeps measuring and drawing in step. The size
        follows the writer: a slow swell along the row, growing or shrinking down the page."""
        f = 1 + hand["size_trend"] * min(1.0, len(rows) / 15) \
            + hand["size_drift"] * math.sin(row["phase"] + row["used"] / 260)
        if text.isupper() and text.lower() != text:
            f *= hand["cap_scale"]
        size = int(round(base_size * f + rng.gauss(0, base_size * 0.03)))
        size = min(max(size, int(base_size * 0.75)), int(base_size * 1.3))
        if covers(font_path, text):
            path, drawn, scale = sources.pick(text, rng)
        else:
            path, drawn, scale = font_for(text), text, 1.0
        dsize = max(8, int(round(size * scale)))
        adv = get_font(path, dsize).advance(drawn) * advance * rng.uniform(1 - 0.08 * mess, 1 + 0.08 * mess)
        return size, adv, (path, drawn, dsize)

    def place(item):
        """Add an item to the current row, or start a new row for it. A writer who
        does not plan ahead crams the last word in instead."""
        nonlocal row
        if item.get("caret"):
            if row["items"] and row["items"][-1]["gap"] > 0:
                item["space"], item["gap"] = item["gap"] > 0, 0.0
                row["items"].append(item)          # written above the gap, takes no room in the row
                return
            item["caret"] = False                  # nowhere to insert it: written in line
        room = avail - row["indent"] - row["used"]
        if row["items"] and item["width"] > room and not item["closing"]:
            if hand["squeeze"] and room > 0 and room / item["width"] >= 1 - 3 * hand["squeeze"]:
                item["squeeze"] = room / item["width"]
            else:
                rows.append(row)
                row = new_row(row["rtl"], rng.randint(-10, 15))
        row["items"].append(item)
        row["used"] += item["width"] * item.get("squeeze", 1.0) + item["gap"]

    def correction(word, units):
        """Which correction, if any, the writer makes on this word."""
        text = "".join(c for c, _ in word["chars"])
        if (not hand["fix_p"] or len(units) < 2 or any(x for _, x in units) or direction(text) != "L"
                or any(char_script(c) in WORD_LEVEL for c in text) or sum(c.isalpha() for c in text) < 2):
            return None
        if rng.random() >= hand["fix_p"]:
            return None
        # rubbing out leaves a ghost only where it can be rubbed out
        return rng.choices(FIXES, weights=[3, 2, 1.5, 4 if pen["type"] == "pencil" else 0.3])[0]

    # pass 1: measure every unit and break the letter into rows
    for words in lines:
        strong = [direction("".join(c for c, _ in w["chars"])) for w in words]
        strong = [s for s in strong if s != "N"]
        para_rtl = strong[0] == "R" if strong else rtl_letter
        row = new_row(para_rtl, rng.randint(0, 60) if words else 0)
        for word in words:
            mess = writer["mess"] * (1 + 0.04 * len(rows))
            units = units_of(word["chars"])
            pieces = [units]
            # a joining-free word too long for a line (Thai runs words together) breaks between clusters
            if len(units) == 1 and get_font(font_path, base_size).advance(units[0][0]) * advance > avail * 0.9 \
                    and char_script(units[0][0][0]) != "arabic":
                pieces, cur = [], ""
                for cl in clusters(units[0][0]):
                    if cur and base_font.advance(cur + cl) * advance > avail * 0.85:
                        pieces.append([(cur, units[0][1])]); cur = ""
                    cur += cl
                pieces.append([(cur, units[0][1])])
            fix = correction(word, units) if len(pieces) == 1 else None
            if fix == "false_start":
                # a wrong go at the word, crossed out, then the word itself
                wrong = misspell([t for t, _ in units], rng)
                fm = [(t, True, *measure(t, mess)) for t in wrong]
                place({"text": "".join(wrong), "units": fm, "width": sum(m[3] for m in fm),
                       "gap": space * rng.uniform(0.4, 1.0), "closing": False, "fix": "false_start"})
            for k, piece in enumerate(pieces):
                measured = [(t, crossed, *measure(t, mess)) for t, crossed in piece]
                width = sum(m[3] for m in measured)
                last = k == len(pieces) - 1
                gap_after = space * max(0.55, rng.gauss(hand["gap_mean"], hand["gap_sd"])) \
                    if word["space_after"] and last else 0.0
                text = "".join(m[0] for m in measured)
                # closing punctuation never starts a line (。 、 ! ? ...): it hangs into the margin
                closing = all(unicodedata.category(c) in ("Po", "Pe", "Pf") for c in text)
                item = {"text": text, "units": measured, "width": width, "gap": gap_after, "closing": closing}
                if fix == "ghost":
                    # an earlier attempt, rubbed out: faint under the word
                    item["ghost"] = [(t, False, *measure(t, mess)) for t in misspell([t for t, _ in units], rng)]
                elif fix == "overwrite":
                    # one letter written wrong, then the right one written over it
                    i = rng.choice([j for j, m in enumerate(measured) if m[0].isalpha()])
                    real = measured[i][0]
                    under = LOOKALIKE.get(real.lower()) or rng.choice([c for c in "aeonrstl" if c != real.lower()])
                    under = under.upper() if real.isupper() else under
                    path, _, dsize = measured[i][4]
                    item["over"] = {i: (path if covers(path, under) else font_for(under), under, dsize)}
                elif fix == "caret" and len(measured) <= 5:
                    item["caret"] = True                 # left out, then squeezed in above the line (short words only)
                if fix and fix != "false_start":      # that one is recorded on the crossed-out item
                    item["fix"] = fix
                place(item)
        rows.append(row)
    if top + (len(rows) - 1) * gap > BOTTOM_LIMIT:
        raise LayoutOverflow

    # pass 2: draw the rows
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    slope = page_slope(rng, paper["kind"])                  # shared by all rows: they stay parallel
    mirrored, corrections, page_marks = [], [], []
    stats = {"pen_fallbacks": 0}
    flow = {"flow": 1.0, "left": 0, "step": 0.0, "spells": 0}

    def ink_now(fade=1.0):
        pressure = rng.uniform(*kind["opacity"])
        return tuple(min(255, max(0, int(c + rng.uniform(-10, 10)))) for c in pen["colour"]) \
            + (int(255 * pressure * flow["flow"] * fade),)

    def tick():
        """Ink flow before the next unit: a pen can run dry for a few letters, then
        a shake (or a scribble on scrap paper) brings it back."""
        if flow["left"] > 0:
            flow["left"] -= 1
            flow["flow"] = max(hand["dry_floor"], flow["flow"] - flow["step"])
        elif flow["flow"] < 1:
            flow["flow"] = 1.0
        elif kind["dry"] and hand["dry_rate"] and rng.random() < kind["dry"] * hand["dry_rate"]:
            flow["left"], flow["step"] = rng.randint(3, 12), rng.uniform(0.04, 0.12)
            flow["spells"] += 1

    def write_units(units, x, base_at, target, mess, where, scale=1.0, sq=1.0, over=None, chars=None):
        """Draw units left to right from x onto target; base_at(x) is the baseline there.
        scale shrinks them (an insertion), sq narrows them (crammed in), over draws a wrong
        letter under some. Returns (x after the last unit, page box of all the ink)."""
        box = [math.inf, math.inf, -math.inf, -math.inf]
        cross_start = None
        for k, (text, crossed, size, adv, form) in enumerate(units + [("", False, 0, 0.0, None)]):
            if crossed and cross_start is None:
                cross_start = x
            if not crossed and cross_start is not None:
                mid = base_at((cross_start + x) / 2) - xh / 2
                sb = marks.draw_strokes(target, cross_strokes(cross_start, x, mid, xh * 0.8, rng, hand["cross_style"]),
                                        0, 0, base_size, hand["pen"], ink_now(), rng, grain)
                if sb:
                    box = union(box, sb)
                cross_start = None
            if not text:
                break
            tick()
            y = base_at(x) + rng.gauss(0, (1 + 2.5 * mess) * hand["bounce"]) + (base_size - size) * 0.3 * scale
            path, drawn, dsize = form
            if over and k in over:
                upath, udrawn, usize = over[k]
                _, _, ub = draw_unit(target, udrawn, x, y, get_font(upath, max(8, int(round(usize * scale)))),
                                     ink_now(0.75), hand, mess, rng, grain, sx_scale=sq)
                if ub:
                    box = union(box, ub)
            skips = 1.0 * (1 - flow["flow"]) if pen["type"] in ("ballpoint", "pen") else 0.0
            was_mirrored, fell_back, ink_box = draw_unit(
                target, drawn, x, y, get_font(path, max(8, int(round(dsize * scale)))), ink_now(), hand, mess,
                rng, grain, crossbar=text in forms["crossed"], sx_scale=sq, skips=skips)
            if over and k in over:
                # gone over again, firmly, so the right letter wins
                _, _, rb = draw_unit(target, drawn, x + rng.uniform(-1, 1), y + rng.uniform(-1, 1),
                                     get_font(path, max(8, int(round(dsize * scale)))), ink_now(), hand,
                                     mess * 0.5, rng, grain, sx_scale=sq)
                if rb:
                    ink_box = union(ink_box, rb) if ink_box else rb
            if was_mirrored:
                mirrored.append({"char": text, "word": where[0], "line": where[1]})
            stats["pen_fallbacks"] += fell_back
            # the box follows the ink actually drawn; crossed-out units are left out
            # of the text, but their ink is in the box
            if ink_box:
                box = union(box, ink_box)
                if chars is not None and not crossed:
                    chars.append({"text": text, "page_box": pad_box(ink_box, 2)})
            x += adv * scale * sq
        return x, box

    row_boxes = []
    last_row = max((r for r, row in enumerate(rows) if row["items"]), default=-1)
    for r, row in enumerate(rows):
        items = row["items"]
        if not items:
            continue
        box = [math.inf, math.inf, -math.inf, -math.inf]     # x0, y0, x1, y1 of the row's ink
        mess = writer["mess"] * (1 + 0.04 * r)               # the hand tires down the page
        order = visual_order([direction(it["text"]) for it in items], row["rtl"])
        gaps = [items[min(a, b)]["gap"] for a, b in zip(order, order[1:])] + [0.0]
        total = sum(0.0 if it.get("caret") else it["width"] * it.get("squeeze", 1.0) for it in items) + sum(gaps)
        x = margin_r - row["indent"] - total if row["rtl"] else margin_l + row["indent"]
        drift = row_drift(rng, paper["kind"], gap, slope)
        line_base = top + r * gap - rng.uniform(2, 8)        # writing sits a little above the ruled line
        words, chars, row_marks = [], [], []
        g_prev = 0.0
        for idx, g in zip(order, gaps):
            item = items[idx]
            word_dy = rng.uniform(-4, 4)

            def base_at(px, dy=word_dy):
                return line_base + dy + drift(px - margin_l)
            word_chars = []
            if item.get("caret"):
                # written small above the gap it belongs in, with a caret at the line
                centre = x - g_prev / 2 if g_prev > 0 else x + g / 2
                lift = 0.42 * gap
                _, ibox = write_units(item["units"], centre - item["width"] * insert_scale / 2,
                                      lambda px: base_at(px) - lift, layer, mess, (item["text"], r),
                                      scale=insert_scale, chars=word_chars)
                cbox = marks.draw_strokes(layer, marks.caret(xh * 0.7, xh * 0.75), centre - xh * 0.35,
                                          base_at(centre) - xh * 0.55, base_size, hand["pen"], ink_now(), rng, grain)
                for b in (ibox, cbox):
                    if b and b[0] < b[2]:
                        box = union(box, b)
                if ibox[0] < ibox[2]:
                    words.append({"text": unit_text(item["units"]), "page_box": pad_box(ibox, 3), "inserted": True})
                corrections.append({"kind": "caret", "line": r, "word": item["text"],
                                    "caret_box": pad_box(cbox, 2) if cbox else None})
                chars += word_chars
                x += g
                g_prev = g
                continue
            if item.get("ghost"):
                # the rubbed-out attempt: drawn on its own, then smeared and faded
                ghost = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                _, gbox = write_units(item["ghost"], x, base_at, ghost, mess, (item["text"], r))
                if gbox[0] < gbox[2]:
                    gb = pad_box(gbox, 6)
                    crop = ghost.crop(gb).filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.6)))
                    a = np.asarray(crop.getchannel("A"), np.float32) * rng.uniform(0.18, 0.32)
                    crop.putalpha(Image.fromarray(a.astype(np.uint8)))
                    layer.alpha_composite(crop, (gb[0], gb[1]))
                    box = union(box, gb)
                    corrections.append({"kind": "ghost", "line": r, "word": item["text"],
                                        "ghost": unit_text(item["ghost"]), "page_box": gb})
            x_start = x
            x, wbox = write_units(item["units"], x, base_at, layer, mess, (item["text"], r),
                                  sq=item.get("squeeze", 1.0), over=item.get("over"), chars=word_chars)
            if wbox[0] < wbox[2]:
                box = union(box, wbox)
                visible = unit_text(item["units"])
                words.append({"text": visible or item["text"], "page_box": pad_box(wbox, 3), "crossed": not visible})
                if visible and rng.random() < hand["underline_p"]:
                    ub = marks.draw_strokes(layer, marks.underline(wbox[2] - wbox[0] + 10, rng.random() < 0.3, rng),
                                            wbox[0] - 5, base_at(x_start) + xh * rng.uniform(0.2, 0.45),
                                            base_size, hand["pen"], ink_now(), rng, grain)
                    if ub:
                        box = union(box, ub)
                        row_marks.append({"kind": "underline", "line": r, "word": visible, "page_box": pad_box(ub, 2)})
            if item.get("fix") in ("false_start", "overwrite"):
                corrections.append({"kind": item["fix"], "line": r, "word": unit_text(item["units"], True)})
            if item.get("squeeze"):
                corrections.append({"kind": "squeezed", "line": r, "word": item["text"],
                                    "factor": round(item["squeeze"], 3)})
            chars += word_chars
            x += g
            g_prev = g
        if r == last_row and not row["rtl"] and rng.random() < hand["signoff_p"]:
            # a heart or star after the last word
            k = rng.choice(["heart", "heart", "star", "smiley"])
            strokes, w = marks.doodle_strokes(k, max(xh * rng.uniform(1.2, 1.8), 14 * hand["pen"]["nib"] * base_size / 100), rng)
            mb = marks.draw_strokes(layer, strokes, x + space * 0.8, base_at(x) - xh * 1.4, base_size,
                                    hand["pen"], ink_now(), rng, grain)
            if mb:
                box = union(box, mb)
                row_marks.append({"kind": k, "line": r, "page_box": pad_box(mb, 2)})
        if box[0] < box[2]:
            row_boxes.append({"text": row_text(items), "text_with_deletions": row_text(items, True),
                              "baseline": int(round(line_base)), "page_box": pad_box(box, 5),
                              "words": words, "chars": chars})
            page_marks += row_marks
    # doodles in the free space around the writing
    if hand["doodles"]:
        page_marks += marks.place_doodles(layer, hand["doodles"], [rb["page_box"] for rb in row_boxes], base_size,
                                          hand["pen"], ink_now(), rng, grain)
    layer = layer.filter(ImageFilter.GaussianBlur(kind["blur"]))
    return layer, {"font_size": base_size, "x_height": round(xh, 1), "lines_used": len(rows),
                   "mirrored_chars": mirrored, "rows": row_boxes, "corrections": corrections, "marks": page_marks,
                   "dry_spells": flow["spells"],
                   "pen_fallback_units": stats["pen_fallbacks"], "letterforms": sources.summary(),
                   "fallback_fonts": {t: os.path.basename(p) for t, p in fallbacks.items() if p != font_path}}
