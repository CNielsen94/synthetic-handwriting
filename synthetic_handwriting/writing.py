"""The child's hand: break the letter into rows (left-to-right or right-to-left)
and draw every piece of it with its own deformation."""
import math
import os
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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
    }


def choose_pen(rng):
    if rng.random() < 0.3:
        return {"type": "pencil", "colour": (75, 75, 80)}
    return {"type": "pen", "colour": rng.choice([(28, 40, 110), (20, 20, 25), (60, 30, 120), (150, 30, 40), (20, 90, 50)])}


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

def draw_unit(layer, text, x, baseline, font, ink, writer, mess, rng, grain, crossbar=False):
    """Draw one unit (a character, or a whole word for joining scripts) with its
    pen origin at (x, baseline), deformed so that no two copies match.
    With the pen hand the glyph's skeleton is redrawn by the simulated pen;
    if tracing gives nothing for a glyph with ink, the font glyph is used.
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
    sx = writer["sx"] * (1 + rng.gauss(0, 0.06 * mess))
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


def scribble(d, x0, x1, y, rng, ink, h):
    """Cross out x0..x1 around height y. Returns the page box (x0, y0, x1, y1) of its ink."""
    drawn = []
    style = rng.choice(["strike", "double", "loops"])
    if style in ("strike", "double"):
        for k in range(1 if style == "strike" else 2):
            yy = y + rng.uniform(-h * 0.3, h * 0.3) + k * h * 0.5
            pts = [(x0 - rng.uniform(0, 10), yy + rng.uniform(-4, 4)),
                   ((x0 + x1) / 2, yy + rng.uniform(-3, 3)),
                   (x1 + rng.uniform(0, 12), yy + rng.uniform(-6, 6))]
            width = rng.randint(3, 5)
            d.line(pts, fill=ink, width=width, joint="curve")
            drawn.append((pts, width))
    else:
        # back-and-forth loops, two uneven passes
        for _ in range(2):
            pts = []
            x = x0 - rng.uniform(0, 8)
            up = rng.random() < 0.5
            while x < x1 + 6:
                pts.append((x, y + (-1 if up else 1) * h * rng.uniform(0.4, 1.1) + rng.uniform(-4, 4)))
                x += rng.uniform(4, 14)
                up = not up
            width = rng.randint(2, 4)
            d.line(pts, fill=ink, width=width, joint="curve")
            drawn.append((pts, width))
    xs = [px for pts, _ in drawn for px, _ in pts]
    ys = [py for pts, _ in drawn for _, py in pts]
    pad = max(w for _, w in drawn)
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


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


def row_text(items):
    """A row's visible text in logical (reading) order: crossed-out units left out,
    a space wherever the row had a word gap."""
    out = ""
    for it in items:
        out += "".join(t for t, crossed, *_ in it["units"] if not crossed)
        if it["gap"]:
            out += " "
    return " ".join(out.split())


def font_sizes(path, script, text_height):
    """Fonts differ a lot in proportions (some have lowercase as tall as caps);
    scale each so the probe text's full height matches the target."""
    up, down = get_font(path, 100).extent(SIZE_PROBES.get(script, SIZE_PROBES["latin"]))
    base = max(20, int(text_height / ((up + down) / 100)))
    return base, list(range(int(base * 0.9), int(base * 1.1) + 1))


def write_text(lines, font_path, script, paper, pen, writer, rng):
    """Draw the letter onto a transparent layer. Raises LayoutOverflow if it runs off the page."""
    gap, top = paper["line_gap"], paper["top"]
    text_height = gap * rng.uniform(0.6, 0.85) * SCRIPT_HEIGHT.get(script, 1.0)
    base_size, sizes = font_sizes(font_path, script, text_height)
    base_font = get_font(font_path, base_size)
    xh = base_font.extent(MID_CHAR.get(script, "x"))[0]
    space = base_font.advance(" ") or base_size * 0.3
    pencil = pen["type"] == "pencil"
    grain = None
    if pencil:
        grain = np.clip(np.random.default_rng(rng.randint(0, 2**31)).normal(0.8, 0.25, (H, W)), 0, 1).astype(np.float32)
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

    def measure(text, mess):
        """Size and advance of one unit, and how it will be drawn: (font, text drawn, size).
        Deciding the letter's form here keeps measuring and drawing in step."""
        size = min(max(base_size + int(rng.gauss(0, base_size * 0.03)), sizes[0]), sizes[-1])
        if covers(font_path, text):
            path, drawn, scale = sources.pick(text, rng)
        else:
            path, drawn, scale = font_for(text), text, 1.0
        dsize = max(8, int(round(size * scale)))
        adv = get_font(path, dsize).advance(drawn) * advance * rng.uniform(1 - 0.08 * mess, 1 + 0.08 * mess)
        return size, adv, (path, drawn, dsize)

    # pass 1: measure every unit and break the letter into rows
    rows = []
    for words in lines:
        strong = [direction("".join(c for c, _ in w["chars"])) for w in words]
        strong = [s for s in strong if s != "N"]
        para_rtl = strong[0] == "R" if strong else rtl_letter
        row = {"items": [], "used": 0.0, "rtl": para_rtl, "indent": rng.randint(0, 60) if words else 0}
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
            for k, piece in enumerate(pieces):
                measured = [(t, crossed, *measure(t, mess)) for t, crossed in piece]
                width = sum(m[3] for m in measured)
                last = k == len(pieces) - 1
                gap_after = space * rng.uniform(1.1, 1.8) if word["space_after"] and last else 0.0
                text = "".join(m[0] for m in measured)
                # closing punctuation never starts a line (。 、 ! ? ...): it hangs into the margin
                closing = all(unicodedata.category(c) in ("Po", "Pe", "Pf") for c in text)
                if row["items"] and row["used"] + width > avail - row["indent"] and not closing:
                    rows.append(row)
                    row = {"items": [], "used": 0.0, "rtl": para_rtl, "indent": rng.randint(-10, 15)}
                row["items"].append({"text": text, "units": measured, "width": width, "gap": gap_after})
                row["used"] += width + gap_after
        rows.append(row)
    if top + (len(rows) - 1) * gap > BOTTOM_LIMIT:
        raise LayoutOverflow

    # pass 2: draw the rows
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    slope = page_slope(rng, paper["kind"])                  # shared by all rows: they stay parallel
    mirrored = []
    pen_fallbacks = 0
    row_boxes = []
    for r, row in enumerate(rows):
        items = row["items"]
        if not items:
            continue
        box = [math.inf, math.inf, -math.inf, -math.inf]     # x0, y0, x1, y1 of the row's units
        mess = writer["mess"] * (1 + 0.04 * r)               # the hand tires down the page
        order = visual_order([direction(it["text"]) for it in items], row["rtl"])
        gaps = [items[min(a, b)]["gap"] for a, b in zip(order, order[1:])] + [0.0]
        total = sum(it["width"] for it in items) + sum(gaps)
        x = margin_r - row["indent"] - total if row["rtl"] else margin_l + row["indent"]
        drift = row_drift(rng, paper["kind"], gap, slope)
        line_base = top + r * gap - rng.uniform(2, 8)        # writing sits a little above the ruled line
        for idx, g in zip(order, gaps):
            item = items[idx]
            word_dy = rng.uniform(-4, 4)
            cross_start = None
            for text, crossed, size, adv, form in item["units"] + [("", False, 0, 0.0, None)]:
                if crossed and cross_start is None:
                    cross_start = x
                if not crossed and cross_start is not None:
                    mid = line_base + word_dy + drift((cross_start + x) / 2 - margin_l) - xh / 2
                    box = union(box, scribble(d, cross_start, x, mid, rng, pen["colour"] + (235,), xh * 0.8))
                    cross_start = None
                if not text:
                    break
                y = (line_base + word_dy + drift(x - margin_l)
                     + rng.gauss(0, 1 + 2.5 * mess) + (base_size - size) * 0.3)
                pressure = rng.uniform(0.55, 0.85) if pencil else rng.uniform(0.75, 1.0)
                ink = tuple(min(255, max(0, int(c + rng.uniform(-10, 10)))) for c in pen["colour"]) + (int(255 * pressure),)
                path, drawn, dsize = form
                was_mirrored, fell_back, ink_box = draw_unit(layer, drawn, x, y, get_font(path, dsize), ink, writer,
                                                             mess, rng, grain, crossbar=text in forms["crossed"])
                if was_mirrored:
                    mirrored.append({"char": text, "word": item["text"], "line": r})
                pen_fallbacks += fell_back
                # the box follows the ink actually drawn; crossed-out units are left out
                # of the text, but their ink is in the box
                if ink_box:
                    box = union(box, ink_box)
                x += adv
            x += g
        if box[0] < box[2]:
            pad = 5                                           # the layer is blurred slightly afterwards
            row_boxes.append({"text": row_text(items), "baseline": int(round(line_base)), "page_box": [
                max(0, int(box[0]) - pad), max(0, int(box[1]) - pad),
                min(W, int(math.ceil(box[2])) + pad), min(H, int(math.ceil(box[3])) + pad)]})
    layer = layer.filter(ImageFilter.GaussianBlur(0.6 if pencil else 0.7))
    return layer, {"font_size": base_size, "x_height": round(xh, 1), "lines_used": len(rows),
                   "mirrored_chars": mirrored, "rows": row_boxes,
                   "pen_fallback_units": pen_fallbacks, "letterforms": sources.summary(),
                   "fallback_fonts": {t: os.path.basename(p) for t, p in fallbacks.items() if p != font_path}}
