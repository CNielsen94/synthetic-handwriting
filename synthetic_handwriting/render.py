"""Render a parsed letter as a phone photo of a handwritten page.

Every random choice comes from the rng passed in, so a seed reproduces an image
exactly. Each stage returns what it chose; render_letter() collects that as metadata.
"""
import io
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .fonts import RTL, choose_font, dominant_script, load_registry
from .pen.skeleton import pen_ok
from .writing import H, LEFT_MARGIN, W, LayoutOverflow, bilinear, choose_pen, make_writer, write_text

SIZE_STEPS = [1.0, 0.85, 0.72, 0.6]   # narrower ruling and smaller writing until the letter fits


# ---------------------------------------------------------------- page

def make_paper(rng, scale=1.0, rtl=False):
    """Blank sheet as RGBA; alpha holds the sheet's outline (torn edges).
    scale < 1 gives narrower ruling, for letters that need more lines.
    rtl puts the margin line on the right, as in Arabic and Hebrew notebooks."""
    kind = rng.choices(["lined", "squared", "plain"], weights=[5, 3, 2])[0]
    tint = rng.choice([(246, 241, 228), (250, 249, 244), (240, 236, 222), (236, 240, 246)])
    paper = Image.new("RGB", (W, H), tint)
    d = ImageDraw.Draw(paper)
    line_gap = int(rng.randint(84, 100) * scale)
    top = int(rng.randint(200, 260) * (0.5 + scale / 2))
    if kind == "lined":
        y = top
        while y < H - 60:
            d.line([(0, y), (W, y)], fill=(170, 195, 225), width=2)
            y += line_gap
        mx = W - LEFT_MARGIN + 40 if rtl else LEFT_MARGIN - 40
        d.line([(mx, 0), (mx, H)], fill=(225, 140, 140), width=3)
    elif kind == "squared":
        sq = line_gap // 2
        line_gap = sq * 2
        for x in range(0, W, sq):
            d.line([(x, 0), (x, H)], fill=(185, 200, 215), width=1)
        for y in range(top % sq, H, sq):
            d.line([(0, y), (W, y)], fill=(185, 200, 215), width=1)
    # paper grain from a seeded generator (PIL's effect_noise uses C rand(), which
    # nothing seeds, so repeated renders in one process came out different)
    grain = np.random.default_rng(rng.randint(0, 2**31)).normal(128, 18, (H, W))
    noise = Image.fromarray(np.clip(grain, 0, 255).astype(np.uint8)).convert("RGB")
    paper = Image.blend(paper, noise, 0.06).convert("RGBA")

    # torn out of a spiral notebook: ragged left edge
    torn = rng.random() < 0.35
    if torn:
        alpha = Image.new("L", (W, H), 255)
        pts = [(0, 0)] + [(rng.uniform(4, 26), y) for y in range(0, H + 12, 12)] + [(0, H)]
        ImageDraw.Draw(alpha).polygon(pts, fill=0)
        paper.putalpha(alpha)
    return paper, {"kind": kind, "line_gap": line_gap, "top": top, "tint": tint, "torn_edge": torn}


# ---------------------------------------------------------------- wear

def add_stains(page, rng):
    arr = np.asarray(page, np.float32)
    stains = []
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        m = Image.new("L", (W, H), 0)
        dm = ImageDraw.Draw(m)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        if rng.random() < 0.6:                       # mug ring
            kind = "ring"
            r = rng.uniform(110, 170)
            for _ in range(3):
                rr = r + rng.uniform(-6, 6)
                dm.ellipse([cx - rr, cy - rr * 1.02, cx + rr, cy + rr * 1.02],
                           outline=rng.randint(90, 160), width=rng.randint(5, 11))
            inner = Image.new("L", (W, H), 0)
            ImageDraw.Draw(inner).ellipse([cx - r, cy - r, cx + r, cy + r], fill=rng.randint(15, 40))
            m = Image.fromarray(np.maximum(np.asarray(m), np.asarray(inner)))
        else:                                        # splash / smudge
            kind = "splash"
            for _ in range(rng.randint(6, 20)):
                ox, oy, rr = rng.gauss(0, 60), rng.gauss(0, 60), rng.uniform(10, 55)
                dm.ellipse([cx + ox - rr, cy + oy - rr, cx + ox + rr, cy + oy + rr], fill=rng.randint(40, 110))
        m = m.filter(ImageFilter.GaussianBlur(rng.uniform(2, 6)))
        a = np.asarray(m, np.float32)[..., None] / 255 * rng.uniform(0.5, 0.9)
        stain = np.array(rng.choice([(140, 95, 50), (120, 80, 45), (170, 140, 90)]), np.float32)
        # stain darkens what is under it, ink included
        arr[..., :3] = arr[..., :3] * (1 - a) + stain * a * (arr[..., :3] / 255) ** 0.5
        stains.append({"kind": kind, "center": [round(cx), round(cy)]})
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA"), stains


def add_folds(page, rng):
    """Letter folded in thirds (and sometimes in half across): creases + panel shading."""
    folds_h = [] if rng.random() < 0.25 else [H / 3 + rng.gauss(0, 15), 2 * H / 3 + rng.gauss(0, 15)]
    folds_v = [W / 2 + rng.gauss(0, 20)] if rng.random() < 0.3 else []
    shade = np.ones((H, W), np.float32)
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    for c in folds_h:
        side = rng.choice([-1, 1])
        dist = ys - c
        shade *= 1 - 0.05 * np.exp(-np.maximum(side * dist, 0) / 120)        # paper tilts away on one side
        shade *= 1 - 0.18 * np.exp(-(dist / 2.0) ** 2)                       # dark crease line
        shade *= 1 + 0.08 * np.exp(-((dist + side * 4) / 3.0) ** 2)          # highlight on the ridge
    for c in folds_v:
        dist = xs - c
        shade *= 1 - 0.14 * np.exp(-(dist / 2.0) ** 2)
        shade *= 1 + 0.06 * np.exp(-((dist - 4) / 3.0) ** 2)
    # each panel sits at a slightly different angle to the light
    edges_h = [0] + sorted(int(c) for c in folds_h) + [H]
    for a, b in zip(edges_h, edges_h[1:]):
        shade[a:b] *= rng.uniform(0.95, 1.03)
    arr = np.asarray(page, np.float32)
    arr[..., :3] *= shade[..., None]
    folds = {"horizontal": len(folds_h), "vertical": len(folds_v)}
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA"), folds_h, folds


# ---------------------------------------------------------------- photo

def homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def table_background(w, h, rng):
    kind = rng.choice(["wood", "desk", "carpet"])
    r = np.random.default_rng(rng.randint(0, 2**31))
    if kind == "wood":
        base = np.array(rng.choice([(120, 82, 52), (150, 110, 70), (95, 65, 45)]), np.float32)
        # grain: noise that varies across planks and is stretched along them
        streaks = Image.fromarray((r.random((h // 3, 12)) * 255).astype(np.uint8))
        streaks = np.asarray(streaks.resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255 - 0.5
        fine = Image.fromarray((r.random((h, 60)) * 255).astype(np.uint8))
        fine = np.asarray(fine.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255 - 0.5
        tex = 1 + 0.18 * streaks + 0.06 * fine + r.normal(0, 0.02, (h, w))
        plank = rng.randint(260, 420)
        for y0 in range(rng.randint(0, plank), h, plank):
            tex[y0:y0 + 3] *= 0.55                   # seam between planks
            tex[y0 + 3:y0 + plank] *= rng.uniform(0.9, 1.1)
    elif kind == "desk":
        base = np.array(rng.choice([(210, 210, 205), (60, 60, 65), (230, 225, 215)]), np.float32)
        tex = 1 + r.normal(0, 0.02, (h, w))
    else:
        base = np.array(rng.choice([(140, 40, 40), (70, 90, 120), (110, 110, 100)]), np.float32)
        tex = 1 + r.normal(0, 0.12, (h, w))
    img = (base[None, None, :] * tex[..., None]).clip(0, 255)
    return Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), kind


def photograph(page, rng, folds_h):
    out_w, out_h = 1500, 2000                    # 3:4 phone portrait
    scale = rng.uniform(0.74, 0.88)
    pw, ph = out_w * scale, out_w * scale * H / W
    if ph > out_h * 0.94:
        ph = out_h * 0.94
        pw = ph * W / H
    cx, cy = out_w / 2 + rng.gauss(0, 25), out_h / 2 + rng.gauss(0, 30)
    rot = rng.uniform(-6, 6)
    ang = math.radians(rot)
    corners = []
    for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y = dx * pw / 2, dy * ph / 2
        corners.append([cx + x * math.cos(ang) - y * math.sin(ang),
                        cy + x * math.sin(ang) + y * math.cos(ang)])
    # phone held at an angle: the far edge of the page shrinks
    keystone = rng.uniform(0.0, 0.10)
    if rng.random() < 0.8:
        corners[0][0] += keystone * pw / 2; corners[1][0] -= keystone * pw / 2
    else:
        corners[3][0] += keystone * pw / 2; corners[2][0] -= keystone * pw / 2
    for c in corners:
        c[0] += rng.gauss(0, 12); c[1] += rng.gauss(0, 12)

    Hm = homography(corners, [(0, 0), (W, 0), (W, H), (0, H)])   # output -> page
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    den = Hm[2, 0] * xx + Hm[2, 1] * yy + Hm[2, 2]
    u = (Hm[0, 0] * xx + Hm[0, 1] * yy + Hm[0, 2]) / den
    v = (Hm[1, 0] * xx + Hm[1, 1] * yy + Hm[1, 2]) / den
    # the sheet does not lie flat: gentle waves, stronger bulge near the folds
    v += rng.uniform(2, 8) * np.sin(u / W * math.pi * rng.uniform(1, 2.5) + rng.uniform(0, 6))
    for c in folds_h:
        u += rng.uniform(-6, 6) * np.exp(-((v - c) / 200) ** 2) * np.sin(u / W * math.pi)

    warped = bilinear(np.asarray(page, np.float32), u, v)
    alpha = warped[..., 3:4] / 255

    bg, bg_kind = table_background(out_w, out_h, rng)
    bg = np.asarray(bg, np.float32)
    # drop shadow of the sheet
    sh = Image.fromarray((alpha[..., 0] * 255).astype(np.uint8))
    sh = sh.transform(sh.size, Image.Transform.AFFINE, (1, 0, -rng.uniform(4, 14), 0, 1, -rng.uniform(4, 14)))
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(10)), np.float32)[..., None] / 255
    bg = bg * (1 - 0.45 * sh)
    img = bg * (1 - alpha) + warped[..., :3] * alpha

    # light: directional gradient, vignette, sometimes the phone's shadow
    th = rng.uniform(0, 2 * math.pi)
    grad = 1 + rng.uniform(0.05, 0.18) * ((xx / out_w - 0.5) * math.cos(th) + (yy / out_h - 0.5) * math.sin(th))
    vig = 1 - rng.uniform(0.15, 0.35) * (((xx / out_w - 0.5) ** 2 + (yy / out_h - 0.5) ** 2) * 2)
    light = grad * vig
    phone_shadow = rng.random() < 0.35
    if phone_shadow:
        m = Image.new("L", (out_w, out_h), 0)
        ex = rng.uniform(0.2, 0.8) * out_w
        ImageDraw.Draw(m).ellipse([ex - 350, out_h - 380, ex + 350, out_h + 500], fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(120)), np.float32) / 255
        light *= 1 - rng.uniform(0.15, 0.3) * m
    img *= light[..., None]
    # white balance: warm indoor light or cool daylight
    wb = rng.choice(["warm", "cool", "neutral"])
    img *= np.array({"warm": (1.06, 1.0, 0.88), "cool": (0.95, 1.0, 1.06), "neutral": (1.0, 1.0, 1.0)}[wb], np.float32)
    img += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 6), img.shape)

    photo = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    photo = photo.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))
    photo = photo.filter(ImageFilter.UnsharpMask(2, 60, 2))   # phone sharpening halo
    quality = rng.randint(55, 85)
    buf = io.BytesIO()
    photo.save(buf, "JPEG", quality=quality)
    meta = {"background": bg_kind, "rotation_deg": round(rot, 2), "keystone": round(keystone, 3),
            "phone_shadow": phone_shadow, "white_balance": wb, "jpeg_quality": quality,
            "page_corners": [[round(a), round(b)] for a, b in corners],
            # page -> photo, for mapping line boxes; render_letter removes it from the metadata
            "page_to_photo": np.linalg.inv(Hm).tolist()}
    return Image.open(buf), meta


def map_box(box, matrix, size):
    """Corners (tl, tr, br, bl) of a page box mapped into the photo, clipped to it.
    The sheet's waves and fold bulges (a few px) are not modelled."""
    x0, y0, x1, y1 = box
    out = []
    for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        u, v, s = matrix @ np.array([x, y, 1.0])
        out.append([round(min(max(u / s, 0), size[0]), 1), round(min(max(v / s, 0), size[1]), 1)])
    return out


# ---------------------------------------------------------------- all together

def render_letter(letter, font_dir, rng, keep_page=False, hand=None, font=None):
    """letter: markup.Letter. Returns (PIL image, render metadata).
    hand forces "pen" or "glyph", font forces a font file name; both default to
    a random choice. keep_page also returns the flat page (see lines.py)."""
    all_text = "".join(c for line in letter.lines for w in line for c, _ in w["chars"])
    if font:
        font_path, script = os.path.join(font_dir, font), dominant_script(all_text)
        handwriting = load_registry(font_dir)[font]["handwriting"]
    else:
        font_path, script, handwriting = choose_font(all_text, font_dir, rng)
    pen = choose_pen(rng)
    writer = make_writer(rng)
    if hand:
        writer["hand"] = hand
    if not pen_ok(font_path):
        writer["hand"] = "glyph"
    for size_factor in SIZE_STEPS:
        try:
            paper_img, paper = make_paper(rng, size_factor, rtl=script in RTL)
            ink, writing = write_text(letter.lines, font_path, script, paper, pen, writer, rng)
            break
        except LayoutOverflow:
            continue
    else:
        raise LayoutOverflow("letter does not fit on one page even at the smallest writing size")
    page = paper_img.copy()
    page.alpha_composite(ink)
    page.putalpha(paper_img.getchannel("A"))
    page, stains = add_stains(page, rng)
    page, folds_h, folds = add_folds(page, rng)
    photo, camera = photograph(page, rng, folds_h)
    to_photo = np.array(camera.pop("page_to_photo"))
    lines = [{"text": row["text"], "page_box": row["page_box"], "baseline": row["baseline"],
              "photo_quad": map_box(row["page_box"], to_photo, photo.size)}
             for row in writing.pop("rows")]
    meta = {
        "font": font_path.split("/")[-1], "font_is_handwriting": handwriting,
        "hand": writer["hand"], "pen_writer": writer["pen"] if writer["hand"] == "pen" else None,
        "script": script, "size_factor": size_factor,
        "paper": paper, "pen": pen, "writer": writer, **writing,
        "stains": stains, "folds": folds, "camera": camera, "lines": lines,
    }
    if keep_page:
        return photo, meta, page          # page: after wear (stains, folds), before the camera
    return photo, meta
