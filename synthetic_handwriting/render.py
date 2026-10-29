"""Render a parsed letter as a phone photo of a handwritten page.

Every random choice comes from the rng passed in (as one seed), so a seed reproduces an image
exactly. Each stage returns what it chose; render_letter() collects that as metadata.
"""
import io
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .fonts import RTL, choose_font, covers, dominant_script, load_registry
from .letterforms import donor_fonts
from . import scene
from .pen.skeleton import pen_ok
from .profiles import load_profiles, profile_specs
from .settings import parse_spec, resolve, stream
from .wear import EDGE_FEATURES, add_edges, add_folds, add_stains, add_texture, add_wrinkles, bleed_ink
from .writing import H, LEFT_MARGIN, W, LayoutOverflow, bilinear, pen_from_settings, write_text, writer_from_settings

SIZE_STEPS = [1.0, 0.85, 0.72, 0.6]   # narrower ruling and smaller writing until the letter fits


# ---------------------------------------------------------------- page

def make_paper(rng, scale=1.0, rtl=False, kind=None, tint=None, line_gap=None):
    """Blank sheet as RGBA; alpha holds the sheet's outline (wear.add_edges tears it).
    scale < 1 gives narrower ruling, for letters that need more lines.
    rtl puts the margin line on the right, as in Arabic and Hebrew notebooks.
    kind, tint (RGB) and line_gap (px, before scale) replace the matching random choice."""
    kind = kind or rng.choices(["lined", "squared", "plain"], weights=[5, 3, 2])[0]
    from .settings import PAPER_TINTS      # settings imports this module's neighbours; import late
    drawn = rng.choice(PAPER_TINTS)
    tint = tuple(tint) if tint is not None else drawn
    paper = Image.new("RGB", (W, H), tint)
    d = ImageDraw.Draw(paper)
    drawn_gap = rng.randint(84, 100)
    line_gap = int((drawn_gap if line_gap is None else line_gap) * scale)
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

    return paper, {"kind": kind, "line_gap": line_gap, "top": top, "tint": tint}


# ---------------------------------------------------------------- wear

# ---------------------------------------------------------------- photo

def homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def table_photo(u, v, rng, surface=None):
    """The table top as the camera sees it. u, v: where each photo pixel lands in the
    page's plane, so the table shares the page's perspective."""
    s = scene.TEXELS_PER_PAGE_PX
    u0, v0 = float(u.min()) - 2, float(v.min()) - 2
    th, tw = int((float(v.max()) - v0) * s) + 4, int((float(u.max()) - u0) * s) + 4
    kind = scene.pick_surface(rng)
    kind = surface or kind
    tex, table = scene.surface_texture(kind, th, tw, rng)
    bg = bilinear(tex, (u - u0) * s, (v - v0) * s)
    if table["gloss"] > 0:
        # a glossy top shows a soft, blurred reflection of a window or lamp
        h, w = u.shape
        m = Image.new("L", (w, h), 0)
        ex, ey = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = rng.uniform(150, 450), rng.uniform(250, 700)
        ImageDraw.Draw(m).ellipse([ex - rx, ey - ry, ex + rx, ey + ry], fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(rng.uniform(60, 140))), np.float32) / 255
        bg = bg + table["gloss"] * rng.uniform(15, 40) * m[..., None]
    bg = np.asarray(Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)),
                    np.float32)
    return bg, table


def photograph(page, rng, folds_h, clutter=False, opts=None):
    """opts: scale, rotation, keystone, phone_shadow (bool), white_balance, blur, noise,
    jpeg_quality, surface. Each replaces the matching random draw, which is still made,
    so fixing one leaves the others as they were."""
    opts = opts or {}
    def pick(name, drawn):
        return opts.get(name, drawn)
    out_w, out_h = 1500, 2000                    # 3:4 phone portrait
    scale = pick("scale", rng.uniform(0.74, 0.88))
    pw, ph = out_w * scale, out_w * scale * H / W
    if ph > out_h * 0.94:
        ph = out_h * 0.94
        pw = ph * W / H
    cx, cy = out_w / 2 + rng.gauss(0, 25), out_h / 2 + rng.gauss(0, 30)
    rot = pick("rotation", rng.uniform(-6, 6))
    ang = math.radians(rot)
    corners = []
    for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y = dx * pw / 2, dy * ph / 2
        corners.append([cx + x * math.cos(ang) - y * math.sin(ang),
                        cy + x * math.sin(ang) + y * math.cos(ang)])
    # phone held at an angle: the far edge of the page shrinks
    keystone = pick("keystone", rng.uniform(0.0, 0.10))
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
    table_u, table_v = u.copy(), v.copy()          # the table lies flat in the page's plane
    # the sheet does not lie flat: gentle waves, stronger bulge near the folds
    v += rng.uniform(2, 8) * np.sin(u / W * math.pi * rng.uniform(1, 2.5) + rng.uniform(0, 6))
    for c in folds_h:
        u += rng.uniform(-6, 6) * np.exp(-((v - c) / 200) ** 2) * np.sin(u / W * math.pi)

    warped = bilinear(np.asarray(page, np.float32), u, v)
    alpha = warped[..., 3:4] / 255

    bg, table = table_photo(table_u, table_v, rng, opts.get("surface"))
    shadow = (rng.uniform(4, 14), rng.uniform(4, 14))
    items = []
    if clutter:                                     # objects around the sheet: flavour, off by default
        bg, items, _ = scene.add_clutter(bg, alpha[..., 0], rng, shadow, unit=pw / 21)
    # drop shadow of the sheet
    sh = Image.fromarray((alpha[..., 0] * 255).astype(np.uint8))
    sh = sh.transform(sh.size, Image.Transform.AFFINE, (1, 0, -shadow[0], 0, 1, -shadow[1]))
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(10)), np.float32)[..., None] / 255
    bg = bg * (1 - 0.45 * sh)
    img = bg * (1 - alpha) + warped[..., :3] * alpha

    # light: directional gradient, vignette, sometimes the phone's shadow
    th = rng.uniform(0, 2 * math.pi)
    grad = 1 + rng.uniform(0.05, 0.18) * ((xx / out_w - 0.5) * math.cos(th) + (yy / out_h - 0.5) * math.sin(th))
    vig = 1 - rng.uniform(0.15, 0.35) * (((xx / out_w - 0.5) ** 2 + (yy / out_h - 0.5) ** 2) * 2)
    light = grad * vig
    phone_shadow = pick("phone_shadow", rng.random() < 0.35)
    if phone_shadow:
        m = Image.new("L", (out_w, out_h), 0)
        ex = rng.uniform(0.2, 0.8) * out_w
        ImageDraw.Draw(m).ellipse([ex - 350, out_h - 380, ex + 350, out_h + 500], fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(120)), np.float32) / 255
        light *= 1 - rng.uniform(0.15, 0.3) * m
    img *= light[..., None]
    # white balance: warm indoor light or cool daylight
    wb = pick("white_balance", rng.choice(["warm", "cool", "neutral"]))
    img *= np.array({"warm": (1.06, 1.0, 0.88), "cool": (0.95, 1.0, 1.06), "neutral": (1.0, 1.0, 1.0)}[wb], np.float32)
    img += np.random.default_rng(rng.randint(0, 2**31)).normal(0, pick("noise", rng.uniform(2, 6)), img.shape)

    photo = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    photo = photo.filter(ImageFilter.GaussianBlur(pick("blur", rng.uniform(0.4, 1.1))))
    photo = photo.filter(ImageFilter.UnsharpMask(2, 60, 2))   # phone sharpening halo
    quality = pick("jpeg_quality", rng.randint(55, 85))
    buf = io.BytesIO()
    photo.save(buf, "JPEG", quality=quality)
    meta = {"background": table["kind"], "table": table, "clutter": items, "rotation_deg": round(rot, 2), "keystone": round(keystone, 3),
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

def render_letter(letter, font_dir, rng, keep_page=False, hand=None, font=None, clutter=False,
                  profile=None, settings=None, variation=None, profiles=None, camera=True):
    """letter: markup.Letter. Returns (PIL image, render metadata).
    rng supplies one seed; every stage then draws from its own stream of it, so
    changing one setting leaves the other stages' draws alone. profile names a
    writer profile (None draws everything at random), settings is {name: value}
    on top of it, variation overrides the profile's. hand forces "pen" or "glyph",
    font a font file name, clutter puts a few objects on the table around the sheet;
    all three are fixed settings. keep_page also returns the flat page (see lines.py).
    camera=False skips the photograph and returns the flat page as an RGB image (keep_page is ignored)."""
    base = rng.getrandbits(64)
    profiles = load_profiles() if profiles is None else profiles
    specs, profile_variation = profile_specs(profile, profiles)
    specs = dict(specs)
    if hand:
        specs["hand.hand"] = parse_spec("hand.hand", hand)
    if font:
        specs["font.name"] = parse_spec("font.name", font)
    if clutter:
        specs["photo.clutter"] = parse_spec("photo.clutter", True)
    for name, value in (settings or {}).items():
        specs[name] = parse_spec(name, value)
    var = variation if variation is not None else profile_variation if profile_variation is not None else 1.0
    values = resolve(specs, var, base)
    label = {"name": profile or "random", "variation": var, "settings": values}

    all_text = "".join(c for line in letter.lines for w in line for c, _ in w["chars"])
    named = values["font.name"]
    if named != "auto" and covers(os.path.join(font_dir, named), all_text):
        font_path, script = os.path.join(font_dir, named), dominant_script(all_text)
        handwriting = load_registry(font_dir)[named]["handwriting"]
    else:
        if named != "auto":
            label["font_fallback"] = named
        font_path, script, handwriting = choose_font(all_text, font_dir, stream(base, "font"))
    pen = pen_from_settings(values)
    writer = writer_from_settings(values)
    if not pen_ok(font_path):
        writer["hand"] = "glyph"
    # letters this writer borrows from other fonts of the same script
    writer["donors"] = ([os.path.basename(d) for d in donor_fonts(font_path, script, stream(base, "donors"),
                                                                  writer["hand"] == "pen")]
                        if writer["letterforms"]["mix"] else [])
    paper_rng, writing_rng, marks_rng = stream(base, "paper"), stream(base, "writing"), stream(base, "marks")
    for size_factor in SIZE_STEPS:
        try:
            paper_img, paper = make_paper(paper_rng, size_factor, rtl=script in RTL, kind=values["page.paper.kind"],
                                          tint=values["page.paper.tint"], line_gap=values["page.paper.line_gap"])
            ink, writing = write_text(letter.lines, font_path, script, paper, pen, writer, writing_rng, marks_rng)
            break
        except LayoutOverflow:
            continue
    else:
        raise LayoutOverflow("letter does not fit on one page even at the smallest writing size")
    # felt tips soak into the paper more than a ballpoint does
    bleed_rng = stream(base, "bleed")
    amount = values["page.bleed.amount"] if bleed_rng.random() < values["page.bleed.p"] else 0.0
    if pen["type"] == "felt":
        amount = round(bleed_rng.uniform(0.6, 1.0), 3)
    ink, bleed = bleed_ink(ink, bleed_rng, amount)
    page = paper_img.copy()
    page.alpha_composite(ink)
    page.putalpha(paper_img.getchannel("A"))
    page, stains = add_stains(page, stream(base, "stains"), values["page.stains.count"], values["page.stains.strength"])
    edge_probs = {f: values[f"page.edges.{f}_p"] for f in EDGE_FEATURES}
    page, edges = add_edges(page, stream(base, "edges"), [row["page_box"] for row in writing["rows"]], probs=edge_probs)
    paper["torn_edge"] = edges["torn_edge"]          # kept here too: older labels and evaluate.py read it
    texture_rng = stream(base, "texture")
    aged = texture_rng.random() < values["page.texture.aged_p"]
    page, texture = add_texture(page, texture_rng, values["page.texture.age"] if aged else 0.0)
    page, wrinkles = add_wrinkles(page, stream(base, "wrinkles"), values["page.wrinkles.level"])
    folds_rng = stream(base, "folds")
    horizontal = folds_rng.random() < values["page.folds.horizontal_p"]
    vertical = folds_rng.random() < values["page.folds.vertical_p"]
    page, folds_h, folds = add_folds(page, folds_rng, horizontal, vertical)
    photo_rng = stream(base, "photo")
    if not camera:
        flat = Image.new("RGB", page.size, (255, 255, 255))
        flat.paste(page, mask=page.getchannel("A"))
        rows = writing.pop("rows")
        meta = {
            "font": font_path.split("/")[-1], "font_is_handwriting": handwriting,
            "hand": writer["hand"], "pen_writer": writer["pen"] if writer["hand"] == "pen" else None,
            "script": script, "size_factor": size_factor,
            "paper": paper, "pen": pen, "writer": writer, **writing,
            "profile": label, "stains": stains, "edges": edges, "texture": texture, "ink_bleed": bleed,
            "wrinkles": wrinkles, "folds": folds, "camera": None, "lines": rows,
        }
        return flat, meta
    opts = {k: values[f"photo.{k}"] for k in ("scale", "rotation", "keystone", "white_balance", "blur", "noise",
                                              "jpeg_quality", "surface")}
    opts["phone_shadow"] = photo_rng.random() < values["photo.phone_shadow_p"]
    photo, camera = photograph(page, photo_rng, folds_h, values["photo.clutter"], opts)
    to_photo = np.array(camera.pop("page_to_photo"))
    def mapped(entry):
        return {**entry, "photo_quad": map_box(entry["page_box"], to_photo, photo.size)}
    lines = [{"text": row["text"], "text_with_deletions": row["text_with_deletions"], "page_box": row["page_box"],
              "baseline": row["baseline"], "photo_quad": map_box(row["page_box"], to_photo, photo.size),
              "words": [mapped(w) for w in row["words"]], "chars": [mapped(c) for c in row["chars"]]}
             for row in writing.pop("rows")]
    writing["marks"] = [mapped(m) for m in writing["marks"]]
    meta = {
        "font": font_path.split("/")[-1], "font_is_handwriting": handwriting,
        "hand": writer["hand"], "pen_writer": writer["pen"] if writer["hand"] == "pen" else None,
        "script": script, "size_factor": size_factor,
        "paper": paper, "pen": pen, "writer": writer, **writing,
        "profile": label, "stains": stains, "edges": edges, "texture": texture, "ink_bleed": bleed, "wrinkles": wrinkles, "folds": folds, "camera": camera, "lines": lines,
    }
    if keep_page:
        return photo, meta, page          # page: after wear (stains, edges, texture, wrinkles, folds), before the camera
    return photo, meta
