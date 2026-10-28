"""Which shape a writer gives each letter.

A writer starts from one font, but real people settle on their own forms:
a single- or double-storey a, a crossed 7, a big S in the middle of a word.
Each writer here may take some letters from one or two donor fonts of the same
script, chosen once per letter and kept (with the odd slip back), cross some
characters, and write a few lowercase letters as larger capital shapes. The
transcription never changes: these are ways of writing the same letter.
"""
import os

import numpy as np
from PIL import Image, ImageDraw

from .fonts import MID_CHAR, WORD_LEVEL, covers, load_registry
from .pen.skeleton import pen_ok
from .shaping import get_font

# capitals that are just a bigger version of the lowercase shape
BIG_LOWER = set("cosvwxzkp")
CROSSABLE = {"7": 0.3, "z": 0.12, "Z": 0.15, "0": 0.1}
CJK = {"han", "japanese", "hangul"}


def sample_letterforms(rng):
    return {
        "mix": rng.choice([0, 0, 0, 0.15, 0.3, 0.45]),
        "slip": rng.choice([0, 0.02, 0.05]),
        "crossed": sorted(c for c, p in CROSSABLE.items() if rng.random() < p),
        "big_lower_p": rng.choice([0, 0, 0, 0, 0.03, 0.08]),
    }


def donor_fonts(font_path, script, rng, pen):
    """One or two other handwriting fonts for the same script to borrow letters
    from; none for scripts whose letters join or stack into words."""
    if script in WORD_LEVEL:
        return []
    font_dir, name = os.path.dirname(font_path), os.path.basename(font_path)
    registry = load_registry(font_dir)
    # a font made for CJK covers Latin as an afterthought: never borrow those letters
    foreign = set() if script in CJK else CJK
    cands = sorted(n for n, info in registry.items()
                   if n != name and info["handwriting"] and script in info["scripts"]
                   and not foreign & set(info["scripts"]) and (not pen or pen_ok(os.path.join(font_dir, n))))
    if not cands:
        return []
    return [os.path.join(font_dir, n) for n in rng.sample(cands, min(len(cands), rng.choice([1, 1, 2])))]


class LetterSources:
    """Settles, per character, which font a writer takes it from and how it is drawn."""

    def __init__(self, main, donors, forms, base_size, script):
        self.main, self.donors, self.forms, self.script = main, donors, forms, script
        self.base_size = base_size
        self.chosen = {}
        self.scale = {}
        self.big = 0
        xh = get_font(main, base_size).extent(MID_CHAR.get(script, "x"))[0]
        for d in donors:
            dh = get_font(d, base_size).extent(MID_CHAR.get(script, "x"))[0]
            self.scale[d] = xh / dh if dh else 1.0
        self.cap_scale = 1.0
        if script == "latin":
            cap = sum(get_font(main, base_size).extent("X"))
            self.cap_scale = min(1.0, 1.3 * xh / cap) if cap else 1.0

    def pick(self, text, rng):
        """(font path, text to draw, size factor) for one unit of `text`."""
        if len(text) != 1 or not self.donors or not self.forms["mix"]:
            path = self.main
        else:
            if text not in self.chosen:
                usable = [d for d in self.donors if covers(d, text)]
                self.chosen[text] = rng.choice(usable) if usable and rng.random() < self.forms["mix"] else self.main
            path = self.chosen[text]
            if rng.random() < self.forms["slip"]:
                others = [p for p in [self.main] + self.donors if p != path and covers(p, text)]
                if others:
                    path = rng.choice(others)
        scale = self.scale.get(path, 1.0)
        if text in BIG_LOWER and rng.random() < self.forms["big_lower_p"] and covers(path, text.upper()):
            self.big += 1
            return path, text.upper(), scale * self.cap_scale
        return path, text, scale

    def summary(self):
        return {"donors": [os.path.basename(d) for d in self.donors],
                "sources": {c: os.path.basename(p) for c, p in sorted(self.chosen.items()) if p != self.main},
                "crossed": self.forms["crossed"], "big_lower": self.big}


def add_crossbar(arr, text, size):
    """Draw the bar a writer adds across 7, z and Z, or the slash through 0, onto a
    glyph image (values 0..1) in place, and return it."""
    ys, xs = np.nonzero(arr > 0.3)
    if not len(ys):
        return arr
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    width = max(2, round(size * 0.05))
    im = Image.fromarray((arr * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    if text == "0":
        d.line([(x0 + 0.2 * w, y1 - 0.12 * h), (x1 - 0.2 * w, y0 + 0.12 * h)], fill=255, width=width)
    else:
        cy = y0 + 0.52 * h
        cx = x0 + (0.45 if text == "7" else 0.5) * w
        half = (0.32 if text == "7" else 0.3) * w + width
        d.line([(cx - half, cy + 0.03 * h), (cx + half, cy - 0.03 * h)], fill=255, width=width)
    return np.maximum(arr, np.asarray(im, np.float32) / 255)
