"""Spike sheet for judging the simulated pen by eye: one row per writer
(child_like from 0 to 1, top to bottom), one column per script.

    uv run python scripts/pen_sheet.py --out out/pen_sheet.png [--writers 20] [--seed 0]
"""
import argparse
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synthetic_handwriting.pen import pen, skeleton  # noqa: E402
from synthetic_handwriting.shaping import get_font  # noqa: E402

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
# (label, text, font, draw a word at a time, right to left)
COLUMNS = [
    ("Latin", "Dear Grandma, I want a bike", "Kalam-Regular.ttf", False, False),
    ("Arabic", "عزيزي بابا نويل أريد دراجة", "PlaypenSansArabic.ttf", True, True),
    ("Han", "亲爱的圣诞老人我想要小狗", "LongCang-Regular.ttf", False, False),
    ("Devanagari", "प्रिय सांता मुझे साइकिल चाहिए", "Kalam-Regular.ttf", True, False),
]
CELL_W, CELL_H, SIZE = 900, 100, 48


def units(text, by_word):
    if by_word:
        return text.split(" ")
    return [c for c in text]


def write_cell(text, font_path, by_word, rtl, writer, rng):
    """Ink coverage of one cell: the text drawn unit by unit with the pen."""
    ink = np.zeros((CELL_H, CELL_W), np.float32)
    font = get_font(font_path, SIZE)
    space = font.advance(" ") or SIZE * 0.3
    pieces = units(text, by_word)
    if rtl:
        pieces = pieces[::-1]                 # place right-to-left words from the left edge
    x, baseline = 20.0, CELL_H * 0.68
    for u in pieces:
        if u == " ":
            x += space
            continue
        strokes, ox, by = skeleton.strokes_for(font_path, u, SIZE)
        mask, _, _ = font.render(u)
        drawn = pen.draw(strokes, mask.shape, SIZE, writer, rng) if strokes else mask
        h, w = drawn.shape
        px, py = int(round(x - ox)), int(round(baseline - by))
        x0, y0 = max(0, px), max(0, py)
        x1, y1 = min(CELL_W, px + w), min(CELL_H, py + h)
        if x1 > x0 and y1 > y0:
            region = ink[y0:y1, x0:x1]
            np.maximum(region, drawn[y0 - py:y1 - py, x0 - px:x1 - px], out=region)
        x += font.advance(u) + (space if by_word else 0)
    return ink


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--writers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t = time.time()
    label_w = 70
    sheet = Image.new("L", (label_w + CELL_W * len(COLUMNS), CELL_H * (a.writers + 1)), 255)
    d = ImageDraw.Draw(sheet)
    for c, (label, *_rest) in enumerate(COLUMNS):
        d.text((label_w + c * CELL_W + 20, 30), label, fill=0)
    for r in range(a.writers):
        child = r / max(1, a.writers - 1)
        writer = pen.sample_pen_writer(random.Random(f"{a.seed}:{r}"), child)
        d.text((5, CELL_H * (r + 1) + 40), f"c={child:.2f}", fill=0)
        for c, (_, text, font, by_word, rtl) in enumerate(COLUMNS):
            ink = write_cell(text, os.path.join(FONTS, font), by_word, rtl, writer, random.Random(f"{a.seed}:{r}:{c}"))
            cell = Image.fromarray(((1 - ink) * 255).astype(np.uint8))
            sheet.paste(cell, (label_w + c * CELL_W, CELL_H * (r + 1)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sheet.save(a.out)
    print(f"wrote {a.out} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
