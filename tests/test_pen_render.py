import os
import random

import pytest

from synthetic_handwriting import markup, render

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")


def draw(text, seed, hand, font=None):
    photo, meta = render.render_letter(markup.parse(text), FONTS, random.Random(seed), hand=hand, font=font)
    return photo, meta


def test_pen_render_is_deterministic():
    a, _ = draw("Dear Grandma,\nI want a bike.\nLeo", 3, "pen", "Kalam-Regular.ttf")
    b, _ = draw("Dear Grandma,\nI want a bike.\nLeo", 3, "pen", "Kalam-Regular.ttf")
    assert a.tobytes() == b.tobytes()


def test_pen_hand_is_recorded_and_differs_from_glyph_hand():
    a, meta_pen = draw("Dear Grandma,\nI want a bike.\nLeo", 3, "pen", "Kalam-Regular.ttf")
    b, meta_glyph = draw("Dear Grandma,\nI want a bike.\nLeo", 3, "glyph", "Kalam-Regular.ttf")
    assert meta_pen["hand"] == "pen" and meta_pen["pen_writer"] is not None
    assert meta_glyph["hand"] == "glyph" and meta_glyph["pen_writer"] is None
    assert meta_pen["font"] == meta_glyph["font"] == "Kalam-Regular.ttf"
    assert a.tobytes() != b.tobytes()


def test_brush_font_never_gets_the_pen_hand():
    _, meta = draw("亲爱的圣诞老人\n小雨", 0, "pen", "MaShanZheng-Regular.ttf")
    assert meta["hand"] == "glyph"


def test_blank_and_mark_units_do_not_crash():
    _, meta = draw("Dear Grandma ‍́ ok\nLeo", 1, "pen", "Kalam-Regular.ttf")
    assert meta["pen_fallback_units"] >= 0


def test_random_hand_mixes_pen_and_glyph():
    hands = [draw("Dear Grandma\nLeo", s, None, "Kalam-Regular.ttf")[1]["hand"] for s in range(12)]
    assert "pen" in hands and "glyph" in hands
