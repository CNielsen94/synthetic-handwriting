import os
import random

import numpy as np
import pytest

from synthetic_handwriting import markup, render, writing

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")


def test_line_texts_match_the_transcription():
    letter = markup.parse("Dear Santa,\n\nI want a {bik|bike} and ~~a~~ one kite.\nLeo")
    _, meta = render.render_letter(letter, FONTS, random.Random(4))
    lines = [l["text"] for l in meta["lines"]]
    expected = [l for l in letter.transcription.splitlines() if l.strip()]
    assert " ".join(lines).split() == " ".join(expected).split()


def test_boxes_and_quads_lie_inside_page_and_photo():
    _, meta = render.render_letter(markup.parse("Dear Santa,\nplease a bike\nLeo"), FONTS, random.Random(2))
    assert len(meta["lines"]) == 3
    for l in meta["lines"]:
        x0, y0, x1, y1 = l["page_box"]
        assert 0 <= x0 < x1 <= writing.W and 0 <= y0 < y1 <= writing.H
        for x, y in l["photo_quad"]:
            assert 0 <= x <= 1500 and 0 <= y <= 2000
    tops = [l["page_box"][1] for l in meta["lines"]]
    assert tops == sorted(tops)                          # lines run down the page


def test_boxes_hold_all_their_ink_and_stay_near_their_line():
    # write directly so the ink layer can be checked against the boxes
    for seed in range(6):
        rng = random.Random(seed)
        paper = {"kind": "lined", "line_gap": 88, "top": 230, "tint": (250, 250, 250), "torn_edge": False}
        letter = markup.parse("Dear Santa, I really want a kite,\nplease, and a big red bike,\nLove from Leo,")
        writer = writing.make_writer(rng)
        layer, meta = writing.write_text(letter.lines, os.path.join(FONTS, "Kalam-Regular.ttf"), "latin",
                                         paper, {"type": "pen", "colour": (20, 20, 25)}, writer, rng)
        alpha = np.asarray(layer.getchannel("A")) > 40
        inside = np.zeros_like(alpha)
        for row in meta["rows"]:
            x0, y0, x1, y1 = row["page_box"]
            inside[y0:y1, x0:x1] = True
            assert y1 - y0 < 1.3 * 88, "a box much taller than the line gap takes in its neighbours"
        assert (alpha & ~inside).sum() == 0, f"seed {seed}: ink outside every line box"


def test_rtl_line_text_is_logical_order():
    letter = markup.parse("عزيزي بابا نويل\nأريد دراجة")
    _, meta = render.render_letter(letter, FONTS, random.Random(1))
    assert meta["lines"][0]["text"] == "عزيزي بابا نويل"


def test_internal_matrices_are_not_left_in_the_metadata():
    _, meta = render.render_letter(markup.parse("Dear Santa\nLeo"), FONTS, random.Random(0))
    assert "rows" not in meta and "page_to_photo" not in meta["camera"]
