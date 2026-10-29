import os
import random

import numpy as np
import pytest

from synthetic_handwriting import markup, render, writing

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")


def test_line_texts_match_the_transcription():
    letter = markup.parse("Dear Grandma,\n\nI want a {bik|bike} and ~~a~~ one kite.\nLeo")
    _, meta = render.render_letter(letter, FONTS, random.Random(4))
    lines = [l["text"] for l in meta["lines"]]
    expected = [l for l in letter.transcription.splitlines() if l.strip()]
    assert " ".join(lines).split() == " ".join(expected).split()


def test_boxes_and_quads_lie_inside_page_and_photo():
    _, meta = render.render_letter(markup.parse("Dear Grandma,\nplease a bike\nLeo"), FONTS, random.Random(2))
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
        letter = markup.parse("Dear Grandma, I really want a kite,\nplease, and a big red bike,\nLove from Leo,")
        writer = writing.make_writer(rng)
        layer, meta = writing.write_text(letter.lines, os.path.join(FONTS, "Kalam-Regular.ttf"), "latin",
                                         paper, {"type": "pen", "colour": (20, 20, 25)}, writer, rng)
        alpha = np.asarray(layer.getchannel("A")) > 40
        inside = np.zeros_like(alpha)
        for row in meta["rows"]:
            x0, y0, x1, y1 = row["page_box"]
            inside[y0:y1, x0:x1] = True
            assert y1 - y0 < 1.3 * 88, "a box much taller than the line gap takes in its neighbours"
        for m in meta["marks"]:                          # doodles lie outside the lines, in boxes of their own
            x0, y0, x1, y1 = m["page_box"]
            inside[y0:y1, x0:x1] = True
        assert (alpha & ~inside).sum() == 0, f"seed {seed}: ink outside every line and mark box"


def test_rows_carry_their_baseline_and_x_height():
    rng = random.Random(1)
    paper = {"kind": "lined", "line_gap": 88, "top": 230, "tint": (250, 250, 250), "torn_edge": False}
    letter = markup.parse("Dear Grandma,\nplease a bike\nLeo")
    layer, meta = writing.write_text(letter.lines, os.path.join(FONTS, "Kalam-Regular.ttf"), "latin",
                                     paper, {"type": "pen", "colour": (20, 20, 25)}, writing.make_writer(rng), rng)
    bases = [r["baseline"] for r in meta["rows"]]
    assert all(80 <= b1 - b0 <= 96 for b0, b1 in zip(bases, bases[1:]))
    assert 0 < meta["x_height"] < 88


def test_rows_stay_parallel_and_cannot_cross():
    # each row's own wave and tilt stay within a band around the page's shared
    # slope, so neighbouring rows (one line gap apart) never run into each other
    for kind in ("lined", "squared", "plain"):
        for seed in range(300):
            rng = random.Random(seed)
            slope = writing.page_slope(rng, kind)
            drift = writing.row_drift(rng, kind, gap=84, slope=slope)
            for x in range(0, 1300, 25):
                assert abs(drift(x) - slope * x) <= 0.12 * 84 + 1e-9, (kind, seed, x)
    # plain paper may slope a lot, lined paper hardly
    lined = [abs(writing.page_slope(random.Random(s), "lined")) for s in range(300)]
    plain = [abs(writing.page_slope(random.Random(s), "plain")) for s in range(300)]
    assert max(lined) <= 0.005 and max(plain) > 0.01


def test_rtl_line_text_is_logical_order():
    letter = markup.parse("عزيزي بابا نويل\nأريد دراجة")
    _, meta = render.render_letter(letter, FONTS, random.Random(1))
    assert meta["lines"][0]["text"] == "عزيزي بابا نويل"


def test_internal_matrices_are_not_left_in_the_metadata():
    _, meta = render.render_letter(markup.parse("Dear Grandma\nLeo"), FONTS, random.Random(0))
    assert "rows" not in meta and "page_to_photo" not in meta["camera"]


def test_wear_is_recorded_in_the_metadata():
    levels = set()
    for s in range(12):
        _, meta = render.render_letter(markup.parse("Dear Grandma\nLeo"), FONTS, random.Random(s))
        levels.add(meta["wrinkles"]["level"])
    assert levels >= {"flat", "light"}


def test_texture_and_bleed_are_recorded():
    _, meta = render.render_letter(markup.parse("Dear Grandma\nLeo"), FONTS, random.Random(3))
    assert {"age", "spots"} <= set(meta["texture"]) and 0 <= meta["ink_bleed"] <= 1
