import os
import random
from collections import Counter

import numpy as np
import pytest

from synthetic_handwriting import markup, marks, render, writing

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")
KALAM = os.path.join(FONTS, "Kalam-Regular.ttf")
PAPER = {"kind": "lined", "line_gap": 88, "top": 230, "tint": (250, 250, 250), "torn_edge": False}
TEXT = "Dear Grandma, I really want a kite,\nplease, and a big red bike for the garden,\nLove from Leo,"


def _write(seed, pen=None, **hand):
    rng = random.Random(seed)
    writer = writing.make_writer(rng)
    writer.update(hand)
    pen = pen or {"type": "ballpoint", "colour": (20, 20, 25)}
    return writing.write_text(markup.parse(TEXT).lines, KALAM, "latin", PAPER, pen, writer, rng)


# ---------------------------------------------------------------- text helpers

def test_misspellings_are_wrong_but_close():
    rng = random.Random(1)
    word = list("garden")
    for _ in range(50):
        wrong = writing.misspell(word, rng)
        assert wrong != word and 1 <= len(wrong) <= len(word) + 1


def test_row_text_keeps_deletions_only_when_asked():
    units = [("w", True, 0, 0, None), ("n", True, 0, 0, None)]
    items = [{"units": units, "gap": 5}, {"units": [("w", False, 0, 0, None), ("e", False, 0, 0, None)], "gap": 0}]
    assert writing.row_text(items) == "we"
    assert writing.row_text(items, deletions=True) == "~~wn~~ we"
    caret = {"units": [("o", False, 0, 0, None)], "gap": 0.0, "space": True}
    we = {**items[1], "gap": 5}
    assert writing.row_text([we, caret, items[1]]) == "we o we"


# ---------------------------------------------------------------- spacing and size

@needs_fonts
def test_writers_space_words_differently():
    def mean_gap(seed, gap_mean):
        _, meta = _write(seed, gap_mean=gap_mean, gap_sd=0.05, fix_p=0)
        gaps = []
        for row in meta["rows"]:
            ws = [w["page_box"] for w in row["words"]]
            gaps += [b[0] - a[2] for a, b in zip(ws, ws[1:])]
        return np.mean(gaps)
    assert mean_gap(3, 2.0) > 1.4 * mean_gap(3, 0.8)


@needs_fonts
def test_a_squeezing_writer_stays_inside_the_page():
    for s in range(6):
        _, meta = _write(s, squeeze=0.12, fix_p=0)
        assert all(r["page_box"][2] < writing.W - 60 for r in meta["rows"])


# ---------------------------------------------------------------- corrections

@needs_fonts
def test_corrections_never_change_the_text():
    expected = " ".join(markup.parse(TEXT).transcription.split())
    kinds = Counter()
    for s in range(16):
        _, meta = _write(s, fix_p=0.35)
        assert " ".join(r["text"] for r in meta["rows"]) == expected, s
        kinds.update(c["kind"] for c in meta["corrections"])
    assert {"false_start", "overwrite", "caret"} <= set(kinds)


@needs_fonts
def test_false_starts_show_in_the_deletions_text():
    for s in range(20):
        _, meta = _write(s, fix_p=0.35)
        if any(c["kind"] == "false_start" for c in meta["corrections"]):
            assert any("~~" in r["text_with_deletions"] for r in meta["rows"])
            return
    pytest.fail("no false start in 20 letters")


@needs_fonts
def test_an_insertion_sits_above_its_line_and_inside_its_box():
    found = 0
    for s in range(30):
        _, meta = _write(s, fix_p=0.35)
        for row in meta["rows"]:
            for w in row["words"]:
                if w.get("inserted"):
                    found += 1
                    assert w["page_box"][3] < row["baseline"] + 5
                    rb = row["page_box"]
                    assert rb[1] <= w["page_box"][1] and w["page_box"][3] <= rb[3]
    assert found


@needs_fonts
def test_rubbed_out_ghosts_are_labelled_inside_their_line():
    pencil = {"type": "pencil", "colour": (75, 75, 80)}
    for s in range(40):
        _, meta = _write(s, pen=pencil, fix_p=0.4)
        ghosts = [c for c in meta["corrections"] if c["kind"] == "ghost"]
        if ghosts:
            g = ghosts[0]
            boxes = [r["page_box"] for r in meta["rows"]]
            assert any(b[0] <= g["page_box"][0] and g["page_box"][2] <= b[2] + 1 for b in boxes)
            assert g["ghost"] != g["word"]
            return
    pytest.fail("no ghost in 40 pencil letters")


# ---------------------------------------------------------------- pens

def test_every_pen_kind_is_chosen():
    kinds = Counter(writing.choose_pen(random.Random(s))["type"] for s in range(600))
    assert set(kinds) == set(writing.PEN_KINDS)
    assert writing.pen_kind({"type": "pen"}) is writing.PEN_KINDS["ballpoint"]     # older labels


@needs_fonts
def test_a_marker_lays_down_more_ink_than_a_ballpoint():
    def ink(kind):
        layer, _ = _write(5, pen={"type": kind, "colour": (20, 20, 25)}, fix_p=0, doodles=0, underline_p=0,
                          signoff_p=0)
        return (np.asarray(layer.getchannel("A")) > 60).sum()
    assert ink("marker") > 1.3 * ink("ballpoint")


def test_crayon_and_pencil_have_grain_inks_do_not():
    assert writing.ink_grain("ballpoint", random.Random(1)) is None
    for kind in ("pencil", "crayon"):
        g = writing.ink_grain(kind, random.Random(1))
        assert g.shape == (writing.H, writing.W) and 0.1 < g.std() < 0.5


@needs_fonts
def test_a_drying_pen_skips():
    from synthetic_handwriting.shaping import get_font
    from PIL import Image
    writer = writing.make_writer(random.Random(2))
    writer["hand"] = "glyph"
    font = get_font(KALAM, 90)

    def ink(skips):
        layer = Image.new("RGBA", (writing.W, writing.H), (0, 0, 0, 0))
        writing.draw_unit(layer, "m", 300, 300, font, (20, 20, 25, 255), writer, 0.3, random.Random(9), None,
                          skips=skips)
        return np.asarray(layer.getchannel("A"), np.float32).sum()
    assert ink(1.0) < 0.8 * ink(0.0)


# ---------------------------------------------------------------- marks

def test_every_doodle_draws_inside_its_box():
    from PIL import Image
    pen = {"wobble": 0.3, "tremor": 0.2, "overshoot": 0.3, "nib": 6, "speed_width": 0.3, "pressure": 1.0,
           "rounding": 0.3, "attack": 0.5, "release": 0.5, "child_like": 0.5}
    for kind in marks.DOODLES:
        layer = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
        strokes, w = marks.doodle_strokes(kind, 120, random.Random(1))
        box = marks.draw_strokes(layer, strokes, 200, 200, 70, pen, (20, 20, 25, 255), random.Random(2))
        assert box, kind
        assert 170 <= box[0] and box[2] <= 200 + w + 30 and 170 <= box[1] and box[3] <= 350, kind


def test_doodles_keep_off_the_writing():
    from PIL import Image
    pen = {"wobble": 0.3, "tremor": 0.2, "overshoot": 0.3, "nib": 6, "speed_width": 0.3, "pressure": 1.0,
           "rounding": 0.3, "attack": 0.5, "release": 0.5, "child_like": 0.5}
    rows = [[200, 200 + 90 * k, 1500, 270 + 90 * k] for k in range(8)]
    for s in range(10):
        layer = Image.new("RGBA", (writing.W, writing.H), (0, 0, 0, 0))
        placed = marks.place_doodles(layer, 3, rows, 70, pen, (20, 20, 25, 255), random.Random(s))
        assert placed
        for m in placed:
            assert not marks.overlaps(m["page_box"], rows, 0), (s, m)


# ---------------------------------------------------------------- boxes in the labels

@needs_fonts
def test_word_and_character_boxes_spell_the_line():
    for s in range(6):
        _, meta = _write(s, fix_p=0.2)
        for row in meta["rows"]:
            visible = [w for w in row["words"] if not w.get("crossed")]
            assert " ".join(w["text"] for w in visible).split() == row["text"].split()
            assert "".join(c["text"] for c in row["chars"]) == row["text"].replace(" ", "")
            rb = row["page_box"]
            for b in [w["page_box"] for w in row["words"]] + [c["page_box"] for c in row["chars"]]:
                assert rb[0] <= b[0] < b[2] <= rb[2] and rb[1] <= b[1] < b[3] <= rb[3]


@needs_fonts
def test_render_maps_words_chars_and_marks_into_the_photo():
    letter = markup.parse("Dear Grandma,\nplease a bike\nLeo")
    seen_marks = 0
    for s in range(10):
        _, meta = render.render_letter(letter, FONTS, random.Random(s))
        for line in meta["lines"]:
            assert line["words"] and line["chars"] and "text_with_deletions" in line
            for e in line["words"] + line["chars"]:
                assert len(e["photo_quad"]) == 4
        for m in meta["marks"]:
            assert len(m["photo_quad"]) == 4
            seen_marks += 1
    assert seen_marks
