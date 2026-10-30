import os
import random

import numpy as np
import pytest

from synthetic_handwriting import markup, render, writing

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")

TEXT = "Dear Grandma,\nI want a bike.\nLeo"


def draw(seed, text=TEXT, **kwargs):
    return render.render_letter(markup.parse(text), FONTS, random.Random(seed), **kwargs)


@needs_fonts
def test_fixed_settings_reach_the_page():
    _, meta = draw(1, settings={"pen.kind": "marker", "hand.hand": "glyph", "page.paper.kind": "plain"})
    assert meta["pen"]["type"] == "marker"
    assert meta["hand"] == "glyph"
    assert meta["paper"]["kind"] == "plain"


@needs_fonts
def test_label_reproduces_the_page():
    a, meta = draw("r:1")
    assert meta["profile"]["name"] == "random"
    b, _ = draw("r:1", settings=meta["profile"]["settings"], variation=0)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@needs_fonts
def test_doodles_do_not_move_the_writing_or_the_stains():
    _, none = draw(5, settings={"habits.doodles": 0})
    _, some = draw(5, settings={"habits.doodles": 3})
    assert [r["page_box"] for r in none["lines"]] == [r["page_box"] for r in some["lines"]]
    assert none["stains"] == some["stains"]


@needs_fonts
def test_variation_zero_fixes_the_writer():
    metas = [draw(seed, profile="default", variation=0)[1] for seed in (1, 2, 3, 4)]
    assert all(m["writer"] == metas[0]["writer"] and m["pen"] == metas[0]["pen"] for m in metas)


@needs_fonts
def test_unwritable_font_falls_back_and_says_so():
    _, meta = draw(1, text="مرحبا يا جدتي\nأريد دراجة", font="Kalam-Regular.ttf")
    assert meta["font"] != "Kalam-Regular.ttf"
    assert meta["profile"]["font_fallback"] == "Kalam-Regular.ttf"


def test_make_writer_keeps_its_keys():
    assert set(writing.make_writer(random.Random(1))) == {
        "mess", "slant", "sx", "sy", "weight", "spacing", "mirror_p", "retrace_p", "blob_p", "hand", "pen",
        "letterforms", "gap_mean", "gap_sd", "size", "size_drift", "size_trend", "cap_scale", "bounce", "squeeze",
        "fix_p", "cross_style", "underline_p", "doodles", "signoff_p", "dry_rate", "dry_floor"}


@needs_fonts
def test_page_settings_reach_the_page():
    _, meta = draw(2, settings={"page.stains.count": 2, "page.folds.horizontal_p": 0,
                                "page.folds.vertical_p": 0, "page.wrinkles.level": "crumpled",
                                "photo.surface": "cloth", "photo.rotation": 3.0, "photo.jpeg_quality": 60})
    assert len(meta["stains"]) == 2
    assert meta["folds"] == {"horizontal": 0, "vertical": 0}
    assert meta["wrinkles"]["level"] == "crumpled"
    assert meta["camera"]["background"] == "cloth"
    assert meta["camera"]["rotation_deg"] == 3.0
    assert meta["camera"]["jpeg_quality"] == 60


@needs_fonts
def test_camera_change_leaves_the_page_alone():
    _, _, flat = draw(4, keep_page=True, settings={"photo.rotation": 0})
    _, _, tilted = draw(4, keep_page=True, settings={"photo.rotation": 5})
    assert np.array_equal(np.asarray(flat), np.asarray(tilted))


def test_writing_size_follows_the_setting_and_keeps_the_thick_pen_cap():
    paper = {"kind": "lined", "line_gap": 88, "top": 230, "tint": (250, 250, 250), "torn_edge": False}
    letter = markup.parse("Dear Grandma,\nplease a kite")

    def font_size(size, kind):
        rng = random.Random(3)
        w = writing.make_writer(rng)
        w["size"] = size
        _, meta = writing.write_text(letter.lines, os.path.join(FONTS, "Kalam-Regular.ttf"), "latin", paper,
                                     {"type": kind, "colour": (20, 20, 25)}, w, rng)
        return meta["font_size"]
    assert font_size(0.85, "ballpoint") > font_size(0.6, "ballpoint")
    # a marker writes bigger, but never past 0.9 of the line gap, as before profiles existed
    assert font_size(0.8, "marker") == font_size(0.95, "marker")


@needs_fonts
def test_felt_pen_bleed_follows_an_explicit_setting():
    _, meta = draw(3, camera=False, settings={"pen.kind": "felt", "page.bleed.p": 0})
    assert meta["pen"]["type"] == "felt" and meta["ink_bleed"] == 0
    _, meta = draw(3, camera=False, settings={"pen.kind": "felt"})
    assert meta["ink_bleed"] != 0
