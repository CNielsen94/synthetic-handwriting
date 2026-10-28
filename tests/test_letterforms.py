import os
import random
from collections import Counter

import numpy as np
import pytest

from synthetic_handwriting import letterforms, markup, render
from synthetic_handwriting.shaping import get_font

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")
MAIN = os.path.join(FONTS, "Kalam-Regular.ttf")


def _sources(mix=0.5, slip=0.0, big=0.0, seed=1):
    forms = {"mix": mix, "slip": slip, "crossed": [], "big_lower_p": big}
    donors = letterforms.donor_fonts(MAIN, "latin", random.Random(seed), pen=True)
    return letterforms.LetterSources(MAIN, donors, forms, 60, "latin"), donors


def test_donors_are_other_handwriting_fonts_for_the_same_script():
    donors = letterforms.donor_fonts(MAIN, "latin", random.Random(3), pen=True)
    assert 1 <= len(donors) <= 2 and MAIN not in donors
    assert letterforms.donor_fonts(os.path.join(FONTS, "ArefRuqaa-Regular.ttf"), "arabic",
                                   random.Random(3), pen=True) == []      # joining scripts never mix


def test_latin_letters_are_never_borrowed_from_cjk_fonts():
    # their Latin letters are an afterthought, and traced small an s can look like an 8
    seen = set()
    for s in range(60):
        seen.update(os.path.basename(d) for d in letterforms.donor_fonts(MAIN, "latin", random.Random(s), pen=True))
    assert not seen & {"KleeOne-Regular.ttf", "Yomogi-Regular.ttf", "Gaegu-Regular.ttf", "NanumPenScript-Regular.ttf"}
    assert len(seen) >= 5


def test_a_writer_keeps_one_form_per_letter():
    src, _ = _sources(mix=0.5, slip=0.0)
    rng = random.Random(2)
    picks = {}
    for _ in range(20):
        for ch in "abcdefghijklmnop":
            picks.setdefault(ch, set()).add(src.pick(ch, rng)[0])
    assert all(len(p) == 1 for p in picks.values())
    assert len({next(iter(p)) for p in picks.values()}) >= 2       # but letters come from more than one font


def test_slips_are_rare():
    src, _ = _sources(mix=0.4, slip=0.05)
    rng = random.Random(4)
    for ch in "abcdefgh":
        src.pick(ch, rng)
    changed = sum(src.pick(ch, rng)[0] != src.chosen[ch] for _ in range(100) for ch in "abcdefgh")
    assert 0 < changed < 0.12 * 800


def test_donor_letters_are_scaled_to_the_same_x_height():
    src, donors = _sources(mix=1.0)
    rng = random.Random(5)
    path, text, scale = src.pick("x", rng)
    assert path != MAIN
    main_h = get_font(MAIN, 60).extent("x")[0]                       # height above the baseline
    donor_h = get_font(path, int(round(60 * scale))).extent("x")[0]
    assert abs(donor_h - main_h) <= 0.12 * main_h


def test_big_lowercase_is_drawn_as_its_capital_but_kept_lowercase_in_the_text():
    src, _ = _sources(mix=0.0, big=1.0)
    path, text, scale = src.pick("s", random.Random(6))
    assert text == "S" and scale < 1
    assert src.pick("a", random.Random(6))[1] == "a"       # only letters whose capital is just a bigger shape


def test_crossed_seven_adds_a_bar_across_its_middle():
    font = get_font(MAIN, 80)
    arr = font.render("7")[0]
    crossed = letterforms.add_crossbar(arr.copy(), "7", 80)
    extra = (crossed > 0.5) & ~(arr > 0.5)
    rows = np.nonzero(extra.any(axis=1))[0]
    ink_rows = np.nonzero((arr > 0.5).any(axis=1))[0]
    assert extra.sum() > 30
    mid = (ink_rows[0] + ink_rows[-1]) / 2
    assert abs(rows.mean() - mid) < 0.25 * (ink_rows[-1] - ink_rows[0])


def test_writers_vary_in_how_much_they_mix():
    mixes = Counter(letterforms.sample_letterforms(random.Random(s))["mix"] > 0 for s in range(100))
    assert mixes[True] > 30 and mixes[False] > 20


def test_render_records_letterforms_and_keeps_the_transcription():
    letter = markup.parse("Dear Grandma,\nso cozy, 7 sox and 0 zips\nLeo")
    for s in range(8):
        _, meta = render.render_letter(letter, FONTS, random.Random(s), font="Kalam-Regular.ttf")
        lf = meta["letterforms"]
        assert {"donors", "sources", "crossed", "big_lower"} <= set(lf)
        assert " ".join(l["text"] for l in meta["lines"]).split() == letter.transcription.split()
