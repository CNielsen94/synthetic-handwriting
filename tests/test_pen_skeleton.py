import os
import time

import numpy as np
import pytest
import skimage.morphology

from synthetic_handwriting import shaping

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
FONT = os.path.join(FONTS, "Kalam-Regular.ttf")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")


def skeleton():
    from synthetic_handwriting.pen import skeleton
    return skeleton


def test_vertical_bar_is_one_stroke():
    strokes, _, _ = skeleton().strokes_for(FONT, "l", 120)
    assert len(strokes) == 1
    xs, ys = strokes[0][:, 0], strokes[0][:, 1]
    assert ys.max() - ys.min() > 3 * (xs.max() - xs.min())


def test_loop_letter_traces_a_closed_path():
    strokes, _, _ = skeleton().strokes_for(FONT, "o", 120)
    longest = max(strokes, key=len)
    assert np.linalg.norm(longest[0] - longest[-1]) < 6


def test_strokes_cover_the_skeleton():
    for ch in "ABkxT":
        mask, _, _ = shaping.get_font(FONT, 120).render(ch)
        skel = skimage.morphology.skeletonize(mask > 0.5)
        covered = np.zeros_like(skel)
        for s in skeleton().strokes_for(FONT, ch, 120)[0]:
            covered[s[:, 1].round().astype(int), s[:, 0].round().astype(int)] = True
        assert covered[skel].mean() > 0.95, ch


def test_dots_survive_as_strokes():
    # the i-dot and the dot under Arabic jeem thin to one or two skeleton pixels
    i_strokes, _, _ = skeleton().strokes_for(FONT, "i", 120)
    assert len(i_strokes) == 2
    arabic = os.path.join(FONTS, "PlaypenSansArabic.ttf")
    with_dot, _, _ = skeleton().strokes_for(arabic, "ج", 120)
    without, _, _ = skeleton().strokes_for(arabic, "ح", 120)
    assert len(with_dot) == len(without) + 1


def test_blank_glyph_gives_no_strokes():
    assert skeleton().strokes_for(FONT, " ", 120)[0] == []
    assert skeleton().trace(np.zeros((40, 40), np.float32)) == []


def test_small_glyph_still_traces():
    assert len(skeleton().strokes_for(FONT, "a", 20)[0]) >= 1


def test_dense_han_glyph_traces_fast_and_caches():
    line = "亲爱的圣诞老人我想要一个乐高城堡和一只小狗请给驯鹿吃胡萝卜谢谢你今年我很乖每天都帮妈妈洗碗再见小雨"
    han = os.path.join(FONTS, "LongCang-Regular.ttf")
    t = time.time()
    for ch in line:
        skeleton().strokes_for(han, ch, 80)
    assert time.time() - t < 5
    t = time.time()
    for ch in line:
        skeleton().strokes_for(han, ch, 80)
    assert time.time() - t < 0.2


def test_brush_and_plain_fonts_are_excluded():
    sk = skeleton()
    assert not sk.pen_ok(os.path.join(FONTS, "MaShanZheng-Regular.ttf"))
    assert not sk.pen_ok(os.path.join(FONTS, "NotoSansGeorgian.ttf"))
    assert sk.pen_ok(FONT)
