import os
import random

import numpy as np
import pytest
from skimage.morphology import binary_dilation, disk

from synthetic_handwriting import shaping

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
FONT = os.path.join(FONTS, "Kalam-Regular.ttf")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                reason="run: python -m synthetic_handwriting.fonts fetch")


def mods():
    from synthetic_handwriting.pen import pen, skeleton
    return pen, skeleton


def test_draw_is_deterministic_per_seed():
    pen, skeleton = mods()
    s, _, _ = skeleton.strokes_for(FONT, "g", 100)
    w = pen.sample_pen_writer(random.Random(1), 0.3)
    a = pen.draw(s, (300, 300), 100, w, random.Random(5))
    b = pen.draw(s, (300, 300), 100, w, random.Random(5))
    assert np.array_equal(a, b)


def test_two_writers_differ_but_stay_near_the_letter():
    pen, skeleton = mods()
    mask, _, _ = shaping.get_font(FONT, 100).render("g")
    s, _, _ = skeleton.strokes_for(FONT, "g", 100)
    a = pen.draw(s, mask.shape, 100, pen.sample_pen_writer(random.Random(1), 0.0), random.Random(0))
    b = pen.draw(s, mask.shape, 100, pen.sample_pen_writer(random.Random(2), 1.0), random.Random(0))
    ink = (a > 0.5) | (b > 0.5)          # the canvas is ~98% empty; compare where there is ink
    assert np.abs(a - b)[ink].mean() > 0.1
    near = binary_dilation(mask > 0.5, disk(12))
    for m in (a, b):
        assert (m > 0.5)[~near].sum() < 0.05 * (m > 0.5).sum()


def test_wider_nib_means_more_ink():
    pen, skeleton = mods()
    s, _, _ = skeleton.strokes_for(FONT, "m", 100)
    w = pen.sample_pen_writer(random.Random(1), 0.3)
    thin = pen.draw(s, (300, 300), 100, {**w, "nib": 3}, random.Random(0))
    thick = pen.draw(s, (300, 300), 100, {**w, "nib": 10}, random.Random(0))
    assert thick.sum() > 1.8 * thin.sum()


def test_pressure_release_lightens_the_end_of_a_stroke():
    pen, _ = mods()
    stroke = [np.array([[20, 50], [180, 50]], np.float32)]          # one long horizontal stroke
    base = {**pen.sample_pen_writer(random.Random(3), 0.0), "wobble": 0, "tremor": 0, "overshoot": 0,
            "rounding": 0, "speed_width": 0, "nib": 8, "attack": 0.0}
    def ends(writer):
        m = pen.draw(stroke, (100, 200), 100, writer, random.Random(0))
        cols = m.max(axis=0)
        return cols[25:45].mean(), cols[155:175].mean()
    start, end = ends({**base, "release": 1.0})
    assert end < start - 0.2
    start0, end0 = ends({**base, "release": 0.0})
    assert abs(end0 - start0) < 0.05


def test_pressure_flows_across_strokes_without_jumps():
    # a letter is traced as several strokes; the darkness must not snap back
    # to full where one stroke continues another
    pen, _ = mods()
    halves = [np.array([[20, 50], [100, 50]], np.float32), np.array([[100, 50], [180, 50]], np.float32)]
    w = {**pen.sample_pen_writer(random.Random(3), 0.0), "wobble": 0, "tremor": 0, "overshoot": 0,
         "rounding": 0, "speed_width": 0, "nib": 8, "attack": 0.0, "release": 1.0}
    cols = pen.draw(halves, (100, 200), 100, w, random.Random(0)).max(axis=0)
    steps = np.abs(np.diff(cols[25:175]))
    assert steps.max() < 0.08                       # a gradient, no step
    assert cols[25:45].mean() - cols[155:175].mean() > 0.2


def test_empty_strokes_draw_nothing():
    pen, _ = mods()
    assert pen.draw([], (50, 50), 100, pen.sample_pen_writer(random.Random(0), 0.5), random.Random(0)).sum() == 0


def test_writer_ranges_and_child_like_shift():
    pen, _ = mods()
    adults = [pen.sample_pen_writer(random.Random(i), 0.0) for i in range(200)]
    kids = [pen.sample_pen_writer(random.Random(i), 1.0) for i in range(200)]
    for w in adults + kids:
        assert 3 <= w["nib"] <= 12 and 0.6 <= w["pressure"] <= 1.2
        assert all(0 <= w[k] <= 1 for k in ("wobble", "tremor", "overshoot", "speed_width", "rounding",
                                            "attack", "release"))
    for k in ("wobble", "tremor", "rounding"):
        assert np.mean([w[k] for w in kids]) > np.mean([w[k] for w in adults]) + 0.15
