import os
import random
from collections import Counter

import numpy as np
import pytest

from synthetic_handwriting import markup, render, scene

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")


def test_surfaces_are_deterministic():
    for kind in scene.SURFACES:
        a, ma = scene.surface_texture(kind, 300, 400, random.Random(1))
        b, mb = scene.surface_texture(kind, 300, 400, random.Random(1))
        assert np.array_equal(a, b) and ma == mb and a.shape == (300, 400, 3)


def test_every_surface_has_texture_at_large_and_small_scale():
    for kind in scene.SURFACES:
        tex, _ = scene.surface_texture(kind, 600, 800, random.Random(2))
        lum = tex.mean(axis=2)
        coarse = lum.reshape(30, 20, 40, 20).mean(axis=(1, 3))
        assert coarse.std() > 1.0, f"{kind}: flat at a large scale"
        assert np.abs(np.diff(lum, axis=1)).mean() > 0.4, f"{kind}: smooth at a small scale"


def test_wood_grain_runs_along_the_planks():
    for s in range(4):
        tex, meta = scene.surface_texture("wood", 600, 800, random.Random(s))
        lum = tex.mean(axis=2)
        along, across = (1, 0) if meta["planks"] == "horizontal" else (0, 1)
        assert np.abs(np.diff(lum, axis=along)).mean() < 0.7 * np.abs(np.diff(lum, axis=across)).mean()


def test_surface_kinds_vary():
    kinds = Counter(scene.pick_surface(random.Random(s)) for s in range(200))
    assert set(kinds) == set(scene.SURFACES)


def _page_alpha(seed):
    """A tilted sheet in the middle of a 1500 x 2000 frame."""
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:2000, 0:1500].astype(np.float32)
    t = np.radians(rng.uniform(-6, 6))
    u = (xx - 750) * np.cos(t) + (yy - 1000) * np.sin(t)
    v = -(xx - 750) * np.sin(t) + (yy - 1000) * np.cos(t)
    return ((np.abs(u) < 560) & (np.abs(v) < 720)).astype(np.float32)


def test_clutter_never_covers_the_page():
    placed = 0
    for s in range(30):
        alpha = _page_alpha(s)
        img = np.full((2000, 1500, 3), 120, np.float32)
        out, items, mask = scene.add_clutter(img, alpha, random.Random(s), (8, 8))
        assert not ((mask > 0.05) & (alpha > 0)).any(), s
        assert len(items) == len({id(i) for i in items})
        placed += len(items)
        if not items:
            assert np.array_equal(out, img)
    assert placed >= 15


def test_clutter_kinds_vary():
    kinds = Counter()
    for s in range(80):
        _, items, _ = scene.add_clutter(np.full((2000, 1500, 3), 120, np.float32), _page_alpha(s),
                                        random.Random(s), (8, 8))
        kinds.update(i["kind"] for i in items)
    assert set(kinds) == set(scene.CLUTTER)


@pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                    reason="run: python -m synthetic_handwriting.fonts fetch")
def test_photo_records_the_table_and_clutter_is_off_unless_asked():
    letter = markup.parse("Dear Grandma\nLeo")
    placed = 0
    for s in range(6):
        _, meta = render.render_letter(letter, FONTS, random.Random(s))
        assert meta["camera"]["background"] in scene.SURFACES and meta["camera"]["clutter"] == []
        _, meta = render.render_letter(letter, FONTS, random.Random(s), clutter=True)
        placed += len(meta["camera"]["clutter"])
    assert placed > 0
