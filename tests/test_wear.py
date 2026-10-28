import math
import random
from collections import Counter

import numpy as np
from PIL import Image
from skimage.morphology import binary_erosion

from synthetic_handwriting import wear


def roundness(mask):
    """perimeter^2 / (4 pi area): 1.0 for a perfect disc, larger for ragged shapes."""
    area = mask.sum()
    perimeter = (mask & ~binary_erosion(mask)).sum()
    return perimeter ** 2 / (4 * math.pi * area)


def test_smooth_noise_is_deterministic_and_smooth():
    a = wear.smooth_noise((200, 300), 6, random.Random(1))
    b = wear.smooth_noise((200, 300), 6, random.Random(1))
    assert np.array_equal(a, b) and a.shape == (200, 300)
    assert np.abs(np.diff(a, axis=1)).max() < 0.2          # no pixel-to-pixel jumps
    assert a.std() > 0.1


def test_splashes_are_ragged_not_round():
    shapes = [wear.stain_patch("splash", random.Random(s))[0] > 0.3 for s in range(10)]
    assert all(m.sum() > 500 for m in shapes)
    assert np.median([roundness(m) for m in shapes]) > 1.5


def test_coffee_ring_outline_wobbles():
    alpha, _, _ = wear.stain_patch("ring", random.Random(3))
    h, w = alpha.shape
    cy, cx = h / 2, w / 2
    radii = []
    for k in range(36):
        t = 2 * math.pi * k / 36
        ray = [alpha[int(cy + r * math.sin(t)), int(cx + r * math.cos(t))] for r in range(int(min(h, w) / 2) - 1)]
        if max(ray) > 0.2:
            radii.append(int(np.argmax(ray)))
    assert len(radii) >= 10 and np.std(radii) > 1.5


def test_stain_kinds_vary_across_pages():
    page = Image.new("RGBA", (wear.W, wear.H), (245, 240, 230, 255))
    kinds = Counter()
    for s in range(80):
        _, stains = wear.add_stains(page, random.Random(s))
        kinds.update(st["kind"] for st in stains)
    assert set(kinds) >= {"ring", "splash", "water", "fingerprint", "eraser"}


def test_add_stains_is_deterministic_and_darkens_only():
    page = Image.new("RGBA", (wear.W, wear.H), (245, 240, 230, 255))
    a, sa = wear.add_stains(page, random.Random(7))
    b, sb = wear.add_stains(page, random.Random(7))
    assert a.tobytes() == b.tobytes() and sa == sb
    assert (np.asarray(a)[..., :3] <= np.asarray(page)[..., :3]).all()
