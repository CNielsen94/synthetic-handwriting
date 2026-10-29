import math
import random
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import binary_erosion

from synthetic_handwriting import wear
from synthetic_handwriting.writing import H, W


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


def _blank():
    return Image.new("RGBA", (wear.W, wear.H), (245, 240, 230, 255))


def test_wrinkles_are_deterministic():
    a, ma = wear.add_wrinkles(_blank(), random.Random(5), level="crumpled")
    b, mb = wear.add_wrinkles(_blank(), random.Random(5), level="crumpled")
    assert a.tobytes() == b.tobytes() and ma == mb and ma["level"] == "crumpled"


def test_flat_paper_stays_flat_and_crumpled_paper_does_not():
    flat, _ = wear.add_wrinkles(_blank(), random.Random(1), level="flat")
    assert flat.tobytes() == _blank().tobytes()
    crumpled, meta = wear.add_wrinkles(_blank(), random.Random(1), level="crumpled")
    lum = np.asarray(crumpled.convert("L"), np.float32)
    assert lum.std() > 1.2 and meta["creases"] >= 8


def test_creases_are_sharp_lines_not_soft_blobs():
    height = wear.wrinkle_field(random.Random(2), "crumpled")[0]
    grad = np.hypot(*np.gradient(height))
    # sharp ridges: the steepest slopes are far steeper than the typical slope
    assert np.percentile(grad, 99.5) > 6 * np.median(grad)


def test_writing_moves_at_most_two_pixels():
    for s in range(5):
        _, dx, dy = wear.wrinkle_field(random.Random(s), "crumpled")
        shift = np.hypot(dx, dy)
        assert shift.max() <= 2.0 + 1e-6
        assert shift.max() > 0.5                 # but it does move


def test_wrinkle_levels_vary_across_pages():
    levels = Counter(wear.add_wrinkles(_blank(), random.Random(s))[1]["level"] for s in range(60))
    assert set(levels) == {"flat", "light", "crumpled"}


BOXES = [[230, 220, 1450, 300], [230, 310, 1400, 390], [230, 400, 900, 480]]


def _alpha(img):
    return np.asarray(img.getchannel("A"))


def test_edges_are_deterministic():
    a, ma = wear.add_edges(_blank(), random.Random(3), BOXES, force={"torn_edge", "dog_ear", "holes"})
    b, mb = wear.add_edges(_blank(), random.Random(3), BOXES, force={"torn_edge", "dog_ear", "holes"})
    assert a.tobytes() == b.tobytes() and ma == mb


def test_edges_never_touch_the_writing():
    # boxes covering nearly the whole sheet leave room only for the outer margin
    big = [[100, 100, wear.W - 100, wear.H - 100]]
    for s in range(30):
        for boxes in (BOXES, big):
            out, _ = wear.add_edges(_blank(), random.Random(s), boxes, force=set(wear.EDGE_FEATURES))
            arr, ref = np.asarray(out), np.asarray(_blank())
            for x0, y0, x1, y1 in boxes:
                assert (arr[y0:y1, x0:x1] == ref[y0:y1, x0:x1]).all(), (s, boxes)


def test_torn_edge_is_ragged_and_fibrous():
    out, meta = wear.add_edges(_blank(), random.Random(4), BOXES, force={"torn_edge"})
    assert meta["torn_edge"]
    edge = (_alpha(out)[:, :120] > 128).argmax(axis=1)       # first paper pixel in each row
    assert 0 < edge.max() < 60
    assert edge.std() > 2                                     # wanders
    assert np.abs(np.diff(edge.astype(float))).mean() > 0.3  # and is rough row to row
    rows = np.asarray(out)[1000, :80, :3].astype(float).sum(axis=1)
    assert rows.max() > np.asarray(_blank())[0, 0, :3].astype(float).sum()   # whiter fibres at the tear


def test_punched_holes_go_through_the_sheet():
    from skimage.measure import label
    out, meta = wear.add_edges(_blank(), random.Random(5), BOXES, force={"holes"})
    holes = label(_alpha(out)[:, :200] < 128)
    assert meta["holes"] in (2, 4) and holes.max() == meta["holes"]


def test_dog_ear_and_missing_corner_take_a_corner_away():
    for feature in ("dog_ear", "corner"):
        out, meta = wear.add_edges(_blank(), random.Random(6), BOXES, force={feature})
        a = _alpha(out)
        corners = {"tl": a[2, 2], "tr": a[2, -3], "bl": a[-3, 2], "br": a[-3, -3]}
        assert corners[meta[feature]] == 0
        assert sum(v == 0 for v in corners.values()) == 1


def test_small_tear_cuts_in_from_an_edge():
    out, meta = wear.add_edges(_blank(), random.Random(7), BOXES, force={"tear"})
    assert meta["tear"]
    assert (_alpha(out) < 128).sum() > 30


def test_edge_features_vary_across_pages():
    seen, plain = Counter(), 0
    for s in range(80):
        _, meta = wear.add_edges(_blank(), random.Random(s), BOXES)
        found = [f for f in wear.EDGE_FEATURES if meta[f]]
        seen.update(found)
        plain += not found
    assert set(seen) == set(wear.EDGE_FEATURES) and plain >= 10


def test_texture_is_deterministic():
    a, ma = wear.add_texture(_blank(), random.Random(2))
    b, mb = wear.add_texture(_blank(), random.Random(2))
    assert a.tobytes() == b.tobytes() and ma == mb


def test_old_paper_yellows_towards_its_edges():
    out, meta = wear.add_texture(_blank(), random.Random(3), age=0.9)
    arr = np.asarray(out, np.float32)
    warmth = arr[..., 0] - arr[..., 2]                       # red minus blue
    assert warmth[:, :40].mean() > warmth[900:1300, 700:1000].mean() + 4
    assert meta["age"] == 0.9 and meta["spots"] > 0


def test_new_paper_still_has_fibres_and_cloudiness():
    out, meta = wear.add_texture(_blank(), random.Random(4), age=0.0)
    lum = np.asarray(out.convert("L"), np.float32)
    coarse = np.asarray(out.convert("L").resize((85, 110), Image.Resampling.BOX), np.float32)
    assert coarse.std() > 0.6                                # cloudy at a large scale
    assert np.abs(np.diff(lum, axis=1)).mean() > 0.3         # and grainy at a small one
    assert meta["spots"] == 0


def test_ink_bleeds_a_little_and_no_further():
    ink = Image.new("RGBA", (wear.W, wear.H), (0, 0, 0, 0))
    ImageDraw.Draw(ink).line([(300, 500), (1200, 520)], fill=(20, 20, 30, 255), width=4)
    out, amount = wear.bleed_ink(ink, random.Random(1), amount=1.0)
    before, after = np.asarray(ink)[..., 3] > 0, np.asarray(out)[..., 3] > 40
    assert after.sum() > before.sum() * 1.15
    from scipy.ndimage import binary_dilation
    assert not (after & ~binary_dilation(before, iterations=3)).any()
    same, _ = wear.bleed_ink(ink, random.Random(1), amount=0.0)
    assert same.tobytes() == ink.tobytes()


def test_paper_age_and_bleed_vary():
    ages = [wear.add_texture(_blank(), random.Random(s))[1]["age"] for s in range(30)]
    assert min(ages) < 0.2 and max(ages) > 0.5
    ink = Image.new("RGBA", (wear.W, wear.H), (0, 0, 0, 0))
    bleeds = [wear.bleed_ink(ink, random.Random(s))[1] for s in range(30)]
    assert bleeds.count(0.0) >= 10 and max(bleeds) > 0.3


def _folded(seed):
    """A page folded in exactly two horizontal creases."""
    while True:
        out, folds_h, meta = wear.add_folds(_blank(), random.Random(seed))
        if meta["horizontal"] == 2:
            return out, folds_h
        seed += 1000


def test_fold_creases_wander_and_vary_along_their_length():
    out, folds_h = _folded(1)
    lum = np.asarray(out.convert("L"), np.float32)
    for c in folds_h:
        band = lum[int(c) - 40:int(c) + 40, 50:-50]
        darkest = band.argmin(axis=0)
        depth = np.median(band, axis=0) - band.min(axis=0)
        assert np.std(darkest) > 1.5, "the crease runs dead straight"
        assert depth.std() > 0.25 * depth.mean(), "the crease is equally deep all along"


def test_folds_never_brighten_paper_much_or_move_far():
    out, _ = _folded(2)
    assert np.asarray(out)[..., :3].max() <= 255
    _, dy = wear.fold_field(random.Random(3), wear.H, wear.W, 700)
    assert 0.3 < np.abs(dy).max() <= 2.0


def test_crumple_has_a_few_strong_creases_and_many_faint_ones():
    strengths = []
    for s in range(20):
        strengths += wear.crease_strengths(random.Random(s), "crumpled")
    strengths = np.array(strengths)
    assert np.median(strengths) < 0.5 * strengths.max()
    assert (strengths > 0.6 * strengths.max()).mean() < 0.25


def test_coffee_is_amber_and_soaked_in_not_flat():
    for s in range(6):
        alpha, tint, _ = wear.stain_patch("splash", random.Random(s))
        r, g, b = tint
        assert r > g > b and r - b >= 90, "dried coffee is amber, not grey-brown"
        inside = alpha[alpha > 0.15]
        assert inside.std() > 0.2 * inside.mean(), "a flat decal, not soaked in"


def test_dog_ear_lifts_and_casts_a_shadow():
    out, meta = wear.add_edges(_blank(), random.Random(6), BOXES, force={"dog_ear"})
    lum = np.asarray(out.convert("L"), np.float32)
    a = _alpha(out)
    x0, y0, x1, y1 = wear._corner_box(meta["dog_ear"], 260, 260)
    region, opaque = lum[y0:y1, x0:x1], a[y0:y1, x0:x1] == 255
    assert region[opaque].min() < 240 - 30, "no shadow under the flap"


def test_stain_strength_zero_leaves_the_paper_clean():
    page = Image.new("RGBA", (W, H), (240, 236, 222, 255))
    out, stains = wear.add_stains(page, random.Random(3), count=2, strength=0)
    assert len(stains) == 2
    assert np.array_equal(np.asarray(out), np.asarray(page))
