import json
from collections import Counter

import pytest

from synthetic_handwriting import settings, writing


def test_every_setting_resolves_and_is_json_safe():
    v = settings.resolve({}, 1.0, 7)
    assert set(v) == set(settings.CATALOGUE)
    json.dumps(v)


def test_resolution_is_per_setting_stable():
    a = settings.resolve({}, 1.0, 3)
    b = settings.resolve({"habits.doodles": settings.parse_spec("habits.doodles", 5)}, 1.0, 3)
    assert b["habits.doodles"] == 5
    assert {k: x for k, x in a.items() if k != "habits.doodles"} == {k: x for k, x in b.items() if k != "habits.doodles"}


def test_variation_zero_gives_the_centre_for_every_seed():
    vals = [settings.resolve({}, 0.0, s) for s in range(5)]
    assert all(v == vals[0] for v in vals)
    assert vals[0]["hand.mess"] == 0.6 and vals[0]["pen.kind"] == "ballpoint"


def test_variation_widens_ranges_within_hard_limits():
    spec = {"hand.slant": settings.parse_spec("hand.slant", {"range": [-1, 1]})}
    wide = [settings.resolve(spec, 8.0, s)["hand.slant"] for s in range(300)]
    assert max(map(abs, wide)) > 2 and all(-25 <= x <= 25 for x in wide)


def test_high_variation_flattens_options():
    spec = {"hand.hand": settings.parse_spec("hand.hand", {"options": ["pen", "glyph"], "weights": [99, 1]})}
    picks = Counter(settings.resolve(spec, 50.0, s)["hand.hand"] for s in range(400))
    assert picks["glyph"] > 120


def test_fixed_value_ignores_variation():
    spec = {"hand.mess": settings.parse_spec("hand.mess", 0.3)}
    assert {settings.resolve(spec, 9.0, s)["hand.mess"] for s in range(20)} == {0.3}


def test_setting_level_variation_beats_run_variation():
    spec = {"hand.slant": settings.parse_spec("hand.slant", {"range": [-4, 4], "variation": 0})}
    assert {settings.resolve(spec, 3.0, s)["hand.slant"] for s in range(10)} == {0.0}


def test_child_likeness_drives_pen_defaults():
    lo = settings.resolve({"pen_hand.child_like": settings.parse_spec("pen_hand.child_like", 0.0)}, 0.0, 1)
    hi = settings.resolve({"pen_hand.child_like": settings.parse_spec("pen_hand.child_like", 1.0)}, 0.0, 1)
    assert hi["pen_hand.wobble"] > lo["pen_hand.wobble"] and hi["pen_hand.tremor"] > lo["pen_hand.tremor"]


def test_pen_colour_follows_the_pen_kind():
    v = settings.resolve({"pen.kind": settings.parse_spec("pen.kind", "crayon")}, 1.0, 2)
    assert tuple(v["pen.colour"]) in {tuple(c) for c in writing.PEN_KINDS["crayon"]["colours"]}


@pytest.mark.parametrize("name,value,match", [
    ("hand.mesy", 0.5, "hand.mess"), ("hand.mess", 5, r"0.*1"), ("pen.kind", "quill", "ballpoint"),
    ("hand.mess", {"range": [0.8, 0.2]}, "range"), ("pen.kind", {"range": [0, 1]}, "options")])
def test_bad_specs_are_rejected_with_a_useful_message(name, value, match):
    with pytest.raises(settings.SettingsError, match=match):
        settings.parse_spec(name, value)


def test_tiny_variation_does_not_overflow_option_weights():
    from synthetic_handwriting.settings import resolve
    tiny = resolve({}, 0.001, 1)
    assert tiny["pen.kind"] == resolve({}, 0, 1)["pen.kind"]
