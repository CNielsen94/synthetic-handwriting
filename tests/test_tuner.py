import json
import os

import pytest

from synthetic_handwriting import tuner
from synthetic_handwriting.profiles import load_profiles
from synthetic_handwriting.settings import CATALOGUE, SettingsError

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")


def test_controls_cover_the_catalogue():
    controls = tuner.controls()
    assert {c["name"] for c in controls} == set(CATALOGUE)
    json.dumps(controls)
    for c in controls:
        assert c["doc"]
        if c["min"] is not None:
            assert c["min"] < c["max"] and c["step"] > 0


@needs_fonts
def test_render_request_returns_an_image_and_values():
    out = tuner.render_request({"profile": "default", "settings": {"pen.kind": "marker"}, "seed": "t:1",
                                "text": "Hi Leo", "photo": False}, FONTS, load_profiles())
    assert "error" not in out, out
    assert out["image"].startswith("data:image/jpeg;base64,")
    assert out["resolved"]["pen.kind"] == "marker"
    assert isinstance(out["lines"], list)
    json.dumps(out)


def test_bad_setting_returns_an_error_not_a_crash():
    out = tuner.render_request({"settings": {"hand.mesy": 1}, "text": "Hi"}, FONTS, load_profiles())
    assert "error" in out and "hand.mess" in out["error"]


def test_save_writes_a_loadable_profile(tmp_path):
    out = tuner.save_request({"name": "mine", "extends": "default", "description": "d",
                              "settings": {"hand.mess": 0.5, "pen.kind": "gel"}}, str(tmp_path))
    assert "error" not in out, out
    profiles = load_profiles([tmp_path])
    assert profiles["mine"]["extends"] == "default"
    assert profiles["mine"]["settings"] == {"hand.mess": 0.5, "pen.kind": "gel"}
    for bad in ("../x", "a/b", "a\\b", "", ".hidden"):
        assert "error" in tuner.save_request({"name": bad, "settings": {}}, str(tmp_path))
    assert not (tmp_path.parent / "x.json").exists()
    assert "error" in tuner.save_request({"name": "bad", "settings": {"hand.mesy": 1}}, str(tmp_path))
    assert not (tmp_path / "bad.json").exists()


@needs_fonts
def test_concurrent_renders_do_not_corrupt_each_other():
    import threading
    profiles = load_profiles()
    results = []

    def work(slant):
        for n in range(3):
            results.append(tuner.render_request({"profile": "default", "settings": {"hand.slant": slant + n},
                                                 "text": "Hi Leo", "seed": f"c:{n}"}, FONTS, profiles))

    threads = [threading.Thread(target=work, args=(s,)) for s in (-10, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 6
    assert all("error" not in r for r in results), [r.get("error") for r in results]
