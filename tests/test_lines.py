import json
import os
from pathlib import Path

import pytest
from PIL import Image

from synthetic_handwriting import batch

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")


def test_crops_have_fixed_height_and_sensible_width():
    from synthetic_handwriting import lines
    im = Image.new("RGB", (1500, 2000), "white")
    c = lines.crop_photo(im, [[100, 100], [900, 120], [900, 180], [100, 160]], 64)
    assert c.mode == "L" and c.height == 64 and 600 < c.width < 1000
    f = lines.crop_flat(im.convert("RGBA"), [100, 100, 900, 160], 64)
    assert f.mode == "L" and f.height == 64 and f.width == round(800 * 64 / 60)


@needs_fonts
def test_lines_with_only_crossed_out_words_are_not_exported(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "a", "text": "Dear Grandma,\n~~oops all gone~~\nLeo"}))
    batch.main([str(src), str(tmp_path / "out"), "--fonts", FONTS, "--workers", "1",
                "--lines", str(tmp_path / "lines")])
    rows = [json.loads(l) for l in (tmp_path / "lines" / "lines.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["Dear Grandma,", "Leo"]


@needs_fonts
def test_lines_can_be_added_to_an_existing_run_and_survive_a_lost_index(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "a", "text": "Dear Grandma,\nLeo"}) + "\n" +
                   json.dumps({"id": "b", "text": "Hi Grandma,\nMia"}))
    out, lines_dir = str(tmp_path / "out"), tmp_path / "lines"
    batch.main([str(src), out, "--fonts", FONTS, "--workers", "1"])                  # first run: no lines
    batch.main([str(src), out, "--fonts", FONTS, "--workers", "1", "--lines", str(lines_dir)])
    texts = sorted(json.loads(l)["text"] for l in (lines_dir / "lines.jsonl").read_text().splitlines())
    assert texts == ["Dear Grandma,", "Hi Grandma,", "Leo", "Mia"]
    (lines_dir / "lines.jsonl").unlink()                                              # index lost
    batch.main([str(src), out, "--fonts", FONTS, "--workers", "1", "--lines", str(lines_dir)])
    again = sorted(json.loads(l)["text"] for l in (lines_dir / "lines.jsonl").read_text().splitlines())
    assert again == texts


@needs_fonts
def test_batch_exports_two_crops_per_line(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "a", "text": "Dear Grandma,\nI want a bike.\nLeo"}))
    batch.main([str(src), str(tmp_path / "out"), "--fonts", FONTS, "--workers", "1",
                "--lines", str(tmp_path / "lines")])
    rows = [json.loads(l) for l in (tmp_path / "lines" / "lines.jsonl").read_text().splitlines()]
    assert len(rows) >= 3 and all(Path(r["flat"]).exists() and Path(r["photo"]).exists() for r in rows)
    assert " ".join(r["text"] for r in rows).split() == "Dear Grandma, I want a bike. Leo".split()
    assert {r["hand"] for r in rows} <= {"pen", "glyph"}
