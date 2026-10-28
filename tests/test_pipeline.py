import json
import os
import random

import pytest

from synthetic_handwriting import batch
from synthetic_handwriting.fonts import choose_font, dominant_script
from synthetic_handwriting.writing import units_of, visual_order

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")


@pytest.mark.parametrize("text,script", [
    ("Kære julemand", "latin"), ("Дорогой Дед Мороз", "cyrillic"), ("亲爱的圣诞老人", "han"),
    ("サンタさんへ", "japanese"), ("산타 할아버지께", "hangul"), ("", "latin"),
    ("Αγαπητέ Άγιε Βασίλη", "greek"), ("عزيزي بابا نويل", "arabic"), ("סנטה היקר", "hebrew"),
    ("प्रिय सांता", "devanagari"), ("ถึงซานตาคลอส", "thai"), ("Ông già Noel", "latin"),
])
def test_dominant_script(text, script):
    assert dominant_script(text) == script


def test_visual_order_right_to_left_with_embedded_latin():
    # logical: "2." "مكعبات" "Lego" "Star"  ->  display left to right: Lego Star مكعبات 2.
    assert visual_order(["N", "R", "L", "L"], rtl_para=True) == [2, 3, 1, 0]
    # an Arabic phrase inside an English line keeps its own right-to-left order
    assert visual_order(["L", "R", "R", "L"], rtl_para=False) == [0, 2, 1, 3]


def test_partly_crossed_joining_word_is_split_at_the_crossing():
    chars = [("ו", False)] + [(c, True) for c in "כדור"]
    assert units_of(chars) == [("ו", False), ("כדור", True)]
    assert units_of([(c, False) for c in "नमस्ते"]) == [("नमस्ते", False)]


def test_latin_marks_stay_with_their_letter():
    assert [u for u, _ in units_of([(c, False) for c in "éa"])] == ["é", "a"]


@needs_fonts
def test_font_choice_prefers_matching_script():
    for _ in range(10):
        path, script, handwriting = choose_font("我想要一只小狗", FONTS, random.Random(_))
        assert script == "han" and handwriting and os.path.basename(path) in {
            "MaShanZheng-Regular.ttf", "ZhiMangXing-Regular.ttf", "LongCang-Regular.ttf"}


@needs_fonts
def test_font_choice_falls_back_to_plain_font_only_when_needed():
    _, script, handwriting = choose_font("მინდა თოჯინა", FONTS, random.Random(0))
    assert script == "georgian" and not handwriting
    _, _, handwriting = choose_font("Dear Grandma", FONTS, random.Random(0))
    assert handwriting


@needs_fonts
def test_missing_characters_fall_back_to_another_font(tmp_path):
    # 裝 (traditional) and · are not in the simplified-Chinese handwriting fonts
    text = "亲爱的圣诞老人：\n我想要哈利·波特的服裝。\n果果"
    path, script, handwriting = choose_font(text, FONTS, random.Random(0))
    assert script == "han" and handwriting
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "zh", "text": text}, ensure_ascii=False))
    assert batch.run(str(src), str(tmp_path / "out"), FONTS, workers=1, seed="f")["ok"] == 1
    render = json.loads((tmp_path / "out" / "labels" / "zh_0.json").read_text())["render"]
    assert set(render["fallback_fonts"]) == {"·", "裝"}


@needs_fonts
def test_batch_end_to_end_and_resume(tmp_path):
    src = tmp_path / "in.jsonl"
    records = [
        {"id": "a", "language": "en", "text": "Dear Grandma,\nI want a {bik|bike}.\n~~Tom~~ Tim", "wishes": ["bike"]},
        {"id": "b", "language": "da", "text": "Kære julemand\nJeg ønsker mig skøjter"},
        {"id": "c", "language": "ar", "text": "عزيزي بابا نويل\nأريد دراجة"},
        {"id": "bad", "text": "Dear Grandma 🎅"},
        {"id": "empty", "text": "  "},
    ]
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records))
    out = tmp_path / "out"

    counts = batch.run(str(src), str(out), FONTS, variants=2, workers=2, seed="t")
    assert counts == {"ok": 6, "skipped": 0, "error": 4}

    label = json.loads((out / "labels" / "a_1.json").read_text())
    assert label["transcription"] == "Dear Grandma,\nI want a bik.\nTim"
    assert label["intended_text"] == "Dear Grandma,\nI want a bike.\nTim"
    assert label["labels"] == {"wishes": ["bike"]}
    assert label["render"]["seed"] == "t:a:1"
    assert (out / label["image"]).exists()

    rows = [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()]
    assert {r["status"] for r in rows if r["id"] in ("bad", "empty")} == {"error"}

    # second run: finished renders are skipped, failures are retried
    counts = batch.run(str(src), str(out), FONTS, variants=2, workers=2, seed="t")
    assert counts == {"ok": 0, "skipped": 6, "error": 4}


@needs_fonts
def test_same_seed_same_image(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"id": "x", "text": "Dear Grandma, a ~~cat~~ dog please"}))
    for d in ("o1", "o2"):
        batch.run(str(src), str(tmp_path / d), FONTS, workers=1, seed="s")
    a = (tmp_path / "o1" / "images" / "x_0.jpg").read_bytes()
    b = (tmp_path / "o2" / "images" / "x_0.jpg").read_bytes()
    assert a == b
