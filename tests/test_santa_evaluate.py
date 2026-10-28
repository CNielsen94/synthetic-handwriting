import json
import os

from synthetic_handwriting.examples.santa import evaluate


def label(lang="en", text="Dear Santa\nI want a bik\nLeo", name="Leo", wishes=("a bik",), key="writer"):
    return {"id": "x", "variant": 0, "language": lang, "transcription": text,
            "labels": {key: {"name": name}, "wishes_written": list(wishes)}}


def test_error_rate_and_perfect_reading():
    assert evaluate.edit_distance("kitten", "sitting") == 3
    s = evaluate.score(label(), {"transcription": "Dear Santa I want a bik Leo", "name": "Leo", "wishes": ["a bik"]})
    assert s["cer"] == 0 and s["wer"] == 0 and s["name_ok"] and s["wish_recall"] == 1


def test_labels_from_before_the_writer_rename_still_score():
    # the 2,000-letter run labels its writer "child"
    s = evaluate.score(label(key="child"), {"transcription": "Dear Santa I want a bik Leo", "name": "Leo", "wishes": ["a bik"]})
    assert s["name_ok"]


def test_partial_reading():
    s = evaluate.score(label(wishes=("a bik", "a red kite")),
                       {"transcription": "Dear Sarta I want a bike", "name": "", "wishes": ["bike"]})
    assert 0 < s["cer"] < 0.5
    assert not s["name_ok"] and not s["name_in_text"]
    assert s["wish_recall"] == 0.5               # "a bik" ~ "bike"; the kite was missed


def test_tesseract_scores_name_from_text_and_has_no_wish_score():
    s = evaluate.score(label(), {"transcription": "Dear Santa ... Leo", "name": "", "wishes": []}, "tesseract")
    assert s["name_ok"] and s["wish_recall"] is None


def test_stratified_sample_keeps_rare_languages():
    labels = [label(lang="en") | {"id": f"en{i}"} for i in range(100)] + \
             [label(lang="th") | {"id": f"th{i}"} for i in range(3)]
    picked = evaluate.stratified_sample(labels, 20, min_per_language=4)
    assert len(picked) == 20
    assert sum(p["language"] == "th" for p in picked) == 3     # all three available


def test_report_breaks_down_by_facets(tmp_path):
    render = tmp_path / "render"
    (render / "labels").mkdir(parents=True)
    rend = {"pen": {"type": "pencil"}, "writer": {"mess": 0.9}, "size_factor": 1.0,
            "paper": {"kind": "lined", "torn_edge": False}, "stains": [],
            "camera": {"keystone": 0.02, "jpeg_quality": 60, "phone_shadow": False, "background": "wood"},
            "font": "Kalam-Regular.ttf"}
    preds = []
    for k, got in enumerate(["Dear Santa I want a bik Leo", "xx"]):
        lab = label() | {"id": f"en{k}", "render": rend}
        (render / "labels" / f"en{k}_0.json").write_text(json.dumps(lab))
        preds.append({"key": f"en{k}_0", "id": f"en{k}", "variant": 0, "reader": "vlm",
                      "pred": {"transcription": got, "name": "Leo", "wishes": []}, "error": None})
    p = tmp_path / "preds.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in preds))
    text = evaluate.report(str(p), str(render))
    assert "## By pen" in text and "## By messiness" in text and "| pencil | 2 |" in text
    assert "unreadable" in text
