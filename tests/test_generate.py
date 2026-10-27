import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from santa_letters import generate
from santa_letters.markup import parse

GOOD = {"child": {"name": "Leo", "age": 5}, "wishes": ["dinosaur"], "mentions": [],
        "text": "DEAR SANTA\nI WANT A {DINOSOR|DINOSAUR}\n~~LEO~~ LEO"}


def test_validate_accepts_good_record():
    assert generate.validate(GOOD) == []


def test_validate_catches_broken_markup():
    assert "unbalanced ~~ markup" in generate.validate({**GOOD, "text": "Dear ~~Santa I want a bike"})
    assert any("braces" in p for p in generate.validate({**GOOD, "text": "Dear Santa {bike} please"}))
    assert generate.validate({**GOOD, "child": {"name": "x"}}) == ["child.age missing"]


def test_parse_reply_tolerates_fences():
    assert generate.parse_reply("```json\n" + json.dumps(GOOD) + "\n```") == GOOD


def test_profiles_have_age_appropriate_word_targets_and_vary():
    import random
    profiles = [generate.child_profile(random.Random(f"0:{i}"), {"en": 1.0}) for i in range(300)]
    for p in profiles:
        lo, hi = generate.LENGTH_WORDS[p["length"]]
        assert lo <= p["target_words"] <= hi
        if p["age"] <= 5:
            assert p["target_words"] <= 30 and p["wishes"] <= 4
        prompt = generate.user_prompt(p)
        assert f"about {p['target_words']} words" in prompt
        assert ".." not in prompt and "a 8-" not in prompt and "a 11-" not in prompt
    combos = {(p["personality"], p["topic"], p["layout"], p["wish_style"]) for p in profiles}
    assert len(combos) > 280


def test_profiles_are_deterministic_per_index():
    import random
    langs = {"en": 1.0, "da": 1.0}
    a = generate.child_profile(random.Random("0:5"), langs)
    b = generate.child_profile(random.Random("0:5"), langs)
    assert a == b


def test_generate_against_fake_endpoint_and_resume(tmp_path):
    calls = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            # first reply of the run is invalid, to exercise the retry
            content = "not json" if len(calls) == 1 else json.dumps(GOOD)
            data = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    out = tmp_path / "letters.jsonl"
    try:
        assert generate.main(["--n", "3", "--out", str(out), "--model", "fake", "--base-url", url]) == 0
        assert generate.main(["--n", "4", "--out", str(out), "--model", "fake", "--base-url", url]) == 0
    finally:
        server.shutdown()

    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["generation"]["index"] for r in rows] == [0, 1, 2, 3]
    assert len({r["id"] for r in rows}) == 4
    assert len(calls) == 5                     # 1 retry + 3 letters, then 1 letter on resume
    assert calls[0]["response_format"] == {"type": "json_object"}
    # what the generator writes is what the renderer reads
    assert parse(rows[0]["text"]).intended_text == "DEAR SANTA\nI WANT A DINOSAUR\nLEO"
