import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from synthetic_handwriting.examples.santa import generate, profiles
from synthetic_handwriting.markup import parse

PROFILE = profiles.profile_for("t", 0, {"en": 1.0})
GOOD = {"text": f"DEAR SANTA\nI WANT A {{DINOSOR|DINOSAUR}}\n~~LEO~~ {PROFILE['name']}",
        "wishes_written": ["x"] * len(PROFILE["wishes"]), "mentions": []}


def test_validate_accepts_good_reply():
    assert generate.validate(GOOD, PROFILE) == []


def test_validate_catches_broken_markup_and_facts():
    assert "unbalanced ~~ markup" in generate.validate({**GOOD, "text": "Dear ~~Santa I want a bike " + PROFILE["name"]})
    assert any("braces" in p for p in generate.validate({**GOOD, "text": "Dear Santa {bike} " + PROFILE["name"]}))
    assert any("not in the letter" in p for p in generate.validate({**GOOD, "text": "Dear Santa, a bike please"}, PROFILE))
    assert any("wishes written" in p for p in generate.validate({**GOOD, "wishes_written": []}, PROFILE))


def test_crossed_out_name_does_not_count_as_signed():
    reply = {**GOOD, "text": f"Dear Santa, a bike\n~~{PROFILE['name']}~~"}
    assert any("not in the letter" in p for p in generate.validate(reply, PROFILE))


def test_parse_reply_tolerates_fences():
    assert generate.parse_reply("```json\n" + json.dumps(GOOD) + "\n```") == GOOD


def test_prompt_carries_the_profile_facts():
    p = profiles.profile_for("t", 3, {"en": 1.0})
    prompt = generate.user_prompt(p)
    assert p["name"] in prompt
    assert all(w["label"] in prompt for w in p["wishes"])
    assert f"exactly these {len(p['wishes'])} gift(s)" in prompt
    assert ".." not in prompt


def test_record_takes_ground_truth_from_profile():
    rec = generate.make_record(0, PROFILE, GOOD, "m")
    assert rec["writer"]["name"] == PROFILE["name"]
    assert rec["wishes"] == [w["label"] for w in PROFILE["wishes"]]


def test_generate_against_fake_endpoint_and_resume(tmp_path):
    calls = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            prompt = body["messages"][1]["content"]
            # sign with the name the prompt gives and return the right number of wishes
            name = prompt.split("by ", 1)[1].split(",", 1)[0]
            n = int(prompt.split("exactly these ", 1)[1].split(" ", 1)[0])
            reply = {"text": f"Dear Santa\nplease\n{name}", "wishes_written": ["w"] * n, "mentions": []}
            content = "not json" if len(calls) == 1 else json.dumps(reply)
            data = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    out = tmp_path / "letters.jsonl"
    args = ["--out", str(out), "--model", "fake", "--base-url", url, "--languages", "en:1,da:1"]
    try:
        assert generate.main(["--n", "3", *args]) == 0
        assert generate.main(["--n", "4", *args]) == 0
    finally:
        server.shutdown()

    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["generation"]["index"] for r in rows] == [0, 1, 2, 3]
    assert len(calls) == 5                     # 1 retry + 3 letters, then 1 letter on resume
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert parse(rows[0]["text"]).transcription.endswith(rows[0]["writer"]["name"])


def fake_server(responses):
    """Serve canned (status, headers, body) responses in order; records request bodies."""
    calls = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, headers, body = responses[min(len(calls), len(responses)) - 1]
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1", calls


OK = (200, {}, {"choices": [{"message": {"content": json.dumps(GOOD)}}]})


def test_client_waits_out_429_using_retry_after():
    server, url, calls = fake_server([(429, {"Retry-After": "7"}, {"error": {"code": 429}}), OK])
    waits = []
    try:
        c = generate.Client(url, "m", "k", 0.9, sleep=waits.append)
        assert generate.parse_reply(c.chat([{"role": "user", "content": "x"}])) == GOOD
    finally:
        server.shutdown()
    assert len(calls) == 2 and waits == [8.0]


def test_client_stops_on_daily_limit():
    import time
    far = str(int((time.time() + 6 * 3600) * 1000))          # OpenRouter: reset as epoch ms
    server, url, _ = fake_server([(429, {"X-RateLimit-Reset": far}, {"error": {"code": 429}})])
    try:
        c = generate.Client(url, "m", "k", 0.9, sleep=lambda s: None)
        try:
            c.chat([{"role": "user", "content": "x"}])
            assert False, "expected DailyLimit"
        except generate.DailyLimit as e:
            assert "resets in 6.0 h" in str(e)
    finally:
        server.shutdown()


def test_client_drops_json_mode_when_model_rejects_it():
    server, url, calls = fake_server([(400, {}, {"error": {"message": "response_format is not supported"}}), OK])
    try:
        c = generate.Client(url, "m", "k", 0.9, sleep=lambda s: None)
        c.chat([{"role": "user", "content": "x"}])
    finally:
        server.shutdown()
    assert "response_format" in calls[0] and "response_format" not in calls[1]


def test_client_paces_requests_per_minute():
    server, url, _ = fake_server([OK])
    waits = []
    try:
        c = generate.Client(url, "m", "k", 0.9, rpm=20, sleep=waits.append)
        c.chat([{"role": "user", "content": "x"}])
        c.chat([{"role": "user", "content": "x"}])
    finally:
        server.shutdown()
    assert len(waits) == 1 and 2.5 < waits[0] <= 3.0           # 60 / 20 = 3 s between requests


def test_validate_rejects_letter_in_the_wrong_language():
    zh = profiles.profile_for("t", 0, {"zh": 1.0})
    n = len(zh["wishes"])
    good = {"text": f"亲爱的圣诞老人：\n我想要一个乐高城堡。Roblox。\n{zh['name']}", "wishes_written": ["x"] * n}
    mixed = {"text": f"亲爱的圣诞老人：\n我想要 binoculars for bird watching and a helicopter please\n{zh['name']}",
             "wishes_written": ["x"] * n}
    assert generate.validate(good, zh) == []
    assert any("script" in p for p in generate.validate(mixed, zh))


def test_script_check_ignores_requested_brand_names():
    zh = {**profiles.profile_for("t", 0, {"zh": 1.0}),
          "wishes": [{"label": "a pirate ship", "brand": "Playmobil"}, {"label": "a tractor", "brand": "Bruder"}]}
    reply = {"text": f"圣诞老人：\n我要Playmobil和Bruder。\n{zh['name']}", "wishes_written": ["a", "b"]}
    assert generate.validate(reply, zh) == []


def test_markup_in_wishes_written_is_cleaned_not_rejected():
    reply = {**GOOD, "wishes_written": ["a {bik|bike} ~~red~~ blue"] + ["x"] * (len(PROFILE["wishes"]) - 1)}
    assert generate.validate(reply, PROFILE) == []
    assert generate.make_record(0, PROFILE, reply, "m")["wishes_written"][0] == "a bik blue"


def test_client_treats_empty_reply_as_error():
    server, url, _ = fake_server([(200, {}, {"choices": [{"message": {"content": None}}]})])
    try:
        c = generate.Client(url, "m", "k", 0.9, sleep=lambda s: None)
        try:
            c.chat([{"role": "user", "content": "x"}])
            assert False, "expected an error"
        except ValueError as e:
            assert "empty reply" in str(e)
    finally:
        server.shutdown()


def test_generate_with_parallel_workers(tmp_path):
    class Echo(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][1]["content"]
            name = prompt.split("by ", 1)[1].split(",", 1)[0]
            n = int(prompt.split("exactly these ", 1)[1].split(" ", 1)[0])
            reply = {"text": f"Dear Santa\nplease\n{name}", "wishes_written": ["w"] * n, "mentions": []}
            data = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = tmp_path / "letters.jsonl"
    try:
        rc = generate.main(["--n", "12", "--workers", "4", "--out", str(out), "--model", "fake",
                            "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--languages", "en:1"])
    finally:
        server.shutdown()
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert rc == 0 and sorted(r["generation"]["index"] for r in rows) == list(range(12))


def test_name_check_ignores_optional_vowel_marks():
    ar = {**profiles.profile_for("t", 0, {"ar": 1.0}), "name": "هِشام"}
    reply = {"text": "عزيزي بابا نويل\nأريد دراجة\nهشام", "wishes_written": ["x"] * len(ar["wishes"])}
    assert not any("not in the letter" in p for p in generate.validate(reply, ar))
    assert profiles.strip_vowel_marks("هِشام") == "هشام"
    assert profiles.strip_vowel_marks("नमस्ते") == "नमस्ते"        # Hindi vowel signs are spelling, kept


def test_split_multi_maps_letters_to_requests():
    reply = {"letters": [{"request": 2, "text": "b"}, {"request": 1, "text": "a"}, {"request": 9, "text": "x"}]}
    assert {n: l["text"] for n, l in generate.split_multi(reply, 2).items()} == {1: "a", 2: "b"}


def test_generate_several_letters_per_request(tmp_path):
    seen = []

    class Multi(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][1]["content"]
            blocks = prompt.split("Request ")[1:] if "Request 1:" in prompt else [prompt]
            seen.append(len(blocks))
            letters = []
            for n, block in enumerate(blocks, 1):
                name = block.split("by ", 1)[1].split(",", 1)[0]
                k = int(block.split("exactly these ", 1)[1].split(" ", 1)[0])
                letters.append({"request": n, "text": f"Dear Santa\nplease\n{name}", "wishes_written": ["w"] * k})
            if len(seen) == 1:
                letters = letters[:-1]                    # first reply forgets one letter
            reply = letters[0] if len(blocks) == 1 and "Request 1:" not in prompt else {"letters": letters}
            data = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Multi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = tmp_path / "letters.jsonl"
    try:
        rc = generate.main(["--n", "10", "--per-request", "5", "--out", str(out), "--model", "fake",
                            "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--languages", "en:1"])
    finally:
        server.shutdown()
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert rc == 0 and sorted(r["generation"]["index"] for r in rows) == list(range(10))
    assert seen == [5, 1, 5]          # 5 letters, the forgotten one alone, then the next 5


def test_generate_from_compiled_profiles(tmp_path):
    prof = tmp_path / "profiles.jsonl"
    profiles.main(["--n", "5", "--out", str(prof), "--languages", "en:1"])
    loaded = generate.load_profiles(str(prof))
    assert sorted(loaded) == [0, 1, 2, 3, 4]
    assert loaded[2] == profiles.profile_for("0", 2, {"en": 1.0})


def test_santa_records_name_a_profile_by_age():
    young = {**PROFILE, "age": 6}
    older = {**PROFILE, "age": 9}
    assert generate.make_record(0, young, GOOD, "m")["profile"] == "young_child"
    assert generate.make_record(0, older, GOOD, "m")["profile"] == "child"
