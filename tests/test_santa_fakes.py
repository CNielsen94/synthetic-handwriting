import json
import random

from synthetic_handwriting.examples.santa import fakes, generate

LANGS = {"en": 0.5, "da": 0.25, "ar": 0.25}


def _profiles(n=300, weights=None):
    weights = weights or {k: 1 for k in fakes.KINDS}
    return [fakes.fake_profile("s", i, LANGS, weights) for i in range(n)]


def test_profiles_depend_only_on_seed_and_index():
    assert fakes.fake_profile("s", 7, LANGS, {"adult": 1, "grinch": 1, "elf": 1}) == \
        fakes.fake_profile("s", 7, LANGS, {"adult": 1, "grinch": 1, "elf": 1})


def test_all_three_kinds_appear_and_follow_the_language_mix():
    ps = _profiles()
    assert {p["kind"] for p in ps} == set(fakes.KINDS)
    assert {p["language"] for p in ps} == set(LANGS)


def test_adults_claim_to_be_children_but_write_in_an_adult_hand():
    for p in _profiles():
        if p["kind"] == "adult":
            assert 4 <= p["age"] <= 12 and p["true_age"] >= 25
            assert p["hand_profile"] in ("neat_adult", "hurried_adult", "elderly")
            assert p["check_name"]


def test_elves_are_ancient_and_come_from_middle_earth():
    elves = [p for p in _profiles() if p["kind"] == "elf"]
    assert all(p["age"] >= 500 for p in elves)
    assert any(p["name"] == "Legolas" for p in _profiles(1500) if p["kind"] == "elf")
    prompt = fakes.user_prompt(elves[0])
    assert "Middle-earth" in prompt and elves[0]["home"] in prompt


def test_the_grinch_sometimes_signs_openly_and_sometimes_hides():
    grinches = [p for p in _profiles() if p["kind"] == "grinch"]
    assert any(p["name"] == "The Grinch" for p in grinches)
    assert any(p["check_name"] and p["name"] != "The Grinch" for p in grinches)
    assert all(p["hand_profile"] == "hurried_adult" for p in grinches)


def test_prompts_name_language_wishes_and_scheme():
    for p in _profiles(30):
        prompt = fakes.user_prompt(p)
        assert generate.LANGUAGE_NAMES[p["language"]] in prompt
        assert p["scheme"] in prompt
        assert all(w["label"] in prompt for w in p["wishes"])


def test_validate_only_requires_the_name_when_it_must_appear():
    p = fakes.fake_profile("s", 0, {"en": 1}, {"elf": 1})
    reply = {"text": "To the good Santa, a new bow I ask of thee.", "wishes_written": ["x"] * len(p["wishes"]), "mentions": []}
    assert any("not in the letter" in x for x in fakes.validate(reply, {**p, "check_name": True, "name": "Zzyzx"}))
    assert fakes.validate(reply, {**p, "check_name": False}) == []


def test_hidden_plan_stays_in_range_and_gives_every_kind_a_share():
    for _ in range(50):
        plan = fakes.draw_plan(random.Random(), 100, 200)
        assert 100 <= plan["n"] <= 200
        assert set(plan["weights"]) == set(fakes.KINDS)
        assert min(plan["weights"].values()) >= 0.1
        assert abs(sum(plan["weights"].values()) - 1) < 1e-9


def test_merge_hides_which_letters_are_fake(tmp_path):
    real = {"id": "en-000001", "language": "en", "text": "Dear Santa", "writer": {"name": "Ana", "age": 7, "gender": "f"},
            "wishes": ["a bike"], "profile": "child", "wishes_written": ["bike"], "mentions": [],
            "generation": {"index": 1, "model": "m", "profile": {"name": "Ana"}}}
    fake = {**real, "id": "fake-000000", "text": "Dear Santa, I am a child",
            "generation": {"index": 0, "model": "m", "profile": {"kind": "adult", "true_age": 44}}}
    (tmp_path / "real.jsonl").write_text(json.dumps(real) + "\n")
    (tmp_path / "fake.jsonl").write_text(json.dumps(fake) + "\n")
    out, key = tmp_path / "all.jsonl", tmp_path / "key.jsonl"
    fakes.merge([str(tmp_path / "real.jsonl")], [str(tmp_path / "fake.jsonl")], str(out), str(key), random.Random(1))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    keys = {r["id"]: r for r in map(json.loads, key.read_text().splitlines())}
    assert len(rows) == 2 and len({tuple(sorted(r)) for r in rows}) == 1      # same fields either way
    for r in rows:
        assert not r["id"].startswith(("fake", "en-"))
        assert "generation" not in r and "kind" not in r
    assert sorted(k["kind"] for k in keys.values()) == ["adult", "real"]
    assert sorted(k["original_id"] for k in keys.values()) == ["en-000001", "fake-000000"]
    # the key alone says which is which
    fake_id = next(i for i, k in keys.items() if k["kind"] == "adult")
    assert keys[fake_id]["generation"]["profile"]["true_age"] == 44


def test_the_command_line_never_prints_the_amount(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    assert fakes.main(["plan", "--out", str(plan), "--min", "111", "--max", "111"]) == 0
    printed = capsys.readouterr()
    assert "111" not in printed.out + printed.err
    assert json.loads(plan.read_text())["n"] == 111


def _row(i, age, text="Dear Santa, a bike please"):
    return {"id": f"letter-{i}", "text": text, "writer": {"name": "A", "age": age, "gender": "f"},
            "profile": "young_child" if age < 8 else "child"}


def _key(i, kind, **profile):
    return {"id": f"letter-{i}", "kind": kind, "generation": {"profile": {"kind": kind, **profile}}}


def test_real_letters_get_parent_and_older_hands_only_where_they_fit():
    young = [_row(i, 5) for i in range(200)]
    misspelt = [_row(1000 + i, 5, "Dear {Sata|Santa}, a {bik|bike} {plese|please}") for i in range(50)]
    older = [_row(2000 + i, 11) for i in range(200)]
    middle = [_row(3000 + i, 8) for i in range(50)]
    rows = young + misspelt + older + middle
    keys = {r["id"]: _key(r["id"].split("-")[1], "real") for r in rows}
    out, new_keys = fakes.assign_hands(rows, keys, random.Random(1))
    hand = {r["id"]: r["profile"] for r in out}
    assert any(hand[r["id"]] in ("neat_adult", "hurried_adult") for r in young)       # a parent wrote it down
    assert any(hand[r["id"]] == "young_child" for r in young)
    assert all(hand[r["id"]] == "young_child" for r in misspelt)                      # a parent would not misspell
    assert any(hand[r["id"]] == "teenager" for r in older) and any(hand[r["id"]] == "child" for r in older)
    assert all(hand[r["id"]] == "child" for r in middle)
    parent = next(r["id"] for r in young if hand[r["id"]] != "young_child")
    assert new_keys[parent]["hand_reason"] == "parent_wrote_it_down"


def test_fakes_imitate_a_child_only_when_the_story_fits():
    rows = [_row(i, 7) for i in range(400)]
    rows[0:0] = []
    keys = {}
    for i, r in enumerate(rows):
        r["profile"] = "neat_adult"
        kind = ("adult", "grinch", "grinch", "elf")[i % 4]
        guise = "child" if i % 4 == 1 else "open"
        keys[r["id"]] = _key(i, kind, guise=guise)
    out, _ = fakes.assign_hands(rows, keys, random.Random(2))
    hand = [r["profile"] for r in out]
    adults = [hand[i] for i in range(0, 400, 4)]
    assert "disguised_child" in adults and "neat_adult" in adults                     # some do not bother
    assert all(hand[i] == "disguised_child" for i in range(1, 400, 4))                # Grinch posing as a child
    assert all(hand[i] == "neat_adult" for i in range(2, 400, 4))                     # Grinch signing openly
    assert all(hand[i] == "neat_adult" for i in range(3, 400, 4))                     # elves


def test_disguised_child_is_steadier_than_a_real_child_but_prints_like_one():
    from synthetic_handwriting import profiles as P, settings as S
    profs = P.load_profiles()
    def mean(name, setting):
        specs, _ = P.profile_specs(name, profs)
        return sum(S.resolve(specs, 1.0, f"s{i}")[setting] for i in range(40)) / 40
    assert mean("disguised_child", "pen_hand.tremor") < mean("child", "pen_hand.tremor")
    assert mean("disguised_child", "spacing.gap_sd") < mean("child", "spacing.gap_sd")
    assert mean("disguised_child", "spacing.size") >= 0.7
    assert P.profile_specs("disguised_child", profs)[0]["font.name"] == P.profile_specs("child", profs)[0]["font.name"]
