from collections import Counter

from santa_letters import profiles
from santa_letters.diversity import field_stats, flatten

LANGS = {"en": 1.0, "da": 1.0, "ar": 1.0, "zh": 1.0}
SAMPLE = [profiles.profile_for("t", i, LANGS) for i in range(600)]


def test_profiles_are_deterministic_per_index():
    assert profiles.profile_for("t", 7, LANGS) == profiles.profile_for("t", 7, LANGS)
    assert profiles.profile_for("t", 7, LANGS) != profiles.profile_for("t", 8, LANGS)


def test_family_and_pet_are_optional_and_consistent():
    n_sib = Counter(len(p["siblings"]) for p in SAMPLE)
    assert 0.1 < n_sib[0] / len(SAMPLE) < 0.3                 # about a fifth are only children
    has_pet = sum(p["pet"] is not None for p in SAMPLE) / len(SAMPLE)
    assert 0.35 < has_pet < 0.55
    for p in SAMPLE:
        names = [p["name"]] + [s["name"] for s in p["siblings"]]
        assert len(names) == len(set(names)), "siblings share a name with the child or each other"
        for s in p["siblings"]:
            assert (s["relation"] == "older") == (s["age"] > p["age"])
            assert (s["relation"] == "baby") == (s["age"] == 0)


def test_wishes_fit_age_and_spread_over_categories():
    gifts = {g["id"]: g for g in profiles.gifts_table()}
    for p in SAMPLE:
        assert p["wishes"], "every child wishes for something"
        assert max(Counter(w["category"] for w in p["wishes"]).values()) <= 2
        for w in p["wishes"]:
            g = gifts[w["id"]]
            assert g["age_min"] <= p["age"] <= g["age_max"]


def test_names_are_in_the_letters_script_and_varied():
    from santa_letters.fonts import char_script
    for p in SAMPLE:
        if p["language"] == "ar":
            assert all(char_script(c) == "arabic" for c in p["name"] if c.isalpha())
        if p["language"] == "zh":
            assert all(char_script(c) == "han" for c in p["name"])
    en = [p["name"] for p in SAMPLE if p["language"] == "en"]
    stats = field_stats(en)
    assert stats["distinct"] > 0.8 * len(en)                   # hardly any repeated names


def test_flatten_counts_nested_lists():
    flat = flatten({"siblings": [{"name": "A"}, {"name": "B"}], "pet": None})
    assert flat["siblings[].name"] == ["A", "B"] and flat["siblings#"] == [2]
