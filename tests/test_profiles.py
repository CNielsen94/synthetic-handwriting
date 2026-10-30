import json

import pytest

from synthetic_handwriting import profiles as P
from synthetic_handwriting.settings import CATALOGUE, SettingsError


def _write(d, name, data):
    path = d / name
    path.write_text(json.dumps(data))
    return path


def test_single_and_multi_profile_files_load_by_name(tmp_path):
    _write(tmp_path, "a.json", {"settings": {"hand.mess": 0.1}})
    _write(tmp_path, "many.json", {"b": {"settings": {}}, "c": {"settings": {}}})
    assert {"a", "b", "c", "default"} <= set(P.load_profiles([tmp_path]))


def test_user_profile_replaces_builtin_of_same_name(tmp_path):
    _write(tmp_path, "default.json", {"description": "mine", "settings": {}})
    assert P.load_profiles([tmp_path])["default"]["description"] == "mine"


def test_extends_merges_child_over_parent(tmp_path):
    _write(tmp_path, "parent.json", {"settings": {"hand.mess": 0.2, "hand.slant": 3}})
    _write(tmp_path, "child.json", {"extends": "parent", "settings": {"hand.mess": 0.7}})
    specs, _ = P.profile_specs("child", P.load_profiles([tmp_path]))
    assert specs["hand.mess"] == {"fixed": 0.7}
    assert specs["hand.slant"] == {"fixed": 3}


def test_extends_cycle_and_missing_parent_are_named(tmp_path):
    _write(tmp_path, "a.json", {"extends": "b", "settings": {}})
    _write(tmp_path, "b.json", {"extends": "a", "settings": {}})
    _write(tmp_path, "c.json", {"extends": "missing", "settings": {}})
    profs = P.load_profiles([tmp_path])
    with pytest.raises(SettingsError, match="a -> b -> a"):
        P.profile_specs("a", profs)
    with pytest.raises(SettingsError, match="missing"):
        P.profile_specs("c", profs)


def test_typo_in_profile_names_file_and_suggestion(tmp_path):
    _write(tmp_path, "typo.json", {"settings": {"hand.mes": 0.3}})
    with pytest.raises(SettingsError) as err:
        P.profile_specs("typo", P.load_profiles([tmp_path]))
    assert "typo.json" in str(err.value)
    assert "hand.mess" in str(err.value)


def test_inline_mix_and_file_mix(tmp_path):
    profs = {"x": {}, "y": {}}
    mix = P.parse_mix("x:30,y:70", profs)
    assert [e["weight"] for e in mix["entries"]] == [0.3, 0.7]
    assert mix["random_share"] == 0
    path = _write(tmp_path, "m.json", {
        "entries": [{"profile": "x", "weight": 1, "variation": 0.5, "settings": {"hand.mess": 0.1}},
                    {"profile": "y", "weight": 3}],
        "variation": 1.2, "random_share": 0.1})
    mix = P.parse_mix(str(path), profs)
    assert mix["entries"][0]["variation"] == 0.5
    assert mix["entries"][0]["settings"] == {"hand.mess": 0.1}
    assert mix["entries"][1]["weight"] == 0.75
    assert mix["variation"] == 1.2 and mix["random_share"] == 0.1


def test_mix_errors(tmp_path):
    profs = {"x": {}}
    for bad in ("nope:1", "x:0", "x:-1"):
        with pytest.raises(SettingsError):
            P.parse_mix(bad, profs)
    path = _write(tmp_path, "m.json", {"entries": [{"profile": "x"}], "random_share": 2})
    with pytest.raises(SettingsError, match="random_share"):
        P.parse_mix(str(path), profs)


def test_same_profile_may_repeat_in_a_mix():
    mix = P.parse_mix("default:50,default:50", P.load_profiles())
    assert len(mix["entries"]) == 2


def test_parse_settings():
    assert P.parse_settings(["hand.mess=0.3", "pen.kind=marker", 'hand.slant={"range":[0,5]}']) == {
        "hand.mess": 0.3, "pen.kind": "marker", "hand.slant": {"range": [0, 5]}}


def test_plan_page_precedence():
    profs = {"p": {"extends": None, "description": "", "variation": None,
                   "settings": {"hand.mess": 0.2}, "source": "p.json"}}
    mix = P.parse_mix("p:1", profs)
    mix["entries"][0]["settings"] = {"hand.mess": 0.3}
    record = {"settings": {"hand.mess": 0.4}}
    over = {"hand.mess": 0.5}

    def mess(**kw):
        return P.plan_page(1, profs, mix=mix, **kw)["specs"]["hand.mess"]

    assert mess(record=record, overrides=over) == {"fixed": 0.5}
    assert mess(record=record) == {"fixed": 0.4}
    assert mess() == {"fixed": 0.3}
    mix["entries"][0]["settings"] = {}
    assert mess() == {"fixed": 0.2}


def test_plan_page_variation_precedence():
    profs = {"p": {"extends": None, "description": "", "variation": 0.3, "settings": {}, "source": "p"}}
    assert P.plan_page(1, profs, profile="p")["variation"] == 0.3
    mix = P.parse_mix("p:1", profs)
    mix["variation"] = 0.6
    assert P.plan_page(1, profs, mix=mix)["variation"] == 0.6
    assert P.plan_page(1, profs, mix=mix, variation=0.8)["variation"] == 0.8
    mix["entries"][0]["variation"] = 0.1
    assert P.plan_page(1, profs, mix=mix, variation=0.8)["variation"] == 0.1
    assert P.plan_page(1, {})["variation"] == 1.0


def test_record_profile_replaces_mix_choice():
    profs = {"a": {"extends": None, "description": "", "variation": None,
                   "settings": {"hand.mess": 0.1}, "source": "a"},
             "b": {"extends": None, "description": "", "variation": None,
                   "settings": {"hand.mess": 0.9}, "source": "b"}}
    mix = P.parse_mix("a:1", profs)
    plan = P.plan_page(1, profs, mix=mix, record={"profile": "b"})
    assert plan["profile"] == "b" and plan["specs"]["hand.mess"] == {"fixed": 0.9}


def test_random_share_gives_random_pages():
    profs = P.load_profiles()
    mix = P.parse_mix("default:1", profs)
    mix["random_share"] = 0.5
    n = sum(P.plan_page(s, profs, mix=mix)["profile"] == "random" for s in range(400))
    assert 150 <= n <= 250


def test_cli_catalogue_lists_every_setting(capsys):
    P.main(["catalogue"])
    out = capsys.readouterr().out
    for name in CATALOGUE:
        assert name in out


def test_cli_list_and_show(capsys, tmp_path):
    _write(tmp_path, "w.json", {"description": "neat", "settings": {"hand.mess": 0.1}})
    P.main(["list", "--profiles-dir", str(tmp_path)])
    assert "neat" in capsys.readouterr().out
    P.main(["show", "w", "--profiles-dir", str(tmp_path)])
    assert json.loads(capsys.readouterr().out)["hand.mess"] == {"fixed": 0.1}


def _bad_mix(tmp_path, text):
    path = tmp_path / "bad.json"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("kind", [
    "mix_setting_typo", "mix_bad_json", "mix_list", "mix_entry_not_dict",
    "profile_settings_list", "profile_extends_list", "missing_dir", "profile_bad_json"])
def test_malformed_files_raise_settings_error_naming_source(tmp_path, kind):
    profs = {"x": {}}
    if kind.startswith("mix_"):
        text = {"mix_setting_typo": json.dumps({"entries": [{"profile": "x", "settings": {"hand.mes": 1}}]}),
                "mix_bad_json": "{oops", "mix_list": "[]",
                "mix_entry_not_dict": json.dumps({"entries": ["x"]})}[kind]
        path = _bad_mix(tmp_path, text)
        with pytest.raises(SettingsError, match="bad.json"):
            P.parse_mix(path, profs)
        return
    if kind == "missing_dir":
        with pytest.raises(SettingsError, match="nowhere"):
            P.load_profiles([tmp_path / "nowhere"])
        return
    text = {"profile_settings_list": '{"settings": []}', "profile_extends_list": '{"extends": ["a"]}',
            "profile_bad_json": "{oops"}[kind]
    (tmp_path / "bad.json").write_text(text)
    with pytest.raises(SettingsError, match="bad.json"):
        P.load_profiles([tmp_path])


STARTERS = ["young_child", "child", "teenager", "neat_adult", "hurried_adult", "elderly"]


def _means(name, setting, n=40):
    from synthetic_handwriting.settings import resolve
    specs, _ = P.profile_specs(name, P.load_profiles())
    return sum(resolve(specs, 1.0, f"s{i}")[setting] for i in range(n)) / n


def test_starter_profiles_load_and_resolve():
    from synthetic_handwriting.settings import resolve
    profs = P.load_profiles()
    for name in STARTERS:
        assert profs[name]["description"].strip()
        specs, _ = P.profile_specs(name, profs)
        resolve(specs, 1.0, "seed")


def test_starter_profiles_differ_where_they_should():
    mess = {n: _means(n, "hand.mess") for n in ("young_child", "child", "neat_adult")}
    assert mess["young_child"] > mess["child"] > mess["neat_adult"]
    assert _means("elderly", "pen_hand.tremor") > _means("neat_adult", "pen_hand.tremor") + 0.4
    assert _means("hurried_adult", "hand.mirror_p") == 0


def test_docs_catalogue_matches_the_code():
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "profiles.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start, end = "<!-- catalogue:start -->", "<!-- catalogue:end -->"
    assert text.count(start) == 1 and text.count(end) == 1
    between = text.split(start)[1].split(end)[0]
    assert between.strip() == P.catalogue_markdown().strip()


def test_plan_page_rejects_malformed_record_fields():
    from synthetic_handwriting.profiles import load_profiles, plan_page
    from synthetic_handwriting.settings import SettingsError
    profiles = load_profiles()
    for record in ({"settings": "x"}, {"settings": ["a"]}, {"profile": 5}, {"profile": ["default"]}):
        with pytest.raises(SettingsError):
            plan_page("s", profiles, record=record)


def test_mix_entry_profile_must_be_a_string():
    from synthetic_handwriting.profiles import _entry, load_profiles
    from synthetic_handwriting.settings import SettingsError
    with pytest.raises(SettingsError):
        _entry({"profile": ["default"]}, load_profiles(), "mix")
