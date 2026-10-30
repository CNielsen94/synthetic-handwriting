"""Writer profiles and mixes as JSON, and the per-page plan that merges them.

A profile is a named set of setting specs, optionally extending another. A mix
picks a profile per page by weight. plan_page merges catalogue defaults,
profile, mix entry, input record and overrides, in that order of precedence.
"""
import argparse
import json
import os

from .settings import CATALOGUE, SettingsError, parse_spec, stream

BUILTIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_data")
_PROFILE_KEYS = ("settings", "extends", "description", "variation")


def _check_variation(value, where):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise SettingsError(f"{where}: variation must be a number of at least 0, got {value!r}")
    return value


def _profile(name, body, path):
    if not isinstance(body, dict):
        raise SettingsError(f"profile {name!r} in {path}: expected a JSON object")
    if not isinstance(body.get("settings", {}), dict):
        raise SettingsError(f"profile {name!r} in {path}: settings must be a JSON object")
    if body.get("extends") is not None and not isinstance(body["extends"], str):
        raise SettingsError(f"profile {name!r} in {path}: extends must be a profile name")
    unknown = set(body) - set(_PROFILE_KEYS)
    if unknown:
        raise SettingsError(f"profile {name!r} in {path}: unknown keys {sorted(unknown)}")
    return {"extends": body.get("extends"), "description": body.get("description", ""),
            "variation": _check_variation(body.get("variation"), f"profile {name!r} in {path}"),
            "settings": body.get("settings", {}), "source": path}


def load_profiles(dirs=()):
    """Built-in profiles, then each folder in order; later names replace earlier ones."""
    profiles = {}
    for folder in [BUILTIN_DIR, *dirs]:
        if not os.path.isdir(folder):
            raise SettingsError(f"profiles folder {str(folder)!r} does not exist")
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(folder, fname)
            try:
                with open(path) as f:
                    data = json.load(f)
            except json.JSONDecodeError as exc:
                raise SettingsError(f"{path}: not valid JSON ({exc})") from exc
            if not isinstance(data, dict):
                raise SettingsError(f"{path}: expected a JSON object at the top level")
            if any(k in data for k in _PROFILE_KEYS):
                profiles[os.path.splitext(fname)[0]] = _profile(os.path.splitext(fname)[0], data, path)
            else:
                for name, body in data.items():
                    profiles[name] = _profile(name, body, path)
    return profiles


def _parse_all(profile, raw):
    specs = {}
    for name, value in raw.items():
        try:
            specs[name] = parse_spec(name, value)
        except SettingsError as exc:
            raise SettingsError(f"{profile['source']}: {exc}") from exc
    return specs


def profile_specs(name, profiles):
    """Merged specs along the extends chain, and the profile's own variation."""
    if name is None or name == "random":
        return {}, None
    chain = []
    current = name
    while current is not None:
        if current in chain:
            cycle = " -> ".join(chain[chain.index(current):] + [current])
            raise SettingsError(f"profile {name!r} ({profiles[name]['source']}): extends cycle {cycle}")
        if current not in profiles:
            if not chain:
                raise SettingsError(f"unknown profile {current!r}; known: {sorted(profiles)}")
            child = profiles[chain[-1]]
            raise SettingsError(f"profile {chain[-1]!r} ({child['source']}) extends missing "
                                f"profile {current!r} (chain {' -> '.join(chain + [current])})")
        chain.append(current)
        current = profiles[current]["extends"]
    specs = {}
    for link in reversed(chain):
        specs.update(_parse_all(profiles[link], profiles[link]["settings"]))
    return specs, profiles[name]["variation"]


def parse_settings(pairs):
    """'hand.mess=0.3' pairs to {name: value}, values read as JSON when possible."""
    out = {}
    for pair in pairs:
        key, sep, text = pair.partition("=")
        if not sep or not key:
            raise SettingsError(f"expected NAME=VALUE, got {pair!r}")
        try:
            out[key] = json.loads(text)
        except json.JSONDecodeError:
            out[key] = text
    return out


def _entry(item, profiles, where):
    if not isinstance(item, dict):
        raise SettingsError(f"{where}: each mix entry must be a JSON object, got {item!r}")
    name = item.get("profile")
    if not isinstance(name, str):
        raise SettingsError(f"{where}: a mix entry's profile must be a name, got {name!r}")
    if name != "random" and name not in profiles:
        raise SettingsError(f"{where}: unknown profile {name!r}; known: {sorted(profiles)}")
    weight = item.get("weight", 1)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
        raise SettingsError(f"{where}: weight for {name!r} must be above 0, got {weight!r}")
    settings = item.get("settings", {})
    if not isinstance(settings, dict):
        raise SettingsError(f"{where}: settings for {name!r} must be a JSON object")
    for key, value in settings.items():
        try:
            parse_spec(key, value)
        except SettingsError as exc:
            raise SettingsError(f"{where}: {exc}") from exc
    return {"profile": name, "weight": float(weight),
            "variation": _check_variation(item.get("variation"), where), "settings": settings}


def parse_mix(spec, profiles):
    """A mix from a JSON file path or an inline 'a:30,b:70'; weights are normalised."""
    if os.path.isfile(spec):
        try:
            with open(spec) as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise SettingsError(f"{spec}: not valid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise SettingsError(f"{spec}: expected a JSON object at the top level")
        items = data.get("entries")
        if not isinstance(items, list) or not items:
            raise SettingsError(f"{spec}: a mix needs a non-empty 'entries' list")
        variation = _check_variation(data.get("variation"), spec)
        share = data.get("random_share", 0)
        where = spec
    else:
        items = []
        for part in spec.split(","):
            name, sep, weight = part.strip().partition(":")
            try:
                items.append({"profile": name, "weight": float(weight) if sep else 1})
            except ValueError as exc:
                raise SettingsError(f"mix {spec!r}: bad weight in {part!r}") from exc
        variation, share, where = None, 0, f"mix {spec!r}"
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 1:
        raise SettingsError(f"{where}: random_share must be from 0 to 1, got {share!r}")
    entries = [_entry(item, profiles, where) for item in items]
    total = sum(e["weight"] for e in entries)
    for e in entries:
        e["weight"] = e["weight"] / total
    return {"entries": entries, "variation": variation, "random_share": share}


def _layer(specs, raw):
    for name, value in raw.items():
        specs[name] = parse_spec(name, value)


def plan_page(seed, profiles, profile=None, mix=None, record=None, overrides=None, variation=None):
    """The merged specs and variation for one page.

    A mix, when given, replaces `profile`; a record profile replaces the mix choice.
    The run variation argument beats the mix-level one.
    """
    record = record or {}
    if not isinstance(record.get("settings", {}), dict):
        raise SettingsError(f"record settings must be a JSON object, got {record['settings']!r}")
    if record.get("profile") is not None and not isinstance(record["profile"], str):
        raise SettingsError(f"record profile must be a name, got {record['profile']!r}")
    name, index, entry = profile, None, None
    if mix is not None:
        rng = stream(seed, "mix")
        if rng.random() < mix["random_share"]:
            name = "random"
        else:
            pick = rng.random()
            index = len(mix["entries"]) - 1
            total = 0.0
            for i, e in enumerate(mix["entries"]):
                total += e["weight"]
                if pick < total:
                    index = i
                    break
            entry = mix["entries"][index]
            name = entry["profile"]
    if record.get("profile"):
        name, index, entry = record["profile"], None, None
    specs, profile_variation = profile_specs(name, profiles)
    specs = dict(specs)
    if entry is not None:
        _layer(specs, entry["settings"])
    _layer(specs, record.get("settings", {}))
    _layer(specs, overrides or {})
    chosen = None
    for candidate in (entry and entry["variation"], variation,
                      mix and mix["variation"], profile_variation):
        if candidate is not None:
            chosen = candidate
            break
    return {"profile": name or "random", "entry": index,
            "variation": 1.0 if chosen is None else chosen, "specs": specs}


def _show(value):
    return json.dumps(value) if isinstance(value, dict) else str(value)


def catalogue_markdown():
    """A table of every setting: kind, default, valid values and what it does."""
    rows = ["| setting | kind | default | valid | what it does |", "|---|---|---|---|---|"]
    for name, s in CATALOGUE.items():
        default = "depends on other settings" if callable(s.default) else _show(s.default)
        if s.allowed is not None:
            valid = ", ".join(str(a) for a in s.allowed)
        elif s.hard is not None:
            valid = f"{s.hard[0]} to {s.hard[1]}"
        else:
            valid = "text"
        rows.append(f"| {name} | {s.kind} | {default} | {valid} | {s.doc} |")
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="profiles", description="Inspect settings and writer profiles.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalogue", help="print every setting as a markdown table")
    for cmd in ("list", "show"):
        p = sub.add_parser(cmd)
        if cmd == "show":
            p.add_argument("name")
        p.add_argument("--profiles-dir", action="append", default=[])
    args = parser.parse_args(argv)
    if args.cmd == "catalogue":
        print(catalogue_markdown())
        return
    profiles = load_profiles(args.profiles_dir)
    if args.cmd == "list":
        for name, p in sorted(profiles.items()):
            print(f"{name}\textends {p['extends'] or '-'}\t{p['description']}")
    else:
        specs, _ = profile_specs(args.name, profiles)
        print(json.dumps(specs, indent=2))


if __name__ == "__main__":
    main()
