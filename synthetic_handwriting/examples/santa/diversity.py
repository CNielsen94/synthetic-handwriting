"""How varied is a set of profiles or letters?

    python -m synthetic_handwriting.examples.santa.diversity profiles.jsonl
    python -m synthetic_handwriting.examples.santa.diversity letters.jsonl --text      # also look at the letter texts

Per field: distinct values, the most common ones, and the effective number of
values (exp of the entropy: how many equally common values the spread is worth).
A field whose effective number is far below its distinct count is collapsing
onto a few values. Also: exact and near-duplicate profiles, and for letters
distinct n-grams and repeated openings/sign-offs.
"""
import argparse
import json
import math
import random
import re
from collections import Counter

SKIP = {"id", "text", "generation.index", "index"}


def flatten(obj, prefix=""):
    """{'a': {'b': 1}, 'c': [x, y]} -> {'a.b': [1], 'c': [x, y]}; every field maps to a list of values."""
    out = {}
    for k, v in obj.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list):
            vals = []
            for item in v:
                if isinstance(item, dict):   # e.g. siblings: count their sub-fields separately
                    for sk, sv in flatten(item).items():
                        out.setdefault(f"{key}[].{sk}", []).extend(sv)
                else:
                    vals.append(item)
            out.setdefault(key + "[]", []).extend(vals)
            out.setdefault(key + "#", []).append(len(v))
        else:
            out[key] = [v]
    return out


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def profile_of(row):
    """Letters carry their profile under generation.profile, plus what the LLM chose
    itself (name, wishes, mentions) under letter.*; profile files are the profile."""
    if "text" not in row:
        return row
    chosen = {k: row[k] for k in ("writer", "child", "wishes", "mentions") if k in row}
    return {**row.get("generation", {}).get("profile", {}), "letter": chosen}


def field_stats(values):
    c = Counter(json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v for v in values)
    n = sum(c.values())
    h = -sum(k / n * math.log(k / n) for k in c.values()) if n else 0.0
    return {"n": n, "distinct": len(c), "effective": math.exp(h), "top": c.most_common(5)}


def near_duplicates(profiles, threshold=0.8, pairs=20000, seed=0):
    """Share of random profile pairs that agree on at least `threshold` of their scalar fields."""
    flat = [{k: json.dumps(v, ensure_ascii=False) for k, v in flatten(p).items()} for p in profiles]
    if len(flat) < 2:
        return 0.0
    rng = random.Random(seed)
    close = 0
    for _ in range(pairs):
        a, b = rng.sample(flat, 2)
        keys = set(a) | set(b)
        same = sum(a.get(k) == b.get(k) for k in keys)
        close += same / len(keys) >= threshold
    return close / pairs


def text_stats(texts):
    words = [re.findall(r"\w+", t.lower()) for t in texts]
    out = {}
    for n in (1, 2, 3):
        grams = [tuple(w[i:i + n]) for w in words for i in range(len(w) - n + 1)]
        out[f"distinct-{n}"] = len(set(grams)) / max(1, len(grams))
    lines = [[l.strip() for l in t.splitlines() if l.strip()] for t in texts]
    out["openings"] = Counter(ls[0] for ls in lines if ls).most_common(5)
    out["closings"] = Counter(ls[-1] for ls in lines if ls).most_common(5)
    return out


def report(rows, with_text=False):
    profiles = [profile_of(r) for r in rows]
    fields = {}
    for p in profiles:
        for k, vals in flatten(p).items():
            if k not in SKIP:
                fields.setdefault(k, []).extend(vals)
    lines = [f"# Diversity report: {len(profiles)} profiles", ""]
    keys = [json.dumps(p, sort_keys=True, ensure_ascii=False) for p in profiles]
    dupes = len(keys) - len(set(keys))
    lines += [f"- exact duplicate profiles: {dupes}",
              f"- near-duplicate pairs (>=80% fields equal): {near_duplicates(profiles):.2%}", ""]
    lines += ["| field | values | distinct | effective | top 5 (share) |", "|---|---|---|---|---|"]
    for k in sorted(fields):
        if not fields[k]:                     # e.g. siblings[] when siblings are objects
            continue
        s = field_stats(fields[k])
        top = ", ".join(f"{v} ({c / s['n']:.0%})" for v, c in s["top"])
        lines.append(f"| {k} | {s['n']} | {s['distinct']} | {s['effective']:.1f} | {top} |")
    if with_text:
        texts = [r["text"] for r in rows if "text" in r]
        t = text_stats(texts)
        lines += ["", f"## Letter texts ({len(texts)})", ""]
        lines += [f"- distinct-1/2/3: {t['distinct-1']:.2f} / {t['distinct-2']:.2f} / {t['distinct-3']:.2f}"]
        lines += ["- most common openings: " + "; ".join(f"{o!r} x{c}" for o, c in t["openings"])]
        lines += ["- most common closings: " + "; ".join(f"{o!r} x{c}" for o, c in t["closings"])]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--text", action="store_true", help="also analyse letter texts")
    a = ap.parse_args(argv)
    print(report(load(a.path), a.text))


if __name__ == "__main__":
    main()
