"""Writer profiles: the concrete facts a letter is written from.

    python -m synthetic_handwriting.examples.santa.profiles --n 1000 --out profiles.jsonl [--languages en:0.8,da:0.2] [--seed 0]
    python -m synthetic_handwriting.examples.santa.diversity profiles.jsonl

Everything the LLM would otherwise pick by itself (and collapse on) is drawn
here: name, siblings and their names, a pet and its name, and the actual wish
list. The LLM only writes the letter around these facts, so they are also the
ground truth. Profile i depends only on (seed, i).
"""
import argparse
import csv
import json
import os
import random
from functools import lru_cache

DATA = os.path.join(os.path.dirname(__file__), "data")

PERSONALITIES = ["shy", "bossy", "funny", "worried", "very polite", "chatty", "practical",
                 "dreamy", "competitive", "kind", "a bit cheeky", "sleepy", "anxious to be on the nice list",
                 "matter-of-fact", "dramatic", "curious", "generous", "a little grumpy", "proud", "silly"]
TOPICS = ["moving house", "a grandparent", "school", "a best friend", "a sports team", "snow",
          "the elves", "the reindeer", "a broken toy", "being good this year (or not)", "a holiday trip",
          "nothing in particular", "a lost tooth", "a sick family member", "a new school",
          "a hobby like drawing, dancing or music", "a cousin visiting", "a favourite TV show or game",
          "a birthday", "Santa's chimney or how he gets in", "last year's present"]
HOMES = ["lives with mum and dad", "lives with mum and dad", "lives with mum and dad", "has two homes",
         "lives with mum", "lives with dad", "lives with grandparents", "recently moved to a new country"]
LAYOUTS = ["prose only", "a numbered list of wishes", "a bulleted list of wishes", "prose then a list",
           "a list first, then a few sentences", "one long run-on paragraph", "very short separate lines"]
QUIRKS = ["writes some words in ALL CAPS", "barely uses punctuation", "uses lots of exclamation marks",
          "repeats 'please' a lot", "draws attention to their own handwriting or spelling",
          "counts things or uses numbers a lot", "writes 'ha ha' or jokes", "changes their mind mid-letter",
          "addresses Mrs Claus or Rudolph too", "talks about themselves in detail before asking"]
EXTRAS = ["asks Santa a question", "adds a P.S.", "thanks Santa for last year's present",
          "bargains or promises to be good", "mentions leaving cookies or carrots",
          "wonders whether Santa is real", "apologises for something they did",
          "says what they will leave out for Santa"]
LENGTH_WORDS = {"very short": (8, 30), "short": (30, 60), "medium": (60, 110), "long": (110, 180)}

SIBLING_COUNTS = {0: 20, 1: 45, 2: 25, 3: 8, 4: 2}
PET_SHARE = 0.45
PETS = {"dog": 34, "cat": 30, "rabbit": 7, "fish": 7, "hamster": 6, "guinea pig": 5, "budgie": 4,
        "horse": 2, "tortoise": 2, "chickens": 1, "lizard": 1, "rat": 1}
PET_NAMES = ["Max", "Luna", "Bella", "Simba", "Coco", "Milo", "Oscar", "Nala", "Lola", "Rocky",
             "Charlie", "Daisy", "Teddy", "Bonnie", "Molly", "Pepper", "Ginger", "Oreo", "Mochi",
             "Biscuit", "Peanut", "Muffin", "Zorro", "Kiki", "Pippi", "Snowball", "Shadow", "Smokey",
             "Tiger", "Lucky", "Bubbles", "Nemo", "Dotty", "Fluffy", "Rambo", "Fido", "Pluto", "Bolt",
             "Sushi", "Noodle", "Waffles", "Pumpkin", "Cookie", "Gizmo", "Ziggy", "Bamse", "Mimi",
             "Felix", "Leo", "Lilly", "Rex", "Sky", "Flash", "Speedy", "Sir Fluffington", "Mr Whiskers",
             "Princess", "Thor", "Loki", "Hugo", "Elsa", "Olaf", "Polly", "Sunny", "Hazel", "Juno"]
LATIN = {"en", "da", "de", "fr", "es", "sv", "nl", "pl", "vi"}
FOREIGN_NAME_SHARE = 0.08          # a Danish letter from a Zofia or an Ahmed
NAME_FLATTEN = 0.6                 # weight ** 0.6: common names stay common, the tail gets drawn too
MIN_PEOPLE, MIN_NAMES = 2, 300     # drop single-person names when at least 300 others remain
WISH_COUNTS = [1, 2, 3, 3, 4, 4, 5, 6, 8]
BRAND_SHARE = 0.5                  # chance a branded item is asked for by brand


def strip_vowel_marks(text):
    """Remove optional vowel marks (Arabic harakat, Hebrew niqqud). Children rarely
    write them, and a name stored with them would never match the letter."""
    return "".join(c for c in text if not (0x064B <= ord(c) <= 0x0652 or ord(c) == 0x0670
                                           or 0x05B0 <= ord(c) <= 0x05C7))


@lru_cache(maxsize=None)
def names_table():
    """{language: {gender: ([names], [weights])}}; unisex names count for both genders.

    names.csv comes from Wikidata (scripts/fetch_names.py); a language listed in
    names_curated.csv takes its names from there instead. Names held by a single
    person in Wikidata are dropped where the language has enough others (they
    are mostly foreign footballers and the like)."""
    rows = {}
    for fname in ("names.csv", "names_curated.csv"):
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            by_lang = {}
            for row in csv.DictReader(fh):
                by_lang.setdefault(row["language"], []).append(row)
        rows.update(by_lang)                  # curated file replaces whole languages
    out = {}
    for lang, rs in rows.items():
        kept = [r for r in rs if int(r["weight"]) >= MIN_PEOPLE]
        if len(kept) >= MIN_NAMES:
            rs = kept
        g = out.setdefault(lang, {"m": ([], []), "f": ([], [])})
        for row in rs:
            for gender in ("m", "f") if row["gender"] == "u" else (row["gender"],):
                g[gender][0].append(strip_vowel_marks(row["name"]))
                g[gender][1].append(float(row["weight"]) ** NAME_FLATTEN)
    return out


@lru_cache(maxsize=None)
def gifts_table():
    with open(os.path.join(DATA, "gifts.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["age_min"], r["age_max"], r["weight"] = int(r["age_min"]), int(r["age_max"]), float(r["weight"])
    return rows


def pick_name(rng, language, gender, avoid=()):
    table = names_table()
    if language in LATIN and rng.random() < FOREIGN_NAME_SHARE:
        language = rng.choice(sorted(LATIN & set(table)))
    names, weights = table[language][gender]
    for _ in range(20):
        name = rng.choices(names, weights)[0]
        if name not in avoid:
            return name
    return name


def pick_siblings(rng, language, writer_age, writer_name):
    n = rng.choices(list(SIBLING_COUNTS), weights=list(SIBLING_COUNTS.values()))[0]
    siblings, used = [], {writer_name}
    for k in range(n):
        gender = rng.choice("mf")
        if k == 0 and rng.random() < 0.03:
            age, relation = writer_age, "twin"
        elif rng.random() < 0.5:
            age = writer_age + rng.randint(1, 8)
            relation = "older"
        else:
            age = max(0, writer_age - rng.randint(1, 8))
            relation = "baby" if age == 0 else "younger"
        name = pick_name(rng, language, gender, used)
        used.add(name)
        siblings.append({"name": name, "gender": gender, "age": age, "relation": relation})
    return siblings


def pick_pet(rng, language):
    if rng.random() >= PET_SHARE:
        return None
    species = rng.choices(list(PETS), weights=list(PETS.values()))[0]
    # Latin-script letters draw from a pet-name list or a human name; other scripts use human names
    if language in LATIN and rng.random() < 0.6:
        name = rng.choice(PET_NAMES)
    else:
        name = pick_name(rng, language, rng.choice("mf"))
    return {"species": species, "name": name}


def satisfies(requires, siblings, pet):
    """Whether a wish that assumes a family member or pet ("a bed for our dog",
    "for my little sister's cough to go away") fits this child."""
    if not requires:
        return True
    if requires in PETS or requires == "fish":
        return bool(pet) and pet["species"] == requires
    gender = "f" if "sister" in requires else "m"
    relations = {"baby_": {"baby"}, "younger_": {"younger", "baby"}}
    wanted = next((rel for prefix, rel in relations.items() if requires.startswith(prefix)), None)
    return any(s["gender"] == gender and (wanted is None or s["relation"] in wanted) for s in siblings)


def pick_wishes(rng, age, k, siblings, pet):
    pool = [g for g in gifts_table() if g["age_min"] <= age <= g["age_max"]
            and satisfies(g["requires"], siblings, pet)]
    chosen, per_category = [], {}
    while len(chosen) < k and pool:
        g = rng.choices(pool, weights=[x["weight"] for x in pool])[0]
        pool.remove(g)
        if per_category.get(g["category"], 0) >= 2:
            continue
        per_category[g["category"]] = per_category.get(g["category"], 0) + 1
        wish = {"id": g["id"], "label": g["label"], "category": g["category"], "kind": g["kind"]}
        if g["brand"] and rng.random() < BRAND_SHARE:
            wish["brand"] = g["brand"]
        chosen.append(wish)
    return chosen


def make_profile(rng, languages):
    lang = rng.choices(list(languages), weights=list(languages.values()))[0]
    age = rng.randint(4, 12)
    gender = rng.choice("mf")
    name = pick_name(rng, lang, gender)
    if age <= 5:
        length = "very short"
    elif age <= 7:
        length = rng.choice(["very short", "short", "short", "medium"])
    else:
        length = rng.choice(["short", "medium", "medium", "long"])
    lo, hi = LENGTH_WORDS[length]
    k = rng.choice(WISH_COUNTS)
    if age <= 5:
        k = min(k, 3)
    siblings = pick_siblings(rng, lang, age, name)
    pet = pick_pet(rng, lang)
    wishes = pick_wishes(rng, age, k, siblings, pet)
    return {
        "language": lang,
        "age": age,
        "gender": gender,
        "name": name,
        "home": rng.choice(HOMES),
        "siblings": siblings,
        "pet": pet,
        "personality": rng.choice(PERSONALITIES),
        "topic": rng.choice(TOPICS),
        "layout": rng.choice(LAYOUTS),
        "wishes": wishes,
        "quirks": rng.sample(QUIRKS, rng.choice([0, 1, 1, 2])),
        "extras": rng.sample(EXTRAS, rng.choice([0, 1, 1, 2])),
        # younger children misspell more and write shorter letters
        "spelling_errors": max(0, int(rng.gauss(6 - age / 2, 1.5))),
        "crossed_out": rng.choice([0, 0, 1, 1, 2]),
        "length": length,
        # a greeting, a signature and a few words per wish set a floor on any letter
        "target_words": max(rng.randint(lo, hi), 8 + 4 * len(wishes) + rng.randint(0, 10)),
    }


def profile_for(seed, i, languages):
    return make_profile(random.Random(f"{seed}:{i}"), languages)


def parse_languages(spec):
    out = {}
    for part in spec.split(","):
        code, _, w = part.partition(":")
        out[code.strip()] = float(w or 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--languages", default="en:0.8,da:0.05,de:0.05,es:0.05,zh:0.05")
    ap.add_argument("--seed", default="0")
    a = ap.parse_args(argv)
    languages = parse_languages(a.languages)
    missing = set(languages) - set(names_table())
    if missing:
        raise SystemExit(f"no names for: {sorted(missing)}")
    with open(a.out, "w", encoding="utf-8") as fh:
        for i in range(a.n):
            fh.write(json.dumps({"index": i, **profile_for(a.seed, i, languages)}, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} profiles to {a.out}")


if __name__ == "__main__":
    main()
