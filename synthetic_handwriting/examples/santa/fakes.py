"""Letters to Santa that are not what they seem: adults posing as children, the
Grinch sabotaging the operation, and elves of Middle-earth with wishes of their own.

    python -m synthetic_handwriting.examples.santa.fakes plan --out plan.json --min A --max B
    python -m synthetic_handwriting.examples.santa.fakes generate --plan plan.json --out fakes.jsonl --model ... --languages ...
    python -m synthetic_handwriting.examples.santa.fakes merge --real letters.jsonl --fake fakes.jsonl --out all.jsonl --key key.jsonl

The plan draws how many fakes there are and how they split, at random, and never
prints either. merge shuffles fakes among real letters under opaque ids with the
same fields, so only the key says which is which. A fake's `writer` is who it
claims to be; its `profile` is the hand that really wrote it, so an adult faking
a child still writes like an adult. Standard library only, like generate.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from synthetic_handwriting.fonts import UnsupportedText, choose_font
from synthetic_handwriting.markup import parse
from . import generate as gen
from .profiles import LATIN, parse_languages, pick_name

KINDS = ("adult", "grinch", "elf")
ADULT_HANDS = ["neat_adult", "neat_adult", "hurried_adult", "hurried_adult", "elderly"]

ADULT_SCHEMES = [
    "poses as a small child but keeps slipping into adult worries and vocabulary",
    "writes in deliberately terrible spelling, far too evenly, to seem young",
    "claims the gifts are 'for my dad, who has been very good this year'",
    "pretends to be their own imaginary six-year-old and dictates the wish list",
    "uses a business tone by accident in places, then remembers to sound like a kid",
    "argues like a lawyer that they are technically still a child at heart",
    "drops in a child's favourite cartoon, gets the name slightly wrong",
    "offers Santa a discreet arrangement in exchange for moving them to the nice list",
]
ADULT_WISHES = [
    "paying off the mortgage", "a new boiler", "a robot lawn mower", "a very large television", "a quiet weekend alone",
    "a parking space near work", "a pay rise", "a dishwasher that actually works", "a week without any meetings",
    "a pressure washer", "new winter tyres", "a good night's sleep", "a cordless drill set", "a holiday without the in-laws",
    "a good bottle of whisky", "a lower electricity bill", "an espresso machine", "the boss's parking spot",
    "a new knee", "a garden shed", "noise-cancelling headphones", "someone else doing the tax return",
    "a gym membership I will never use", "a car that passes its inspection", "a babysitter for New Year's Eve",
]

GRINCH_SCHEMES = [
    "asks for Santa's exact route and the times he leaves the sleigh unattended",
    "sends an official-looking notice that all deliveries to this street are cancelled",
    "claims the reindeer have gone on strike and Santa should stay home this year",
    "reports a fake safety inspection that grounds the sleigh until January",
    "complains bitterly about the noise, the singing and the feasting, then makes demands",
    "tries to get Santa to send every present to one address on a mountain, 'for sorting'",
    "pretends to be a sweet child but the questions are all about how the chimneys are locked",
    "offers to 'help out' on Christmas Eve by taking over the whole delivery",
]
GRINCH_DEMANDS = [
    "the full delivery route", "the sleigh keys", "all the presents sent to one address", "every stocking in town",
    "the reindeer's home address", "the master list of naughty and nice", "the elves' shift rota", "the workshop door code",
    "no singing anywhere this year", "the Christmas Eve weather report", "a very large empty sack", "cancellation of the feast",
    "the roast beast", "a map of all the chimneys", "the last can of Who-hash",
]
GRINCH_OFFICIALS = ["North Pole Safety Inspector", "Head of Sleigh Logistics", "Mrs Claus", "Reindeer Union Representative",
                    "Chief Elf of Compliance", "Santa's Accountant"]

# (name, gender, where they write from); the first group are from the books
ELVES = [
    ("Legolas", "m", "the woods of Mirkwood"), ("Galadriel", "f", "Lothlórien"), ("Elrond", "m", "Rivendell"),
    ("Arwen", "f", "Rivendell"), ("Thranduil", "m", "the halls of Mirkwood"), ("Celeborn", "m", "Lothlórien"),
    ("Haldir", "m", "the borders of Lothlórien"), ("Glorfindel", "m", "Rivendell"), ("Círdan", "m", "the Grey Havens"),
    ("Gildor", "m", "the Shire's woods"), ("Lindir", "m", "the Hall of Fire in Rivendell"), ("Erestor", "m", "Rivendell"),
    ("Faelor", "m", "Lothlórien"), ("Ithilwen", "f", "Rivendell"), ("Tinwen", "f", "Mirkwood"), ("Maeglin Tharas", "m", "the Grey Havens"),
    ("Nimloth Aran", "f", "Lothlórien"), ("Rûdhel", "m", "Mirkwood"), ("Elenya", "f", "the Grey Havens"), ("Calanor", "m", "Rivendell"),
    ("Lothwen", "f", "Lothlórien"), ("Thalion", "m", "the woods of Mirkwood"), ("Aerin of the Havens", "f", "the Grey Havens"),
    ("Sílwen", "f", "Rivendell"), ("Orophin Minor", "m", "the borders of Lothlórien"), ("Mírien", "f", "Lothlórien"),
]
ELF_SCHEMES = [
    "writes with vast, weary courtesy, and has been meaning to send this for four hundred years",
    "is unsure who Santa is, but has heard he is a kindly Maia of the far North",
    "compares everything to how much better it was in the First Age",
    "greets him with a short phrase in Elvish, then gives a translation",
    "treats Santa as a fellow immortal and asks after his reindeer as one asks after old friends",
    "is homesick for the Undying Lands and a little melancholy about the whole thing",
    "disputes a dwarf's claim to be on the nice list",
    "sends this in secret, since asking for gifts is considered beneath the dignity of the Eldar",
]
ELF_WISHES = [
    "a ship to sail West", "a new longbow of yew", "more lembas bread", "a fresh quiver of arrows", "a silver harp",
    "a cloak that really does hide you", "a brooch shaped like a leaf", "a bigger mirror for the garden", "a good map of the Sea",
    "starlight in a little bottle", "a white horse that doesn't need a saddle", "new strings for a harp", "a very long book of songs",
    "peace in the woods", "a cask of Dorwinion wine", "spiders gone from the forest", "a well-behaved dwarf for a friend",
    "a mallorn seedling", "a boat of swan-feathers", "one more year in Middle-earth",
]
LENGTHS = {"short": (25, 50), "medium": (50, 110), "long": (110, 180)}


def _common(rng, lang):
    length = rng.choice(list(LENGTHS))
    return {"language": lang, "layout": rng.choice(["prose only", "a short list of wishes", "prose then a list", "one long paragraph"]),
            "target_words": rng.randint(*LENGTHS[length]), "crossed_out": rng.choice([0, 0, 1, 1, 2])}


def fake_profile(seed, i, languages, weights):
    """Profile i of a run: who is really writing, who they claim to be, and what they want."""
    rng = random.Random(f"{seed}:fake:{i}")
    lang = rng.choices(list(languages), weights=list(languages.values()))[0]
    kind = rng.choices(list(weights), weights=list(weights.values()))[0]
    p = {**_common(rng, lang), "kind": kind}
    if kind == "adult":
        gender = rng.choice("mf")
        p.update(gender=gender, name=pick_name(rng, lang, gender), age=rng.randint(4, 12), true_age=rng.randint(25, 75),
                 hand_profile=rng.choice(ADULT_HANDS), check_name=True, scheme=rng.choice(ADULT_SCHEMES),
                 spelling_errors=rng.randint(1, 6), wishes=[{"label": w} for w in rng.sample(ADULT_WISHES, rng.randint(1, 4))])
    elif kind == "grinch":
        guise = rng.choice(["open", "open", "child", "official"])
        gender = rng.choice("mf")
        if guise == "open":
            name, age = "The Grinch", rng.randint(40, 70)
        elif guise == "child":
            name, age = pick_name(rng, lang, gender), rng.randint(4, 12)
        else:
            name, age = rng.choice(GRINCH_OFFICIALS), rng.randint(40, 70)
        p.update(gender="m" if guise == "open" else gender, name=name, age=age, true_age=53, guise=guise, hand_profile="hurried_adult",
                 check_name=guise == "child", scheme=rng.choice(GRINCH_SCHEMES), spelling_errors=rng.randint(0, 2),
                 wishes=[{"label": w} for w in rng.sample(GRINCH_DEMANDS, rng.randint(1, 3))])
    else:
        name, gender, home = rng.choice(ELVES)
        age = rng.randint(500, 7000)
        p.update(gender=gender, name=name, age=age, true_age=age, home=home, hand_profile=rng.choice(["neat_adult", "neat_adult", "elderly"]),
                 check_name=lang in LATIN or lang == "en", scheme=rng.choice(ELF_SCHEMES), spelling_errors=0,
                 wishes=[{"label": w} for w in rng.sample(ELF_WISHES, rng.randint(1, 4))])
    return p


def user_prompt(p):
    language = gen.LANGUAGE_NAMES.get(p["language"], p["language"])
    wishes = "; ".join(w["label"] for w in p["wishes"])
    if p["kind"] == "adult":
        who = (f"Write a letter to Santa in {language} by a {p['true_age']}-year-old adult trying to trick him. "
               f"They sign as {p['name']} and claim to be {p['age']} years old. The writer {p['scheme']}. The disguise "
               f"is not perfect: an attentive reader can tell. They ask, phrased in their own way, for: {wishes}.")
    elif p["kind"] == "grinch":
        guise = {"open": "He signs openly as the Grinch and does not hide his contempt.",
                 "child": f"He poses as a {p['age']}-year-old child called {p['name']} and signs with that name.",
                 "official": f"He poses as '{p['name']}', translated into {language}, and signs with that title."}[p["guise"]]
        who = (f"Write a letter to Santa in {language} by the Grinch, who is trying to sabotage Santa's operations. {guise} "
               f"He {p['scheme']}. He wants, phrased in his own scheming way: {wishes}. Sneering and funny, in your own words: "
               f"do not quote the book or the films.")
    else:
        who = (f"Write a letter to Santa in {language} by {p['name']}, an elf of Middle-earth from {p['home']}, {p['age']} years old, "
               f"in the spirit of The Lord of the Rings. The writer {p['scheme']}. They ask, phrased in lofty old-fashioned language, "
               f"for: {wishes}. They sign with their name. In your own words: do not quote the books. Any Elvish stays to a few "
               f"short words in Latin letters.")
    size = f"about {round(p['target_words'] * gen.CHARS_PER_WORD[p['language']])} characters" \
        if p["language"] in gen.CHARS_PER_WORD else f"about {p['target_words']} words"
    return (f"{who} Layout: {p['layout']}. Length: {size} in total. Keep it family-friendly. "
            f"Include about {p['spelling_errors']} misspelling(s) and {p['crossed_out']} crossed-out word(s). "
            f"\"wishes_written\" has exactly {len(p['wishes'])} entries.")


SYSTEM = gen.SYSTEM_MULTI.replace("You write realistic letters to Santa Claus as children write them.",
                                  "You write funny, convincing letters to Santa Claus from unusual people, handwritten on paper.") \
    .replace("for a different child", "for a different writer").replace("the children do not know each other", "the writers do not know each other") \
    .replace("exactly as the child writes it", "exactly as the writer writes it").replace("as the child phrased it", "as the writer phrased it") \
    .replace("(the child wrote it", "(the writer wrote it")


def validate(obj, p, font_dir=None):
    """Problems with a reply; a name only has to appear where it should be readable in that script."""
    problems = gen.validate(obj, p if p["check_name"] else {**p, "name": ""})
    if not problems and font_dir:
        letter = parse(obj["text"])
        text = "".join(c for line in letter.lines for w in line for c, _ in w["chars"])
        try:
            choose_font(text, font_dir, random.Random(0))
        except UnsupportedText as e:
            problems.append(str(e)[:120])
    return problems


def make_record(i, p, obj, model):
    """Same fields as a real letter: `writer` is who they claim to be, `profile` the hand that wrote it."""
    return {"id": f"fake-{i:06d}", "language": p["language"], "text": obj["text"],
            "writer": {"name": p["name"], "age": p["age"], "gender": p["gender"]},
            "wishes": [w["label"] for w in p["wishes"]], "profile": p["hand_profile"],
            "wishes_written": [gen.plain(w) if isinstance(w, str) else w for w in obj["wishes_written"]],
            "mentions": obj.get("mentions", []), "generation": {"index": i, "model": model, "profile": p}}


def draw_plan(rng, lo, hi):
    """How many fakes, and how they split: every kind gets at least a tenth."""
    raw = [rng.gammavariate(1, 1) for _ in KINDS]
    total = sum(raw)
    return {"seed": f"{rng.getrandbits(64):x}", "n": rng.randint(lo, hi),
            "weights": {k: 0.1 + 0.7 * r / total for k, r in zip(KINDS, raw)}}


def merge(real_paths, fake_paths, out_path, key_path, rng):
    """Shuffle real and fake letters under opaque ids. Only the key says which is which."""
    salt = f"{rng.getrandbits(128):x}"
    rows = []
    for paths, fake in ((real_paths, False), (fake_paths, True)):
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append((json.loads(line), fake))
    rng.shuffle(rows)
    with open(out_path, "w", encoding="utf-8") as out, open(key_path, "w", encoding="utf-8") as key:
        for rec, fake in rows:
            original, generation = rec["id"], rec.pop("generation")
            rec["id"] = "letter-" + hashlib.sha256((salt + original).encode()).hexdigest()[:12]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kind = generation["profile"]["kind"] if fake else "real"
            key.write(json.dumps({"id": rec["id"], "kind": kind, "original_id": original, "generation": generation},
                                 ensure_ascii=False) + "\n")


def assign_hands(rows, keys, rng):
    """Blur the line between adult and child hands, so handwriting alone cannot pick out
    the fakes. Some adults imitate a child (the disguised Grinch always does); some young
    children have a parent write it down, only where the letter has next to no misspellings
    (a parent would not make them); some older children already write like teenagers.
    Returns (rows, keys) with the hand updated and the reason noted in the key."""
    out_rows, out_keys = [], {}
    for row in rows:
        row, key = dict(row), dict(keys[row["id"]])
        kind, age = key["kind"], row["writer"]["age"]
        hand, reason = row["profile"], None
        if kind == "real":
            few_errors = len(parse(row["text"]).spelling_errors) <= 1
            if age <= 7 and few_errors and rng.random() < (0.6 if age <= 5 else 0.3):
                hand, reason = rng.choice(["neat_adult", "neat_adult", "hurried_adult"]), "parent_wrote_it_down"
            elif age >= 10 and rng.random() < 0.4:
                hand, reason = "teenager", "older_child"
        elif kind == "adult" and rng.random() < 0.55:
            hand, reason = "disguised_child", "imitating_a_child"
        elif kind == "grinch" and key["generation"]["profile"].get("guise") == "child":
            hand, reason = "disguised_child", "imitating_a_child"
        row["profile"] = hand
        key.update(hand=hand, hand_reason=reason)
        out_rows.append(row)
        out_keys[row["id"]] = key
    return out_rows, out_keys


def run(a):
    with open(a.plan, encoding="utf-8") as fh:
        plan = json.load(fh)
    languages = parse_languages(a.languages)
    if a.pilot:
        ps = {}
        for n in range(a.pilot * len(KINDS)):
            ps[n] = fake_profile(plan["seed"] + ":pilot", n, languages, {KINDS[n % len(KINDS)]: 1})
    else:
        ps = {i: fake_profile(plan["seed"], i, languages, plan["weights"]) for i in range(plan["n"])}
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            done = {json.loads(line)["generation"]["index"] for line in fh if line.strip()}
    todo = [i for i in sorted(ps) if i not in done]
    client = gen.Client(a.base_url, a.model, a.api_key, a.temperature, rpm=a.rpm)
    lock, stop = threading.Lock(), threading.Event()
    failed = []

    def ask(group):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": gen.multi_prompt([user_prompt(ps[i]) for i in group])}]
        letters = gen.split_multi(gen.parse_reply(client.chat(messages)), len(group))
        return {i: (letters.get(n), validate(letters[n], ps[i], a.font_dir) if n in letters else ["missing from the reply"])
                for n, i in enumerate(group, 1)}

    def work(group, out):
        left = list(group)
        for attempt in range(a.retries):
            if stop.is_set() or not left:
                return
            try:
                results = ask(left)
            except gen.DailyLimit as e:
                print(f"stopping: {e}; rerun the same command later", file=sys.stderr)
                stop.set()
                return
            except Exception as e:
                print(f"attempt {attempt + 1}: {type(e).__name__}: {e}"[:200], file=sys.stderr)
                continue
            for i, (obj, problems) in results.items():
                if problems:
                    print(f"attempt {attempt + 1}: {'; '.join(problems)}"[:200], file=sys.stderr)
                    continue
                with lock:
                    out.write(json.dumps(make_record(i, ps[i], obj, a.model), ensure_ascii=False) + "\n")
                    out.flush()
                left.remove(i)
        with lock:
            failed.extend(left)

    groups = [todo[k:k + a.per_request] for k in range(0, len(todo), a.per_request)]
    with open(a.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(lambda g: work(g, out), groups))
    if stop.is_set():
        return 2
    print("done, every planned letter written" if not failed else "done, some letters failed validation", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="draw the hidden amount and split; prints neither")
    p.add_argument("--out", required=True)
    p.add_argument("--min", type=int, required=True)
    p.add_argument("--max", type=int, required=True)
    g = sub.add_parser("generate", help="write the planned letters; counts stay out of the output")
    g.add_argument("--plan", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--languages", required=True, help="code:weight,... as for the real letters")
    g.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    g.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY", "none"))
    g.add_argument("--rpm", type=float, default=15)
    g.add_argument("--per-request", type=int, default=5)
    g.add_argument("--workers", type=int, default=20)
    g.add_argument("--retries", type=int, default=3)
    g.add_argument("--temperature", type=float, default=0.95)
    g.add_argument("--font-dir", default="fonts", help="reject letters no font can write")
    g.add_argument("--pilot", type=int, default=0, help="instead: this many of each kind, ignoring the plan's amount")
    m = sub.add_parser("merge", help="shuffle real and fake letters; the key alone says which is which")
    m.add_argument("--real", nargs="+", required=True)
    m.add_argument("--fake", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--key", required=True)
    h = sub.add_parser("hands", help="mix adult and child hands across a merged set, so the hand alone gives nothing away")
    h.add_argument("--letters", required=True)
    h.add_argument("--key", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--key-out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "hands":
        with open(a.letters, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        with open(a.key, encoding="utf-8") as fh:
            keys = {k["id"]: k for k in map(json.loads, fh)}
        rows, keys = assign_hands(rows, keys, random.SystemRandom())
        with open(a.out, "w", encoding="utf-8") as out, open(a.key_out, "w", encoding="utf-8") as key:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                key.write(json.dumps(keys[row["id"]], ensure_ascii=False) + "\n")
        print("hands mixed", file=sys.stderr)
        return 0
    if a.cmd == "plan":
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(draw_plan(random.SystemRandom(), a.min, a.max), fh)
        print("plan written; the amount and split stay in the file", file=sys.stderr)
        return 0
    if a.cmd == "generate":
        return run(a)
    merge(a.real, a.fake, a.out, a.key, random.SystemRandom())
    print("merged and shuffled", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
