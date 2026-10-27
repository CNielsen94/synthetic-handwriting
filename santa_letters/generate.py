"""Generate letter records with an LLM behind any OpenAI-compatible endpoint
(Ollama, vLLM, LM Studio, llama.cpp server, or a hosted API).

    python -m santa_letters.generate --n 100 --out letters.jsonl --model qwen3:4b-instruct
    python -m santa_letters.batch letters.jsonl out/run1

Standard library only. Each call gets a randomly drawn child profile, because
small models write the same letter over and over when asked the same thing.
Replies are validated (JSON shape, balanced markup) and retried; records that
keep failing are skipped and counted. Appends to --out, so it can be resumed.
"""
import argparse
import json
import os
import random
import re
import sys
import urllib.request

LANGUAGE_NAMES = {
    "en": "English", "da": "Danish", "de": "German", "fr": "French", "es": "Spanish",
    "sv": "Swedish", "nl": "Dutch", "pl": "Polish", "ru": "Russian", "el": "Greek",
    "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "he": "Hebrew", "hi": "Hindi", "th": "Thai", "vi": "Vietnamese",
}
PERSONALITIES = ["shy", "bossy", "funny", "worried", "very polite", "chatty", "practical",
                 "dreamy", "competitive", "kind", "a bit cheeky", "sleepy", "anxious to be on the nice list",
                 "matter-of-fact", "dramatic", "curious", "generous", "a little grumpy", "proud", "silly"]
TOPICS = ["a new baby sibling", "moving house", "a pet", "a grandparent", "school",
          "a best friend", "a sports team", "snow", "the elves", "the reindeer",
          "a broken toy", "being good this year (or not)", "a holiday trip", "nothing in particular",
          "a lost tooth", "a sick family member", "a new school", "a hobby like drawing, dancing or music",
          "a fight with a sibling", "a cousin visiting", "a favourite TV show or game", "a birthday",
          "Santa's chimney or how he gets in", "last year's present"]
LAYOUTS = ["prose only", "a numbered list of wishes", "a bulleted list of wishes", "prose then a list",
           "a list first, then a few sentences", "one long run-on paragraph", "very short separate lines"]
WISH_STYLES = ["specific products with brand names", "vague wishes (\"something with horses\")",
               "ordinary toys", "one big impossible wish among normal ones", "mostly things for other people",
               "very practical things", "pets and animals", "experiences, not things"]
QUIRKS = ["writes some words in ALL CAPS", "barely uses punctuation", "uses lots of exclamation marks",
          "repeats 'please' a lot", "draws attention to their own handwriting or spelling",
          "counts things or uses numbers a lot", "writes 'ha ha' or jokes", "changes their mind mid-letter",
          "addresses Mrs Claus or Rudolph too", "talks about themselves in detail before asking"]
EXTRAS = ["asks Santa a question", "adds a P.S.", "thanks Santa for last year's present",
          "bargains or promises to be good", "mentions leaving cookies or carrots",
          "wonders whether Santa is real", "asks for something for a sibling or friend too",
          "apologises for something they did", "says what they will leave out for Santa"]
FAMILIES = ["lives with mum and dad", "has two homes", "lives with mum", "lives with dad",
            "lives with grandparents", "is an only child", "is one of many siblings", "has a twin",
            "recently moved to a new country"]
LENGTH_WORDS = {"very short": (8, 30), "short": (30, 60), "medium": (60, 110), "long": (110, 180)}

SYSTEM = """You write realistic letters to Santa Claus as children write them.
Answer with ONE JSON object and nothing else:
{"child": {"name": str, "age": int}, "wishes": [str], "mentions": [str], "text": str}
- "text" is the letter exactly as the child writes it, with real line breaks (\\n).
- Mark a crossed-out word as ~~word~~ (the child wrote it, then scribbled it out).
- Mark a misspelling as {written|intended}, e.g. {raindeer|reindeer}. Only the
  written form appears on the page. Do not use braces or ~~ for anything else.
- "wishes" lists every gift asked for, in the letter's language, as the child means it.
- "mentions" lists people, animals and characters named in the letter.
- No emoji. Plain characters only."""


def child_profile(rng, languages):
    lang = rng.choices(list(languages), weights=list(languages.values()))[0]
    age = rng.randint(4, 12)
    if age <= 5:
        length = "very short"
    elif age <= 7:
        length = rng.choice(["very short", "short", "short", "medium"])
    else:
        length = rng.choice(["short", "medium", "medium", "long"])
    lo, hi = LENGTH_WORDS[length]
    wishes = rng.choice([1, 2, 3, 3, 4, 5, 8])
    if age <= 5:
        wishes = min(wishes, 4)
    return {
        "language": lang,
        "age": age,
        "personality": rng.choice(PERSONALITIES),
        "topic": rng.choice(TOPICS),
        "family": rng.choice(FAMILIES),
        "layout": rng.choice(LAYOUTS),
        "wishes": wishes,
        "wish_style": rng.choice(WISH_STYLES),
        "quirks": rng.sample(QUIRKS, rng.choice([0, 1, 1, 2])),
        "extras": rng.sample(EXTRAS, rng.choice([0, 1, 1, 2])),
        # younger children misspell more and write shorter letters
        "spelling_errors": max(0, int(rng.gauss(6 - age / 2, 1.5))),
        "crossed_out": rng.choice([0, 0, 1, 1, 2]),
        "length": length,
        "target_words": rng.randint(lo, hi),
    }


# languages written without spaces get a character count instead of a word count
CHARS_PER_WORD = {"zh": 1.7, "ja": 2.0}


def user_prompt(p):
    a = "an" if p["age"] in (8, 11, 18) else "a"
    parts = [
        f"Write a letter to Santa in {LANGUAGE_NAMES.get(p['language'], p['language'])} "
        f"by {a} {p['age']}-year-old who is {p['personality']} and {p['family']}.",
        f"It mentions {p['topic']} and asks for {p['wishes']} gift(s): {p['wish_style']}.",
        f"Layout: {p['layout']}.",
    ]
    if p["quirks"]:
        parts.append(f"The child {' and '.join(p['quirks'])}.")
    if p["extras"]:
        parts.append(f"The letter {' and '.join(p['extras'])}".rstrip(".") + ".")
    if p["language"] in CHARS_PER_WORD:
        size = f"about {round(p['target_words'] * CHARS_PER_WORD[p['language']])} characters"
    else:
        size = f"about {p['target_words']} words"
    parts.append(
        f"Length: {size} in total, greeting and sign-off included; "
        f"stay within 20% of that. {a.capitalize()} {p['age']}-year-old writes "
        + ("very simply, in short sentences." if p["age"] <= 6 else "in their own, uneven way.")
    )
    parts.append(
        f"Include about {p['spelling_errors']} age-typical misspelling(s) "
        f"and {p['crossed_out']} crossed-out word(s)."
    )
    return " ".join(parts)


MARKUP = re.compile(r"~~[^~\n]+~~|\{[^{}|\n]*\|[^{}\n]*\}")


def validate(obj):
    """Return a list of problems with a generated record (empty when it is usable)."""
    problems = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    text = obj.get("text")
    if not isinstance(text, str) or len(text.strip()) < 10:
        problems.append("text missing or too short")
        return problems
    rest = MARKUP.sub("", text)
    if "~~" in rest:
        problems.append("unbalanced ~~ markup")
    if "{" in rest or "}" in rest or "|" in rest:
        problems.append("stray braces or | outside {written|intended}")
    child = obj.get("child")
    if not isinstance(child, dict) or not isinstance(child.get("age"), int):
        problems.append("child.age missing")
    if not isinstance(obj.get("wishes"), list):
        problems.append("wishes is not a list")
    return problems


def chat(base_url, model, messages, temperature, api_key, timeout=300):
    body = {"model": model, "messages": messages, "temperature": temperature,
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse_reply(content):
    # tolerate code fences and reasoning text around the object
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(content[start:end + 1])


def parse_languages(spec):
    out = {}
    for part in spec.split(","):
        code, _, w = part.partition(":")
        out[code.strip()] = float(w or 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, help="letters to generate")
    ap.add_argument("--out", required=True, help="JSONL file to append to")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="default: local Ollama")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    ap.add_argument("--languages", default="en:0.8,da:0.05,de:0.05,es:0.05,zh:0.05",
                    help="code:weight,... (see LANGUAGE_NAMES)")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    languages = parse_languages(a.languages)
    done = set()                              # resume: indexes already in the file
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            done = {json.loads(line)["generation"]["index"] for line in fh if line.strip()}

    failed = 0
    with open(a.out, "a", encoding="utf-8") as out:
        for i in range(a.n):
            if i in done:
                continue
            p = child_profile(random.Random(f"{a.seed}:{i}"), languages)
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(p)}]
            for attempt in range(a.retries):
                try:
                    obj = parse_reply(chat(a.base_url, a.model, messages, a.temperature, a.api_key))
                    problems = validate(obj)
                except Exception as e:
                    problems = [f"{type(e).__name__}: {e}"]
                if not problems:
                    break
                print(f"letter {i} attempt {attempt + 1}: {'; '.join(problems)}", file=sys.stderr)
            else:
                failed += 1
                continue
            record = {"id": f"{p['language']}-{i:06d}", "language": p["language"], **obj,
                      "generation": {"index": i, "model": a.model, "profile": p}}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{i + 1}/{a.n} {record['id']}", file=sys.stderr)
    print(f"done; {failed} letter(s) failed validation after {a.retries} attempts", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
