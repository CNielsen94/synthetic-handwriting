"""Generate letter records with an LLM behind any OpenAI-compatible endpoint
(Ollama, vLLM, LM Studio, llama.cpp server, or a hosted API).

    python -m santa_letters.generate --n 100 --out letters.jsonl --model qwen3:4b-instruct
    python -m santa_letters.profiles --n 100 --out profiles.jsonl      # or compile profiles first
    python -m santa_letters.generate --profiles profiles.jsonl --out letters.jsonl --model ...
    python -m santa_letters.batch letters.jsonl out/run1

Standard library only. Each letter is written from a child profile
(santa_letters.profiles) that fixes the name, family, pet and the exact wish
list, so the LLM only supplies the voice and cannot collapse onto the same
names and gifts. The profile is the ground truth for those fields. Replies are
validated and retried; records that keep failing are skipped and counted.
Appends to --out, so it can be resumed.
"""
import argparse
import json
import os
import re
import sys
import urllib.request

from .markup import parse
from .profiles import parse_languages, profile_for

LANGUAGE_NAMES = {
    "en": "English", "da": "Danish", "de": "German", "fr": "French", "es": "Spanish",
    "sv": "Swedish", "nl": "Dutch", "pl": "Polish", "ru": "Russian", "el": "Greek",
    "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "he": "Hebrew", "hi": "Hindi", "th": "Thai", "vi": "Vietnamese",
}

SYSTEM = """You write realistic letters to Santa Claus as children write them.
Answer with ONE JSON object and nothing else:
{"text": str, "wishes_written": [str], "mentions": [str]}
- "text" is the letter exactly as the child writes it, with real line breaks (\\n).
- Mark a crossed-out word as ~~word~~ (the child wrote it, then scribbled it out).
- Mark a misspelling as {written|intended}, e.g. {raindeer|reindeer}. Only the
  written form appears on the page. Do not use braces or ~~ for anything else.
- "wishes_written" lists each requested gift as the child phrased it in the letter,
  one entry per gift, in the order they appear.
- "mentions" lists people, animals and characters named in the letter.
- Use exactly the facts given (name, family, pet, gifts). Do not add other gifts.
- No emoji. Plain characters only."""

# languages written without spaces get a character count instead of a word count
CHARS_PER_WORD = {"zh": 1.7, "ja": 2.0, "th": 5.0}


def describe_sibling(s):
    word = {"m": "brother", "f": "sister"}[s["gender"]]
    if s["relation"] == "baby":
        return f"a baby {word} {s['name']}"
    if s["relation"] == "twin":
        return f"a twin {word} {s['name']}"
    return f"an {s['relation']} {word} {s['name']} ({s['age']})" if s["relation"] == "older" \
        else f"a {s['relation']} {word} {s['name']} ({s['age']})"


def user_prompt(p):
    a = "an" if p["age"] in (8, 11, 18) else "a"
    child = {"m": "boy", "f": "girl"}[p["gender"]]
    parts = [
        f"Write a letter to Santa in {LANGUAGE_NAMES.get(p['language'], p['language'])} "
        f"by {p['name']}, {a} {p['age']}-year-old {child} who is {p['personality']} and {p['home']}.",
    ]
    if p["siblings"]:
        parts.append(f"Siblings: {', '.join(describe_sibling(s) for s in p['siblings'])}.")
    else:
        parts.append("No siblings.")
    if p["pet"]:
        parts.append(f"Has a {p['pet']['species']} called {p['pet']['name']}.")
    parts.append("Mention family or pet only if it fits the letter.")
    wishes = "; ".join(w["label"] + (f" (asks for it by brand: {w['brand']})" if w.get("brand") else "")
                       for w in p["wishes"])
    parts.append(f"The letter mentions {p['topic']}. It asks for exactly these {len(p['wishes'])} "
                 f"gift(s), phrased the way this child would: {wishes}.")
    parts.append(f"Layout: {p['layout']}. The child signs with their name.")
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


def validate(obj, profile=None):
    """Return a list of problems with a generated reply (empty when it is usable)."""
    problems = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    text = obj.get("text")
    if not isinstance(text, str) or len(text.strip()) < 10:
        return ["text missing or too short"]
    rest = MARKUP.sub("", text)
    if "~~" in rest:
        problems.append("unbalanced ~~ markup")
    if "{" in rest or "}" in rest or "|" in rest:
        problems.append("stray braces or | outside {written|intended}")
    if not isinstance(obj.get("wishes_written"), list):
        problems.append("wishes_written is not a list")
    elif profile and len(obj["wishes_written"]) != len(profile["wishes"]):
        problems.append(f"{len(obj['wishes_written'])} wishes written, {len(profile['wishes'])} asked for")
    if profile and profile["name"].casefold() not in parse(text).transcription.casefold():
        problems.append(f"name {profile['name']} not in the letter")
    return problems


def make_record(i, profile, obj, model):
    """The profile supplies the ground truth for child and wishes; the LLM the text."""
    return {
        "id": f"{profile['language']}-{i:06d}",
        "language": profile["language"],
        "text": obj["text"],
        "child": {"name": profile["name"], "age": profile["age"], "gender": profile["gender"]},
        "wishes": [w["label"] for w in profile["wishes"]],
        "wishes_written": obj["wishes_written"],
        "mentions": obj.get("mentions", []),
        "generation": {"index": i, "model": model, "profile": profile},
    }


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


def load_profiles(path):
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {r.pop("index"): r for r in rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, help="letters to generate (default: all profiles in --profiles)")
    ap.add_argument("--profiles", help="profiles JSONL from santa_letters.profiles; otherwise drawn on the fly")
    ap.add_argument("--out", required=True, help="JSONL file to append to")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="default: local Ollama")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    ap.add_argument("--languages", default="en:0.8,da:0.05,de:0.05,es:0.05,zh:0.05",
                    help="code:weight,... (see LANGUAGE_NAMES); ignored with --profiles")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--seed", default="0")
    a = ap.parse_args(argv)

    if a.profiles:
        profiles = load_profiles(a.profiles)
        indexes = sorted(profiles)[:a.n] if a.n else sorted(profiles)
    else:
        if not a.n:
            ap.error("--n is required without --profiles")
        languages = parse_languages(a.languages)
        profiles, indexes = None, list(range(a.n))

    done = set()                              # resume: indexes already in the file
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            done = {json.loads(line)["generation"]["index"] for line in fh if line.strip()}

    failed = 0
    with open(a.out, "a", encoding="utf-8") as out:
        for i in indexes:
            if i in done:
                continue
            p = profiles[i] if profiles else profile_for(a.seed, i, languages)
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(p)}]
            for attempt in range(a.retries):
                try:
                    obj = parse_reply(chat(a.base_url, a.model, messages, a.temperature, a.api_key))
                    problems = validate(obj, p)
                except Exception as e:
                    obj, problems = None, [f"{type(e).__name__}: {e}"]
                if not problems:
                    break
                print(f"letter {i} attempt {attempt + 1}: {'; '.join(problems)}", file=sys.stderr)
            else:
                failed += 1
                continue
            record = make_record(i, p, obj, a.model)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{record['id']} ok", file=sys.stderr)
    print(f"done; {failed} letter(s) failed validation after {a.retries} attempts", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
