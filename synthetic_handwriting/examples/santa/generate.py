"""Generate letter records with an LLM behind any OpenAI-compatible endpoint
(Ollama, vLLM, LM Studio, llama.cpp server, or a hosted API).

    python -m synthetic_handwriting.examples.santa.generate --n 100 --out letters.jsonl --model qwen3:4b-instruct
    python -m synthetic_handwriting.examples.santa.profiles --n 100 --out profiles.jsonl      # or compile profiles first
    python -m synthetic_handwriting.examples.santa.generate --profiles profiles.jsonl --out letters.jsonl --model ...
    python -m synthetic_handwriting.batch letters.jsonl out/run1

Standard library only. Each letter is written from a writer profile
(synthetic_handwriting.profiles) that fixes the name, family, pet and the exact wish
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
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
import urllib.request

from synthetic_handwriting.fonts import char_script
from synthetic_handwriting.markup import parse
from .profiles import parse_languages, profile_for, strip_vowel_marks

# script the letter must be written in; Latin-script languages are checked as "latin"
LANGUAGE_SCRIPT = {"ru": {"cyrillic"}, "el": {"greek"}, "zh": {"han"}, "ja": {"han", "kana"},
                   "ko": {"hangul"}, "ar": {"arabic"}, "he": {"hebrew"}, "hi": {"devanagari"},
                   "th": {"thai"}}
MIN_SCRIPT_SHARE = 0.7      # brand names and the odd English word are fine; half a letter in English is not

LANGUAGE_NAMES = {
    "en": "English", "da": "Danish", "de": "German", "fr": "French", "es": "Spanish",
    "sv": "Swedish", "nl": "Dutch", "pl": "Polish", "ru": "Russian", "el": "Greek",
    "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "he": "Hebrew", "hi": "Hindi", "th": "Thai", "vi": "Vietnamese",
}

RULES = """- "text" is the letter exactly as the child writes it, with real line breaks (\\n).
- Mark a crossed-out word as ~~word~~ (the child wrote it, then scribbled it out).
- Mark a misspelling as {written|intended}, e.g. {raindeer|reindeer}. Only the
  written form appears on the page. Do not use braces or ~~ for anything else.
- "wishes_written" lists each requested gift as the child phrased it in the letter,
  one entry per gift, in the order they appear.
- "mentions" lists people, animals and characters named in the letter.
- Use exactly the facts given (name, family, pet, gifts). Do not add other gifts.
- No emoji. Plain characters only."""

SYSTEM = f"""You write realistic letters to Santa Claus as children write them.
Answer with ONE JSON object and nothing else:
{{"text": str, "wishes_written": [str], "mentions": [str]}}
{RULES}"""

SYSTEM_MULTI = f"""You write realistic letters to Santa Claus as children write them.
You get several numbered requests, each for a different child. Write each letter
on its own, following only its own request; the children do not know each other.
Answer with ONE JSON object and nothing else:
{{"letters": [{{"request": int, "text": str, "wishes_written": [str], "mentions": [str]}}, ...]}}
with exactly one entry per request, "request" being its number. For each letter:
{RULES}"""


def multi_prompt(prompts):
    return "\n\n".join(f"Request {n}:\n{p}" for n, p in enumerate(prompts, 1))


def split_multi(obj, count):
    """{request number (1-based): letter object} from a multi-letter reply."""
    letters = obj.get("letters") if isinstance(obj, dict) else None
    if not isinstance(letters, list):
        raise ValueError("no letters list in reply")
    out = {}
    for pos, item in enumerate(letters, 1):
        if isinstance(item, dict):
            n = item.get("request", pos)
            if isinstance(n, int) and 1 <= n <= count and n not in out:
                out[n] = item
    return out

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
    if profile and strip_vowel_marks(profile["name"]).casefold() \
            not in strip_vowel_marks(parse(text).transcription).casefold():
        problems.append(f"name {profile['name']} not in the letter")
    if profile:
        want = LANGUAGE_SCRIPT.get(profile["language"], {"latin"})
        visible = parse(text).transcription
        # brands the child was told to ask for ("Playmobil") stay in their own script
        for w in profile["wishes"]:
            if w.get("brand"):
                visible = re.sub(re.escape(w["brand"]), "", visible, flags=re.IGNORECASE)
        letters = [s for s in (char_script(c) for c in visible) if s]
        share = sum(s in want for s in letters) / max(1, len(letters))
        if share < MIN_SCRIPT_SHARE:
            problems.append(f"only {share:.0%} of the letter is in the {profile['language']} script")
    return problems


def plain(text):
    """Markup reduced to what is on the page: {written|intended} -> written, ~~x~~ -> ''."""
    return re.sub(r"\s+", " ", re.sub(r"~~[^~\n]+~~", "", re.sub(r"\{([^{}|\n]*)\|[^{}\n]*\}", r"\1", text))).strip()


def make_record(i, profile, obj, model):
    """The profile supplies the ground truth for writer and wishes; the LLM the text."""
    return {
        "id": f"{profile['language']}-{i:06d}",
        "language": profile["language"],
        "text": obj["text"],
        "writer": {"name": profile["name"], "age": profile["age"], "gender": profile["gender"]},
        "wishes": [w["label"] for w in profile["wishes"]],
        "profile": "young_child" if profile["age"] < 8 else "child",
        # models sometimes copy the misspelling markup into this list; keep what is written
        "wishes_written": [plain(w) if isinstance(w, str) else w for w in obj["wishes_written"]],
        "mentions": obj.get("mentions", []),
        "generation": {"index": i, "model": model, "profile": profile},
    }


class DailyLimit(Exception):
    """The endpoint's daily quota is used up (e.g. OpenRouter free models: 50/day)."""


class Client:
    """Chat-completions client that paces requests (--rpm), waits out 429s using
    the endpoint's rate-limit headers, and drops JSON mode for models that
    reject it (the system prompt still asks for JSON, and replies are parsed leniently)."""

    MAX_WAIT = 600          # a reset further away than this means a daily cap: stop, resume later

    def __init__(self, base_url, model, api_key, temperature, rpm=None, timeout=300, sleep=time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.temperature = model, api_key, temperature
        self.interval = 60.0 / rpm if rpm else 0.0
        self.timeout, self.sleep = timeout, sleep
        self.json_mode = True
        self.last = 0.0
        self.lock = threading.Lock()

    def _post(self, messages):
        body = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
            "X-Title": "synthetic-handwriting"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            content = json.loads(r.read())["choices"][0]["message"].get("content")
        if not content:          # reasoning models sometimes spend the whole budget thinking
            raise ValueError("empty reply")
        return content

    def _wait_for(self, err):
        h = err.headers
        if h.get("Retry-After"):
            return float(h["Retry-After"])
        if h.get("X-RateLimit-Reset"):              # epoch milliseconds (OpenRouter)
            return max(0.0, float(h["X-RateLimit-Reset"]) / 1000 - time.time())
        return 30.0

    def _pace(self):
        """Reserve the next request slot; shared by all worker threads."""
        with self.lock:
            slot = max(time.time(), self.last + self.interval)
            self.last = slot
        if slot > time.time():
            self.sleep(slot - time.time())

    def chat(self, messages):
        for _ in range(20):
            self._pace()
            try:
                return self._post(messages)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code == 429:
                    wait = self._wait_for(e)
                    if wait > self.MAX_WAIT:
                        raise DailyLimit(f"rate limit resets in {wait / 3600:.1f} h: {detail}")
                    # no rate-limit headers usually means the upstream provider is busy, not our quota
                    print(f"  429, waiting {wait:.0f}s: {detail[:160]}", file=sys.stderr)
                    self.sleep(wait + 1)
                elif e.code == 400 and self.json_mode and ("response_format" in detail or "json" in detail.lower()):
                    print("  model rejects JSON mode; continuing without it", file=sys.stderr)
                    self.json_mode = False
                else:
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        raise RuntimeError("still rate limited after 20 waits")


def chat(base_url, model, messages, temperature, api_key, timeout=300):
    return Client(base_url, model, api_key, temperature, timeout=timeout).chat(messages)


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
    ap.add_argument("--profiles", help="profiles JSONL from synthetic_handwriting.profiles; otherwise drawn on the fly")
    ap.add_argument("--out", required=True, help="JSONL file to append to")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="default: local Ollama")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "none"),
                    help="default: $OPENROUTER_API_KEY or $OPENAI_API_KEY")
    ap.add_argument("--rpm", type=float, help="max requests per minute (OpenRouter free models allow 20)")
    ap.add_argument("--per-request", type=int, default=1,
                    help="letters asked for in one request (each still validated on its own; failures retried)")
    ap.add_argument("--workers", type=int, default=1,
                    help="letters in flight at once; slow reasoning models need several to use the --rpm budget")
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

    client = Client(a.base_url, a.model, a.api_key, a.temperature, rpm=a.rpm)
    todo = [i for i in indexes if i not in done]
    write_lock, stop = threading.Lock(), threading.Event()
    counts = {"ok": 0, "failed": 0, "requests": 0}

    def ask(group):
        """One request for the letters in group; returns {index: (obj, problems)}."""
        ps = {i: (profiles[i] if profiles else profile_for(a.seed, i, languages)) for i in group}
        if len(group) == 1:
            i = group[0]
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(ps[i])}]
            try:
                obj = parse_reply(client.chat(messages))
                return {i: (obj, validate(obj, ps[i]))}
            except DailyLimit:
                raise
            except Exception as e:
                return {i: (None, [f"{type(e).__name__}: {e}"])}
        messages = [{"role": "system", "content": SYSTEM_MULTI},
                    {"role": "user", "content": multi_prompt([user_prompt(ps[i]) for i in group])}]
        try:
            letters = split_multi(parse_reply(client.chat(messages)), len(group))
        except DailyLimit:
            raise
        except Exception as e:
            return {i: (None, [f"{type(e).__name__}: {e}"]) for i in group}
        out = {}
        for n, i in enumerate(group, 1):
            obj = letters.get(n)
            out[i] = (obj, validate(obj, ps[i]) if obj else ["missing from the reply"])
        return out

    def write_group(group, out):
        left = list(group)
        for attempt in range(a.retries):
            if stop.is_set() or not left:
                break
            try:
                results = ask(left)
            except DailyLimit as e:
                if not stop.is_set():
                    print(f"stopping: {e}\nrerun the same command later to continue", file=sys.stderr)
                stop.set()
                return
            with write_lock:
                counts["requests"] += 1
            for i, (obj, problems) in results.items():
                if problems:
                    print(f"letter {i} attempt {attempt + 1}: {'; '.join(problems)}"[:300], file=sys.stderr)
                    continue
                p = profiles[i] if profiles else profile_for(a.seed, i, languages)
                record = make_record(i, p, obj, a.model)
                with write_lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    counts["ok"] += 1
                    print(f"{record['id']} ok ({counts['ok']}/{len(todo)})", file=sys.stderr)
                left.remove(i)
        if left and not stop.is_set():
            with write_lock:
                counts["failed"] += len(left)

    groups = [todo[k:k + a.per_request] for k in range(0, len(todo), a.per_request)]
    with open(a.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(lambda g: write_group(g, out), groups))
    print(f"{counts['requests']} requests for {counts['ok']} letters", file=sys.stderr)
    if stop.is_set():
        return 2
    print(f"done; {counts['failed']} letter(s) failed validation after {a.retries} attempts", file=sys.stderr)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
