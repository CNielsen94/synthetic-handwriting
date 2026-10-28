"""How hard is the dataset? Run a reader (a vision LLM or Tesseract) over a
stratified sample of rendered letters and score it against the ground truth.

    python -m synthetic_handwriting.examples.santa.evaluate sample --render out/run1/render --n 150 --out eval/sample.jsonl
    python -m synthetic_handwriting.examples.santa.evaluate run --sample eval/sample.jsonl --out eval/vlm.jsonl \
        --reader vlm --model nvidia/nemotron-3.5-super-vl:free --base-url https://openrouter.ai/api/v1 --rpm 15 --workers 10
    python -m synthetic_handwriting.examples.santa.evaluate run --sample eval/sample.jsonl --out eval/tess.jsonl --reader tesseract
    python -m synthetic_handwriting.examples.santa.evaluate report --predictions eval/vlm.jsonl --sample eval/sample.jsonl > eval/report_vlm.md

Scores per letter:
    cer / wer      character / word error rate of the transcription against the
                   text visible on the page (crossed-out words excluded)
    name_ok        the signed name was read correctly
    wish_recall    share of the wishes (as the child wrote them) found among the
                   reader's wishes, fuzzy-matched
The report breaks these down by language, pen, messiness, paper, camera and font.
"""
import argparse
import base64
import difflib
import io
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

from .generate import Client, DailyLimit, parse_reply
from .profiles import strip_vowel_marks

READ_PROMPT = """This photo shows a child's handwritten letter to Santa.
1. Transcribe exactly what is written, line by line, keeping the child's own
   spelling and punctuation. Leave out words that are scribbled or crossed out.
2. Give the child's name as signed in the letter.
3. List each gift the child asks for, as written in the letter.
Answer with ONE JSON object and nothing else:
{"transcription": str, "name": str, "wishes": [str]}"""


# ---------------------------------------------------------------- sample

def load_labels(render_dir):
    labels = []
    ldir = os.path.join(render_dir, "labels")
    for f in sorted(os.listdir(ldir)):
        if f.endswith(".json"):
            with open(os.path.join(ldir, f), encoding="utf-8") as fh:
                labels.append(json.load(fh))
    return labels


def stratified_sample(labels, n, seed=0, min_per_language=4):
    """At least min_per_language letters per language (if available), the rest
    proportional to the dataset, so rare scripts are represented."""
    rng = random.Random(seed)
    by_lang = {}
    for lab in labels:
        by_lang.setdefault(lab["language"], []).append(lab)
    for rows in by_lang.values():
        rng.shuffle(rows)
    picked = []
    for rows in by_lang.values():
        picked += rows[:min_per_language]
    rest = [lab for rows in by_lang.values() for lab in rows[min_per_language:]]
    rng.shuffle(rest)
    picked += rest[:max(0, n - len(picked))]
    return sorted(picked, key=lambda lab: (lab["id"], lab["variant"]))


# ---------------------------------------------------------------- readers

def clean_image(im):
    """Grey scale with stretched contrast: helps faint pencil and stained pages.
    (Cropping and straightening the page with simple brightness heuristics cut
    off text on pale backgrounds, so it is not done.)"""
    return ImageOps.autocontrast(im.convert("L"), cutoff=1).convert("RGB")


def image_data_url(path, max_side=1600, clean=False):
    im = Image.open(path)
    if clean:
        im = clean_image(im)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


CAREFUL_PROMPT = """This photo shows a child's handwritten letter to Santa, written in {language}.
1. Transcribe exactly what is written, line by line, in the original {language}
   script, keeping the child's own spelling and punctuation. Do not translate.
   Leave out words that are scribbled or crossed out. Do not guess: if you
   cannot read a word, write [?] in its place. Never invent text that is not there.
2. Give the child's name as signed in the letter ("" if you cannot read it).
3. List each gift the child asks for, as written in the letter.
Answer with ONE JSON object and nothing else:
{{"transcription": str, "name": str, "wishes": [str]}}"""


def read_vlm(client, image_path, max_side=1600, clean=False, language=None):
    """language set: use the careful prompt that names the language and forbids guessing."""
    from .generate import LANGUAGE_NAMES
    prompt = CAREFUL_PROMPT.format(language=LANGUAGE_NAMES.get(language, language)) if language else READ_PROMPT
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_data_url(image_path, max_side, clean)}},
    ]}]
    obj = parse_reply(client.chat(messages))
    return {"transcription": str(obj.get("transcription", "")), "name": str(obj.get("name", "")),
            "wishes": [str(w) for w in obj.get("wishes") or []]}


def read_tesseract(image_path, lang="eng"):
    out = subprocess.run(["tesseract", image_path, "-", "-l", lang], capture_output=True, text=True, check=True)
    text = out.stdout.strip()
    return {"transcription": text, "name": "", "wishes": []}


# ---------------------------------------------------------------- scoring

def norm(text):
    return re.sub(r"\s+", " ", strip_vowel_marks(text)).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def error_rate(truth, pred):
    return edit_distance(truth, pred) / max(1, len(truth))


def fuzzy_in(item, candidates, threshold=0.6):
    item = item.casefold()
    return any(difflib.SequenceMatcher(None, item, c.casefold()).ratio() >= threshold or item in c.casefold()
               for c in candidates)


def score(label, pred, reader="vlm"):
    """Scores for one letter. Ground truth comes from the render label: the visible
    transcription, the child's name and the wishes as the child wrote them.
    Tesseract only gives text, so its name score is "name appears in the text"
    and it has no wish score."""
    truth = norm(label["transcription"])
    got = norm(pred["transcription"])
    writer = label["labels"].get("writer") or label["labels"]["child"]   # "child" before the rename
    name = strip_vowel_marks(writer["name"]).casefold()
    wishes = label["labels"].get("wishes_written") or []
    pred_name = strip_vowel_marks(pred["name"]).casefold().strip()
    name_in_text = name in strip_vowel_marks(got).casefold()
    if reader == "tesseract":
        name_ok, recall = name_in_text, None
    else:
        name_ok = bool(pred_name) and (pred_name == name or name in pred_name)
        recall = (sum(fuzzy_in(w, pred["wishes"]) for w in wishes) / len(wishes)) if wishes else None
    return {
        "cer": min(1.0, error_rate(truth, got)),
        "wer": min(1.0, error_rate(truth.split(), got.split())),
        "name_ok": name_ok,
        "name_in_text": name_in_text,
        "wish_recall": recall,
    }


# ---------------------------------------------------------------- run

def run(sample_path, out_path, reader, render_dir, client=None, workers=1, max_side=1600, clean=False,
        careful=False):
    with open(sample_path, encoding="utf-8") as fh:
        sample = [json.loads(l) for l in fh if l.strip()]
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(l)["key"] for l in fh if l.strip()}
    lock, stop = threading.Lock(), threading.Event()

    def one(item, out):
        key = f"{item['id']}_{item['variant']}"
        if key in done or stop.is_set():
            return
        image = os.path.join(render_dir, item["image"])
        try:
            pred = read_vlm(client, image, max_side, clean, item["language"] if careful else None) \
                if reader == "vlm" else read_tesseract(image)
            error = None
        except DailyLimit as e:
            print(f"stopping: {e}", file=sys.stderr)
            stop.set()
            return
        except Exception as e:
            # a failed request says nothing about how hard the letter is: leave it for the next run
            print(f"{key} ERROR {type(e).__name__}: {e}"[:200], file=sys.stderr)
            return
        with lock:
            out.write(json.dumps({"key": key, "id": item["id"], "variant": item["variant"],
                                  "reader": reader, "pred": pred, "error": error}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{key} {'ERROR ' + error if error else 'ok'}", file=sys.stderr)

    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda it: one(it, out), sample))


# ---------------------------------------------------------------- report

def mess_bin(m):
    return "0.2-0.4" if m < 0.4 else "0.4-0.6" if m < 0.6 else "0.6-0.8" if m < 0.8 else "0.8-1.0"


FACETS = {
    "language": lambda r: r["language"],
    "pen": lambda r: r["pen"]["type"],
    "messiness": lambda r: mess_bin(r["writer"]["mess"]),
    "writing size": lambda r: f"{r['size_factor']:.2f}",
    "paper": lambda r: r["paper"]["kind"],
    "torn edge": lambda r: str(r["paper"]["torn_edge"]),
    "stains": lambda r: str(len(r["stains"])),
    "keystone": lambda r: "<0.05" if r["camera"]["keystone"] < 0.05 else ">=0.05",
    "jpeg quality": lambda r: "<70" if r["camera"]["jpeg_quality"] < 70 else ">=70",
    "phone shadow": lambda r: str(r["camera"]["phone_shadow"]),
    "background": lambda r: r["camera"]["background"],
    "font": lambda r: r["font"].rsplit(".", 1)[0],
}


def summarise(rows):
    cers = [s["cer"] for s in rows]
    recall = [s["wish_recall"] for s in rows if s["wish_recall"] is not None]
    return {  # wish_recall is NaN for Tesseract, which gives no wish list
        "n": len(rows),
        "cer_mean": statistics.mean(cers),
        "cer_median": statistics.median(cers),
        "wer_mean": statistics.mean(s["wer"] for s in rows),
        "name_ok": sum(s["name_ok"] for s in rows) / len(rows),
        "wish_recall": statistics.mean(recall) if recall else float("nan"),
        "unreadable": sum(s["cer"] > 0.5 for s in rows) / len(rows),
    }


def report(pred_path, render_dir):
    with open(pred_path, encoding="utf-8") as fh:
        preds = [json.loads(l) for l in fh if l.strip()]
    scored = []
    for p in preds:
        with open(os.path.join(render_dir, "labels", p["key"] + ".json"), encoding="utf-8") as fh:
            label = json.load(fh)
        s = score(label, p["pred"], p["reader"])
        s["render"], s["language"], s["key"], s["error"] = label["render"], label["language"], p["key"], p["error"]
        scored.append(s)
    reader = preds[0]["reader"] if preds else "?"
    lines = [f"# Difficulty report ({reader}, {len(scored)} letters)", ""]
    errors = sum(1 for s in scored if s["error"])
    if errors:
        lines += [f"{errors} letters got no reading (request errors); they count as unread below.", ""]
    o = summarise(scored)
    lines += ["| letters | CER mean | CER median | WER mean | name read | wish recall | unreadable (CER>0.5) |",
              "|---|---|---|---|---|---|---|",
              f"| {o['n']} | {o['cer_mean']:.2f} | {o['cer_median']:.2f} | {o['wer_mean']:.2f} | "
              f"{o['name_ok']:.0%} | {o['wish_recall']:.0%} | {o['unreadable']:.0%} |", ""]
    for facet, key in FACETS.items():
        groups = {}
        for s in scored:
            groups.setdefault(key({**s["render"], "language": s["language"]}), []).append(s)
        lines += [f"## By {facet}", "", "| value | n | CER mean | CER median | name read | wish recall | unreadable |",
                  "|---|---|---|---|---|---|---|"]
        for value, rows in sorted(groups.items(), key=lambda kv: -summarise(kv[1])["cer_mean"]):
            m = summarise(rows)
            lines.append(f"| {value} | {m['n']} | {m['cer_mean']:.2f} | {m['cer_median']:.2f} | "
                         f"{m['name_ok']:.0%} | {m['wish_recall']:.0%} | {m['unreadable']:.0%} |")
        lines.append("")
    worst = sorted(scored, key=lambda s: -s["cer"])[:10]
    lines += ["## Hardest letters", "", "| letter | CER | language | pen | messiness | size |", "|---|---|---|---|---|---|"]
    for s in worst:
        r = s["render"]
        lines.append(f"| {s['key']} | {s['cer']:.2f} | {s['language']} | {r['pen']['type']} | "
                     f"{r['writer']['mess']:.2f} | {r['size_factor']:.2f} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--render", required=True); s.add_argument("--n", type=int, default=150)
    s.add_argument("--out", required=True); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--languages", help="only these, comma-separated (e.g. en for Tesseract)")
    s = sub.add_parser("run")
    s.add_argument("--sample", required=True); s.add_argument("--out", required=True)
    s.add_argument("--render", help="render dir (default: the sample's)")
    s.add_argument("--reader", choices=["vlm", "tesseract"], required=True)
    s.add_argument("--model"); s.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    s.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "none"))
    s.add_argument("--rpm", type=float); s.add_argument("--workers", type=int, default=1)
    s.add_argument("--max-side", type=int, default=1600, help="image size sent to the model")
    s.add_argument("--clean", action="store_true", help="grey scale + contrast stretch first")
    s.add_argument("--careful", action="store_true",
                   help="prompt names the letter's language and asks for [?] instead of guesses")
    s = sub.add_parser("report")
    s.add_argument("--predictions", required=True)
    s.add_argument("--sample", required=True, help="the sample the predictions were made on (gives the render dir)")
    a = ap.parse_args(argv)

    if a.cmd == "sample":
        labels = load_labels(a.render)
        if a.languages:
            keep = set(a.languages.split(","))
            labels = [l for l in labels if l["language"] in keep]
        picked = stratified_sample(labels, a.n, a.seed)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            meta = {"render": os.path.abspath(a.render)}
            for lab in picked:
                fh.write(json.dumps({**meta, "id": lab["id"], "variant": lab["variant"], "image": lab["image"],
                                     "language": lab["language"]}, ensure_ascii=False) + "\n")
        print(f"{len(picked)} letters sampled to {a.out}")
    elif a.cmd == "run":
        with open(a.sample, encoding="utf-8") as fh:
            render = a.render or json.loads(fh.readline())["render"]
        client = Client(a.base_url, a.model, a.api_key, 0.0, rpm=a.rpm) if a.reader == "vlm" else None
        run(a.sample, a.out, a.reader, render, client, a.workers, a.max_side, a.clean, a.careful)
    elif a.cmd == "report":
        with open(a.sample, encoding="utf-8") as fh:
            render = json.loads(fh.readline())["render"]
        print(report(a.predictions, render))


if __name__ == "__main__":
    main()
