"""Render a JSONL file of letters into images plus ground-truth labels.

    python -m synthetic_handwriting.batch letters.jsonl out/ [--variants 3] [--workers 8] [--seed 0]

Input, one JSON object per line:
    {"id": "dk-0001",            optional; defaults to the line number
     "text": "Dear Grandma, ...",   required; markup as in synthetic_handwriting.markup
     "language": "en",            optional, copied to the label
     ...anything else...}         copied to the label under "labels"

Output:
    out/images/<id>_<variant>.jpg
    out/labels/<id>_<variant>.json
    out/manifest.jsonl            one row per render, including failures

Renders are deterministic in (seed, id, variant), and existing outputs are
skipped, so an interrupted run can be restarted with the same command.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from multiprocessing import Pool

from .fonts import UnsupportedText
from .markup import parse
from .profiles import load_profiles, parse_mix, parse_settings, plan_page, profile_specs
from .lines import crop_flat, crop_photo
from .render import render_letter
from .settings import SettingsError, parse_spec
from .writing import LayoutOverflow

RESERVED = {"id", "text", "language", "profile", "settings"}


def safe_id(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))[:80]


def render_one(job):
    record, variant, out_dir, font_dir, base_seed, overwrite, lines_dir, clutter, plan_args = job
    rid = safe_id(record["id"])
    stem = f"{rid}_{variant}"
    image_rel, label_rel = f"images/{stem}.jpg", f"labels/{stem}.json"
    row = {"id": record["id"], "variant": variant, "image": image_rel, "label": label_rel}
    sidecar = os.path.join(lines_dir, f"{stem}.jsonl") if lines_dir else None
    done = os.path.exists(os.path.join(out_dir, label_rel)) and (sidecar is None or os.path.exists(sidecar))
    if not overwrite and done:
        return {**row, "status": "skipped"}
    seed = f"{base_seed}:{record['id']}:{variant}"
    try:
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("record has no text")
        letter = parse(text)
        # record-level profile/settings are data, so their errors stay per-row (caught below)
        plan = plan_page(seed, plan_args["profiles"], plan_args["profile"], plan_args["mix"], record,
                         plan_args["overrides"], plan_args["variation"])
        # the merged specs are plain spec dicts, which render_letter's settings accepts as they are
        rendered = render_letter(letter, font_dir, random.Random(seed), keep_page=bool(lines_dir), clutter=clutter,
                                 settings=plan["specs"], variation=plan["variation"], profiles=plan_args["profiles"])
        image, meta = rendered[0], rendered[1]
        meta["profile"]["name"] = plan["profile"]
        meta["profile"]["entry"] = plan["entry"]
    except (SettingsError, UnsupportedText, LayoutOverflow, ValueError) as e:
        return {**row, "image": None, "label": None, "status": "error", "error": str(e)}
    image.save(os.path.join(out_dir, image_rel), quality=95)
    label = {
        "id": record["id"], "variant": variant, "image": image_rel,
        "language": record.get("language"),
        "transcription": letter.transcription,
        "transcription_with_deletions": letter.transcription_with_deletions,
        "intended_text": letter.intended_text,
        "spelling_errors": letter.spelling_errors,
        "labels": {k: v for k, v in record.items() if k not in RESERVED},
        "render": {"seed": seed, "image_size": list(image.size), **meta},
    }
    tmp = os.path.join(out_dir, label_rel + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(label, fh, ensure_ascii=False, indent=1)
    if lines_dir:
        page = rendered[2]
        line_rows = []
        for k, line in enumerate(meta["lines"]):
            if not line["text"]:
                continue        # only crossed-out words: a scribble with no text to learn
            flat = os.path.join(lines_dir, f"{stem}_{k}_flat.png")
            photo = os.path.join(lines_dir, f"{stem}_{k}_photo.png")
            crop_flat(page, line["page_box"]).save(flat)
            crop_photo(image, line["photo_quad"]).save(photo)
            line_rows.append({"id": record["id"], "variant": variant, "line": k, "text": line["text"],
                              "text_with_deletions": line["text_with_deletions"], "flat": flat, "photo": photo, "language": record.get("language"),
                              "hand": meta["hand"], "profile": meta["profile"]["name"]})
        # this item's own index, written before the label so a finished item always has it
        with open(sidecar + ".tmp", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in line_rows)
        os.replace(sidecar + ".tmp", sidecar)
    os.replace(tmp, os.path.join(out_dir, label_rel))   # label last: its presence marks the render done
    return {**row, "status": "ok"}


def read_records(path):
    records = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            rec.setdefault("id", f"letter_{n:06d}")
            records.append(rec)
    ids = [r["id"] for r in records]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise SystemExit(f"duplicate ids in {path}: {sorted(dupes)[:5]}")
    return records


def run(input_path, out_dir, font_dir="fonts", variants=1, workers=None, seed=0, overwrite=False, lines_dir=None,
        clutter=False, profile=None, mix=None, variation=None, random_share=None, profiles_dirs=(), overrides=None):
    if profile is not None and mix is not None:
        raise SettingsError("--profile and --mix cannot be used together")
    if random_share is not None and mix is None:
        raise SettingsError("--random-share applies only with --mix")
    profiles = load_profiles(profiles_dirs)
    parsed_mix = parse_mix(mix, profiles) if mix is not None else None
    if parsed_mix is not None and random_share is not None:
        if isinstance(random_share, bool) or not isinstance(random_share, (int, float)) or not 0 <= random_share <= 1:
            raise SettingsError(f"--random-share must be from 0 to 1, got {random_share!r}")
        parsed_mix["random_share"] = random_share
    if variation is not None and (isinstance(variation, bool) or not isinstance(variation, (int, float)) or variation < 0):
        raise SettingsError(f"--variation must be a number of at least 0, got {variation!r}")
    for key, value in (overrides or {}).items():
        parse_spec(key, value)      # a bad --set name or value fails once, here, not once per page
    named = [profile] if profile is not None else [e["profile"] for e in parsed_mix["entries"]] if parsed_mix else []
    for name in named:
        profile_specs(name, profiles)       # a broken profile file fails here, before any page renders
    plan_args = {"profiles": profiles, "profile": profile, "mix": parsed_mix, "variation": variation,
                 "overrides": overrides}
    records = read_records(input_path)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    if lines_dir:
        os.makedirs(lines_dir, exist_ok=True)
    jobs = [(r, k, out_dir, font_dir, seed, overwrite, lines_dir, clutter, plan_args) for r in records for k in range(variants)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    counts = {"ok": 0, "skipped": 0, "error": 0}
    t0 = time.time()
    with Pool(workers) as pool, open(os.path.join(out_dir, "manifest.jsonl"), "a", encoding="utf-8") as man:
        for i, row in enumerate(pool.imap_unordered(render_one, jobs), 1):
            counts[row["status"]] += 1
            if row["status"] != "skipped":
                man.write(json.dumps(row, ensure_ascii=False) + "\n")
                man.flush()
            if row["status"] == "error":
                print(f"error {row['id']}#{row['variant']}: {row['error']}", file=sys.stderr)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {counts}, {time.time() - t0:.0f}s", file=sys.stderr)
    if lines_dir:
        rebuild_lines_index(lines_dir)
    return counts


def rebuild_lines_index(lines_dir):
    """lines.jsonl from every item's own index, so a lost or partial index is
    always restored by the next run."""
    names = sorted(f for f in os.listdir(lines_dir) if f.endswith(".jsonl") and f != "lines.jsonl")
    tmp = os.path.join(lines_dir, "lines.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        for name in names:
            with open(os.path.join(lines_dir, name), encoding="utf-8") as fh:
                out.write(fh.read())
    os.replace(tmp, os.path.join(lines_dir, "lines.jsonl"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("out_dir")
    ap.add_argument("--fonts", default="fonts")
    ap.add_argument("--variants", type=int, default=1, help="renders per letter")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--clutter", action="store_true", help="put pencils, pens, a mug... on the table around the sheet")
    ap.add_argument("--lines", help="also export every line as a flat and a photo crop, with lines.jsonl, here")
    ap.add_argument("--profile", help="render every page with this writer profile")
    ap.add_argument("--mix", help="a mix of profiles: a JSON file, or inline like 'a:30,b:70' (not with --profile)")
    ap.add_argument("--variation", type=float, help="how far each page strays from its profile")
    ap.add_argument("--random-share", type=float, help="share of pages drawn with no profile (with --mix)")
    ap.add_argument("--profiles-dir", action="append", default=[], help="extra folder of profile files (repeatable)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="fix a setting for every page (repeatable)")
    a = ap.parse_args(argv)
    try:
        counts = run(a.input, a.out_dir, a.fonts, a.variants, a.workers, a.seed, a.overwrite, a.lines, a.clutter,
                     a.profile, a.mix, a.variation, a.random_share, a.profiles_dir, parse_settings(a.set))
    except SettingsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
