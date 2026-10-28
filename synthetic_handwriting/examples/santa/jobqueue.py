"""A file-based job queue for writing letters with Claude Code sub-agents
(no API key needed). Each job holds one or two letters, so a small model is
never asked for many different letters at once.

    python -m synthetic_handwriting.examples.santa.jobqueue prepare  --profiles profiles.jsonl --dir run1 [--per-job 1]
    python -m synthetic_handwriting.examples.santa.jobqueue pending  --dir run1            # jobs still to do, one per line
    python -m synthetic_handwriting.examples.santa.jobqueue agent-prompt --dir run1 --job job_0003
    python -m synthetic_handwriting.examples.santa.jobqueue collect  --dir run1 --out letters.jsonl

Layout of a run directory:
    system_prompt.txt          the generator's system prompt
    profiles.jsonl             copy of the profiles, for validation
    jobs/job_NNNN.json         {"job", "items": [{"index", "prompt", "feedback"?}]}
    replies/job_NNNN.jsonl     written by the sub-agent: {"index", "reply"} per line
    failures.jsonl             written by collect: why replies were rejected

The orchestrator (a Claude Code session) loops: `pending` -> dispatch one
sub-agent per job with the text from `agent-prompt`, a few at a time ->
`collect`. A job is done when every letter in it has a valid reply; a rejected
reply goes back into `pending` with the validation problems as feedback.
"""
import argparse
import json
import os
import shutil
import sys

from .generate import SYSTEM, load_profiles, make_record, user_prompt, validate

AGENT_PROMPT = """You are the text-generating LLM in a data pipeline. Do the work yourself; do not spawn sub-agents.

Read {system} (your instructions) and {job} (the letters to write).
For each item in the job's "items", answer its "prompt" exactly as the instructions say: ONE JSON object
with keys text, wishes_written, mentions, using exactly the facts in the prompt. If an item has "feedback",
your previous answer was rejected for those reasons: fix them.

Write your answers to {reply}, one line per item: {{"index": <item index>, "reply": <your JSON object>}}.
Write the file with a short python3 script using json.dump(..., ensure_ascii=False), not echo.
Then check it parses: python3 -c "import json; [json.loads(l) for l in open('{reply}')]; print('ok')"

Return only "ok" or the error. Do not return the letters."""


def paths(d):
    return {"system": os.path.join(d, "system_prompt.txt"), "profiles": os.path.join(d, "profiles.jsonl"),
            "jobs": os.path.join(d, "jobs"), "replies": os.path.join(d, "replies"),
            "failures": os.path.join(d, "failures.jsonl")}


def prepare(profiles_path, d, per_job=1):
    p = paths(d)
    os.makedirs(p["jobs"], exist_ok=True)
    os.makedirs(p["replies"], exist_ok=True)
    shutil.copyfile(profiles_path, p["profiles"])
    with open(p["system"], "w", encoding="utf-8") as fh:
        fh.write(SYSTEM)
    profiles = load_profiles(p["profiles"])
    indexes = sorted(profiles)
    n = 0
    for start in range(0, len(indexes), per_job):
        job = f"job_{n:04d}"
        items = [{"index": i, "prompt": user_prompt(profiles[i])} for i in indexes[start:start + per_job]]
        with open(os.path.join(p["jobs"], job + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"job": job, "items": items}, fh, ensure_ascii=False, indent=1)
        n += 1
    return n


def read_replies(d, job):
    path = os.path.join(paths(d)["replies"], job + ".jsonl")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    row = json.loads(line)
                    out[row["index"]] = row["reply"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    return out


def check_job(d, job, profiles):
    """{index: problems} for every item in the job; an empty list means a valid reply."""
    with open(os.path.join(paths(d)["jobs"], job + ".json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    replies = read_replies(d, job)
    result = {}
    for item in spec["items"]:
        i = item["index"]
        result[i] = validate(replies[i], profiles[i]) if i in replies else ["no reply"]
    return spec, replies, result


def jobs(d):
    return sorted(f[:-5] for f in os.listdir(paths(d)["jobs"]) if f.endswith(".json"))


def pending(d):
    """Jobs with at least one letter lacking a valid reply. Rejected replies get
    their problems written into the job as feedback for the next attempt."""
    profiles = load_profiles(paths(d)["profiles"])
    todo = []
    for job in jobs(d):
        spec, replies, result = check_job(d, job, profiles)
        if all(not probs for probs in result.values()):
            continue
        for item in spec["items"]:
            probs = result[item["index"]]
            if probs and probs != ["no reply"]:
                item["feedback"] = probs
        with open(os.path.join(paths(d)["jobs"], job + ".json"), "w", encoding="utf-8") as fh:
            json.dump(spec, fh, ensure_ascii=False, indent=1)
        todo.append(job)
    return todo


def collect(d, out_path, model="claude-haiku (sub-agent)"):
    """Append every valid, not yet collected letter to out_path; log rejections."""
    p = paths(d)
    profiles = load_profiles(p["profiles"])
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(l)["generation"]["index"] for l in fh if l.strip()}
    added, failed = 0, []
    with open(out_path, "a", encoding="utf-8") as out:
        for job in jobs(d):
            _, replies, result = check_job(d, job, profiles)
            for i, probs in result.items():
                if probs:
                    if probs != ["no reply"]:
                        failed.append({"job": job, "index": i, "problems": probs})
                elif i not in done:
                    out.write(json.dumps(make_record(i, profiles[i], replies[i], model), ensure_ascii=False) + "\n")
                    added += 1
    with open(p["failures"], "w", encoding="utf-8") as fh:
        for f in failed:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    total = len(profiles)
    return {"added": added, "collected": len(done) + added, "total": total, "rejected": len(failed)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--profiles", required=True); s.add_argument("--dir", required=True)
    s.add_argument("--per-job", type=int, default=1)
    s = sub.add_parser("pending"); s.add_argument("--dir", required=True)
    s = sub.add_parser("agent-prompt"); s.add_argument("--dir", required=True); s.add_argument("--job", required=True)
    s = sub.add_parser("collect"); s.add_argument("--dir", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(f"{prepare(a.profiles, a.dir, a.per_job)} jobs in {a.dir}/jobs")
    elif a.cmd == "pending":
        print("\n".join(pending(a.dir)))
    elif a.cmd == "agent-prompt":
        d = os.path.abspath(a.dir)
        p = paths(d)
        print(AGENT_PROMPT.format(system=p["system"], job=os.path.join(p["jobs"], a.job + ".json"),
                                  reply=os.path.join(p["replies"], a.job + ".jsonl")))
    elif a.cmd == "collect":
        print(json.dumps(collect(a.dir, a.out)))


if __name__ == "__main__":
    sys.exit(main())
