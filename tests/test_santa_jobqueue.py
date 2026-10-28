import json
import os

from synthetic_handwriting.examples.santa import jobqueue as queue, profiles


def write_reply(d, job, index, obj):
    with open(os.path.join(d, "replies", job + ".jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"index": index, "reply": obj}, ensure_ascii=False) + "\n")


def good_reply(p):
    return {"text": f"Dear Santa\nplease\n{p['name']}", "wishes_written": ["w"] * len(p["wishes"]), "mentions": []}


def test_prepare_pending_collect_cycle(tmp_path):
    prof = tmp_path / "profiles.jsonl"
    profiles.main(["--n", "3", "--out", str(prof), "--languages", "en:1"])
    d = str(tmp_path / "run")
    assert queue.prepare(str(prof), d, per_job=1) == 3
    ps = queue.load_profiles(os.path.join(d, "profiles.jsonl"))
    assert queue.pending(d) == ["job_0000", "job_0001", "job_0002"]

    write_reply(d, "job_0000", 0, good_reply(ps[0]))
    write_reply(d, "job_0001", 1, {**good_reply(ps[1]), "text": "Dear Santa, nobody signed this"})
    assert queue.pending(d) == ["job_0001", "job_0002"]
    job1 = json.load(open(os.path.join(d, "jobs", "job_0001.json")))
    assert "not in the letter" in job1["items"][0]["feedback"][0]     # retry sees why it failed

    out = str(tmp_path / "letters.jsonl")
    assert queue.collect(d, out) == {"added": 1, "collected": 1, "total": 3, "rejected": 1}
    # collecting again adds nothing twice; fixing the rejected reply adds it
    write_reply(d, "job_0001", 1, good_reply(ps[1]))
    assert queue.collect(d, out)["added"] == 1
    rows = [json.loads(l) for l in open(out)]
    assert sorted(r["generation"]["index"] for r in rows) == [0, 1]
    assert queue.pending(d) == ["job_0002"]


def test_agent_prompt_points_at_the_job_files(tmp_path, capsys):
    prof = tmp_path / "profiles.jsonl"
    profiles.main(["--n", "2", "--out", str(prof), "--languages", "en:1"])
    d = str(tmp_path / "run")
    queue.prepare(str(prof), d, per_job=2)
    queue.main(["agent-prompt", "--dir", d, "--job", "job_0000"])
    text = capsys.readouterr().out
    assert "jobs/job_0000.json" in text and "replies/job_0000.jsonl" in text and "system_prompt.txt" in text
