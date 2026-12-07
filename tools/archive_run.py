"""Archive a downloaded eval notebook's data for later RFT/DPO, so no run has to be repeated for its conversations.

Copies rows.jsonl (outcomes), calls.jsonl.gz (every model request and response: full messages, tools, sampling params,
tool calls and reasoning, tagged with task, arm and, from 24 Oct, run_id), the results_*_bundle.zip trace/log bundles and
any synthetic task file into ARCHIVE/<slug>/, then appends one summary line per arm to ARCHIVE/index.jsonl.
ARCHIVE defaults to C:/dev/g4-rollouts (outside OneDrive: the sync service choked on multi-GB research folders).

Usage: python tools/archive_run.py DOWNLOAD_DIR SLUG [--note "what this run tested"] [--archive DIR]
"""
import argparse
import collections
import datetime as dt
import gzip
import json
import shutil
from pathlib import Path

KEEP = ["rows.jsonl", "calls.jsonl.gz", "synth_data/tasks.jsonl", "tasks_commit_issues.jsonl", "gold_patch_check.csv",
        "issues.jsonl", "tasks_with_issues.jsonl"]   # rollout mode writes the issue texts it posed: needed to train on its runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("slug")
    ap.add_argument("--note", default="")
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.archive) / a.slug
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for rel in KEEP + [p.name for p in src.glob("results_*_bundle.zip")]:
        p = src / rel
        if p.exists():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)
            copied.append(rel)
    if not (dst / "rows.jsonl").exists():
        raise SystemExit(f"no rows.jsonl in {src}: nothing archived")
    rows = [dict({"arm": "main"}, **json.loads(l)) for l in open(dst / "rows.jsonl", encoding="utf-8")]   # single-arm runs: "main"
    calls = collections.Counter()
    if (dst / "calls.jsonl.gz").exists():
        with gzip.open(dst / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                calls[json.loads(line).get("arm") or "main"] += 1
    with open(Path(a.archive) / "index.jsonl", "a", encoding="utf-8") as idx:
        for arm in sorted({r["arm"] for r in rows}):
            rs = [r for r in rows if r["arm"] == arm]
            idx.write(json.dumps(dict(slug=a.slug, arm=arm, archived=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                      runs=len(rs), solved=sum(bool(r.get("resolved")) for r in rs), calls=calls.get(arm, 0),
                                      run_ids=sum(1 for r in rs if r.get("run_id")), note=a.note)) + "\n")
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    print(f"{a.slug}: {len(rows)} runs, {sum(calls.values())} calls, {len(copied)} files, {size / 2**20:.0f} MB -> {dst}")


if __name__ == "__main__":
    main()
