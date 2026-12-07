"""Fix the hard + medium benchmark: task ids, difficulty labels, sources and a repository-level design / held-out split.

The competition ships no difficulty metadata (its tasks.jsonl has instance_id, repo, base_commit, problem_statement,
hints_text, patch, test_patch, created_at), so difficulty is measured: a task's solve rate over every archived agent
run of it (research/loop/runs.jsonl.gz; crashed runs excluded; at least MIN_RUNS runs).
  hard    0 < rate <= 0.30      medium  0.30 < rate <= 0.70
Tasks no run ever solved (rate 0) are left out: they mix unsolvable and ungradable cases and cannot show a relative
gain. Tasks with fewer runs (most FreshSWE tasks, 3 TPU runs each) are left out until they have more.
Split: whole repositories go to the held-out set (seeded order) until it holds about HELDOUT_SHARE of the tasks, so no
held-out repository is ever looked at while designing an intervention.

Usage: python tools/research_loop/benchmark.py   (writes research/splits/hm_benchmark.jsonl, hm_design.txt, hm_heldout.txt)
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
MIN_RUNS, HELDOUT_SHARE, SEED = 4, 0.35, "hm-benchmark-2026-10-31"


def source(t):
    if t.split("_")[0] in ("fastapi", "rich", "requests", "httpx"):
        return "public"
    return "rebench" if t.startswith("reb_") else "pr-mirror" if t.startswith("syn_pr") else "other"


def repo(t):
    if t.startswith("reb_"):
        return t[4:].rsplit("_", 1)[0]
    if t.startswith("syn_pr_"):
        return t[7:].rsplit("_", 1)[0]
    return t.rsplit("_", 1)[0]


def main():
    runs = [json.loads(l) for l in gzip.open(os.path.join(ROOT, "research", "loop", "runs.jsonl.gz"), "rt", encoding="utf-8")]
    agg = collections.defaultdict(lambda: [0, 0])
    for r in runs:
        if r["gold"] and not r["crash"]:
            agg[r["task"]][0] += r["resolved"]
            agg[r["task"]][1] += 1
    rows = []
    for t, (s, n) in agg.items():
        if n < MIN_RUNS or s == 0:
            continue
        rate = s / n
        if rate <= 0.30:
            band = "hard"
        elif rate <= 0.70:
            band = "medium"
        else:
            continue
        rows.append(dict(task=t, band=band, solve_rate=round(rate, 3), runs=n, source=source(t), repo=repo(t)))
    by_repo = collections.defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    order = sorted(by_repo, key=lambda rp: hashlib.sha256((SEED + rp).encode()).hexdigest())
    held, n_held = set(), 0
    for rp in order:
        if n_held >= HELDOUT_SHARE * len(rows):
            break
        if n_held + len(by_repo[rp]) > (HELDOUT_SHARE + 0.08) * len(rows):   # one huge repo must not swamp the split
            continue
        held.add(rp)
        n_held += len(by_repo[rp])
    for r in rows:
        r["split"] = "heldout" if r["repo"] in held else "design"
    rows.sort(key=lambda r: (r["split"], r["band"], r["task"]))
    out = os.path.join(ROOT, "research", "splits")
    with open(os.path.join(out, "hm_benchmark.jsonl"), "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for sp in ("design", "heldout"):
        with open(os.path.join(out, f"hm_{sp}.txt"), "w", newline="\n") as f:
            f.write("\n".join(r["task"] for r in rows if r["split"] == sp) + "\n")
    tab = collections.Counter((r["split"], r["band"]) for r in rows)
    print(f"{len(rows)} tasks; held-out repos {sorted(held)}")
    for sp in ("design", "heldout"):
        srcs = collections.Counter(r["source"] for r in rows if r["split"] == sp)
        print(f"  {sp:8s} hard {tab[(sp, 'hard')]:3d}  medium {tab[(sp, 'medium')]:3d}  sources {dict(srcs)}")


if __name__ == "__main__":
    main()
