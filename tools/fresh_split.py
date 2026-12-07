"""Pick FreshSWE-Py tasks to screen for difficulty, split by repo into an eval half and a training half.

FreshSWE-Py (moshegolderson, Kaggle dataset): 663 post-release tasks from 33 repos. Its two baseline runs (Gemma 4 31B
bf16 through OpenRouter, thinking off, 40 calls / 10 min) give a difficulty prior: solved in exactly one run = likely
medium. Our screening (v11 x 3) then measures difficulty for OUR agent; the medium/hard tasks of the eval half join the
LB-like eval set, those of the training half feed DPO/RFT.

Repos are split by a stable hash; isort (our exam repo) is forced into the eval half, and repos already in our training
data (w3lib, tenacity, markdown) into the training half. Per repo and half: every baseline-mixed task, plus up to
--per-repo tasks solved in both baseline runs (our tighter budget makes some of them medium for us). Tasks neither run
solved are left out by default (user, 26 Oct: never-solved tasks are not a target; --never-per-repo includes some).
Writes research/splits/fresh_screen_eval.txt, fresh_screen_train.txt, fresh_gold.txt (their union) + fresh_split.json.
Usage: python tools/fresh_split.py [--fresh C:/dev/freshswe] [--per-repo 3]
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORCE = {"PyCQA/isort": "eval", "scrapy/w3lib": "train", "jd/tenacity": "train", "Python-Markdown/markdown": "train"}


def half(repo):
    if repo in FORCE:
        return FORCE[repo]
    return "eval" if int(hashlib.sha1(("fresh:" + repo).encode()).hexdigest()[:8], 16) % 2 == 0 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="C:/dev/freshswe")
    ap.add_argument("--per-repo", type=int, default=3)
    ap.add_argument("--never-per-repo", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fr = Path(a.fresh)
    tasks = {t["instance_id"]: t for t in map(json.loads, open(fr / "tasks.jsonl", encoding="utf-8"))}
    solves = collections.defaultdict(list)
    for s in ("s1", "s2"):
        for r in map(json.loads, open(fr / "baselines" / f"v50n_fresh_full_{s}.jsonl", encoding="utf-8")):
            solves[r["instance_id"]].append(bool(r["resolved"]))
    rng = random.Random(a.seed)
    by = collections.defaultdict(lambda: collections.defaultdict(list))   # (half, repo) -> baseline group -> ids
    for iid, t in sorted(tasks.items()):
        by[(half(t["repo"]), t["repo"])][f"{sum(solves[iid])}/2"].append(iid)
    pick = {"eval": [], "train": []}
    for (h, repo), groups in sorted(by.items()):
        pick[h] += groups["1/2"]
        pick[h] += rng.sample(groups["2/2"], min(a.per_repo, len(groups["2/2"])))
        # drawn as before and then cut, so the 2/2 picks of later repos stay the ones the 26 Oct gold check covers
        pick[h] += rng.sample(groups["0/2"], min(a.per_repo, len(groups["0/2"])))[:a.never_per_repo]
    out = ROOT / "research" / "splits"
    for h, ids in pick.items():
        (out / f"fresh_screen_{h}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
    (out / "fresh_gold.txt").write_text("\n".join(pick["eval"] + pick["train"]) + "\n", encoding="utf-8", newline="\n")
    summary = {h: dict(tasks=len(ids), repos=len({tasks[i]["repo"] for i in ids}),
                       baseline=dict(collections.Counter(f"{sum(solves[i])}/2" for i in ids)),
                       statements=dict(collections.Counter(tasks[i]["statement_source"] for i in ids)))
               for h, ids in pick.items()}
    summary["repos"] = {h: sorted({r for (hh, r) in by if hh == h}) for h in ("eval", "train")}
    (out / "fresh_split.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
