"""Task splits by measured difficulty, for leaderboard-like evaluation and medium/hard-only data collection.

The leaderboard solves ~13% with the v11 family, so only tasks Gemma sometimes solves can show an improvement. A task's
difficulty is its base-model solve rate over every archived run (adapter arms excluded). Public tasks count only runs
in the scorer-like sandbox (X1-X3): before it, about half of the public gold patches failed for environment reasons,
so older public runs undercount solves. Tiers: easy >= 2/3, medium 1/3-2/3, hard (0, 1/3), never 0, unknown < 3 runs.

Writes research/splits/:
  lblike_eval_v1.txt    medium + hard tasks never trained on by RFT1-3 (held-out repos, exam, public)
  lblike_eval_dpo1.txt  the same minus tasks that appear in DPO v1 pairs (to judge DPO adapters)
  mh_train_v1.txt       training-pool medium + hard tasks: more samples here = more DPO pairs / RFT rows
  screen_*_never.txt    never-solved tasks with < 8 runs: more samples find the hard ones among them
Usage: python tools/lblike_split.py [--archive C:/dev/g4-rollouts]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behaviour_patterns import load_runs, tier_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCORER_LIKE_PUBLIC = {"g4-x1-pub", "g4-x2-puba", "g4-x2-pubb", "g4-x3-puba", "g4-x3-pubb"}
MIXED_MAX = 0.85


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    splits = ROOT / "research" / "splits"
    held = set((splits / "heldout_v3.txt").read_text().split())
    exam = {json.loads(l)["id"] for l in open(Path(a.archive) / "g4-x3-exam" / "rows.jsonl", encoding="utf-8")}
    dpo = {json.loads(l)["task"] for l in open(ROOT / "research" / "dpo" / "v1_wide" / "train.jsonl", encoding="utf-8")}

    def group(t):
        return "exam" if t in exam else "heldout" if t in held else "train" if t.startswith(("reb_", "syn_")) else "public"

    solved = collections.defaultdict(list)
    for r in load_runs(a.archive):
        if group(r["id"]) == "public" and r["slug"] not in SCORER_LIKE_PUBLIC:
            continue
        solved[r["id"]].append(r["solved"])
    tier = {t: (tier_of(sum(v) / len(v)) if len(v) >= 3 else "unknown") for t, v in solved.items()}
    table = collections.defaultdict(collections.Counter)
    for t, k in tier.items():
        table[group(t)][k] += 1
    for g in ("exam", "heldout", "public", "train"):
        print(f"{g:8s}", dict(table[g]))
    mh = lambda g: sorted(t for t, k in tier.items() if group(t) == g and k in ("medium", "hard"))
    never = lambda g: sorted(t for t, k in tier.items() if group(t) == g and k == "never" and len(solved[t]) < 8)
    out = {"lblike_eval_v1.txt": mh("heldout") + mh("exam") + mh("public"),
           "mh_train_v1.txt": mh("train"),
           "screen_heldout_never.txt": never("heldout"),
           "screen_train_never.txt": never("train")}
    out["lblike_eval_dpo1.txt"] = [t for t in out["lblike_eval_v1.txt"] if t not in dpo]
    # User's definition (26 Oct): medium = Gemma solves it sometimes, 1/3 or 2/3; never-solved tasks are not a target.
    # So "mixed": solved at least once, rate at most MIXED_MAX (2/3 and 3/4 count, near-always-solved tasks do not).
    mixed = lambda g: sorted(t for t, v in solved.items() if group(t) == g and len(v) >= 3 and 0 < sum(v) / len(v) <= MIXED_MAX)
    out["mixed_eval_v2.txt"] = mixed("heldout") + mixed("exam") + mixed("public")
    out["mixed_eval_dpo1.txt"] = [t for t in out["mixed_eval_v2.txt"] if t not in dpo]
    out["mixed_train_v2.txt"] = mixed("train")
    out["mixed_train_extra.txt"] = [t for t in out["mixed_train_v2.txt"] if t not in set(out["mh_train_v1.txt"])]
    for name, ids in out.items():
        (splits / name).write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
        rate = sum(sum(solved[t]) for t in ids) / max(1, sum(len(solved[t]) for t in ids))
        by = collections.Counter(group(t) for t in ids)
        print(f"{name:26s} {len(ids):3d} tasks {dict(by)}; v11-family solve rate {rate:.0%}")


if __name__ == "__main__":
    main()
