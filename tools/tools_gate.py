"""The tools-test gate fixed on 29 Oct before try b ran: pool tries a + b on the 26 hard + upper-mid tasks
(research/splits/tools_test_b_hard.txt; 52 task-tries per arm). v14 enters the LB rotation if net >= +4, more task wins
than losses, and fewer timeouts. Prints try a, try b and the pool, overall and for the hard band (difficulty from
tools/difficulty_bands.py's prior: all other archived agent runs of the task).

Usage: python tools/tools_gate.py [--arm v14] [--base v11]
"""
import argparse
import collections
import glob
import json
import os

ARCHIVE = "C:/dev/g4-rollouts"
TRIES = {"a": "g4-tools-test-a", "b": "g4-tools-test-b"}
HERE = os.path.dirname(os.path.abspath(__file__))


def prior_rates(skip):
    prior = collections.defaultdict(lambda: [0, 0])
    for path in glob.glob(os.path.join(ARCHIVE, "*", "rows.jsonl")):
        name = os.path.basename(os.path.dirname(path))
        if name in skip or name.startswith("l1") or "12b" in name or name.startswith("g4-x"):
            continue
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("id") and "resolved" in r and not r.get("crash"):
                prior[r["id"]][0] += bool(r.get("resolved"))
                prior[r["id"]][1] += 1
    return {t: s / n for t, (s, n) in prior.items() if n >= 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="v14")
    ap.add_argument("--base", default="v11")
    a = ap.parse_args()
    tasks = open(os.path.join(HERE, "..", "research", "splits", "tools_test_b_hard.txt")).read().split()
    prior = prior_rates(set(TRIES.values()))
    res = {k: collections.defaultdict(dict) for k in TRIES}
    for k, d in TRIES.items():
        for l in open(os.path.join(ARCHIVE, d, "rows.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in tasks:
                res[k][r["id"]][r["arm"]] = (int(bool(r.get("resolved"))), int("timeout" in str(r.get("err")).lower()))

    def score(keys, ids):
        sa = sum(res[k][t][a.arm][0] for k in keys for t in ids if a.arm in res[k][t])
        sb = sum(res[k][t][a.base][0] for k in keys for t in ids if a.base in res[k][t])
        ta = sum(res[k][t][a.arm][1] for k in keys for t in ids if a.arm in res[k][t])
        tb = sum(res[k][t][a.base][1] for k in keys for t in ids if a.base in res[k][t])
        per = {t: (sum(res[k][t].get(a.arm, (0, 0))[0] for k in keys), sum(res[k][t].get(a.base, (0, 0))[0] for k in keys))
               for t in ids}
        w = sum(x > y for x, y in per.values())
        lo = sum(x < y for x, y in per.values())
        n = sum(1 for k in keys for t in ids if a.arm in res[k][t])
        return sa, sb, w, lo, ta, tb, n

    hard = [t for t in tasks if prior.get(t, 1) <= 0.30]
    for label, ids in (("all 26 hard + upper-mid", tasks), (f"hard band ({len(hard)} tasks, prior <= 30%)", hard)):
        print(label)
        for keys, name in ((["a"], "try a"), (["b"], "try b"), (["a", "b"], "POOLED a+b")):
            sa, sb, w, lo, ta, tb, n = score(keys, ids)
            print(f"  {name:11s} {a.arm} {sa:2d} vs {a.base} {sb:2d} of {n} ({sa - sb:+d}); task wins {w}, losses {lo}; "
                  f"timeouts {ta} vs {tb}")
    sa, sb, w, lo, ta, tb, _ = score(["a", "b"], tasks)
    ok = sa - sb >= 4 and w > lo and ta < tb
    print(f"\nGATE (pooled, 26 tasks): net {sa - sb:+d} (need >= +4), wins {w} vs losses {lo} (need more wins), timeouts "
          f"{ta} vs {tb} (need fewer) -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
