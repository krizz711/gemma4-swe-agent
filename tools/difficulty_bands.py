"""Challenger vs base by task difficulty, with difficulty taken from OTHER runs so the split cannot favour either arm.

A task's difficulty = its solve rate over every archived agent run of that task outside the test being read (all arms of
all other notebooks; gold/null audits l1*, the 12B runs and the excluded tests do not count). Bands: hard <= 30%,
upper-mid 31-60%, easier > 60%; tasks with fewer than MIN_PRIOR prior runs are reported as 'unknown'. Per band: solves,
task wins/losses (a win = the challenger solved it in more tries than the base), timeouts.

Usage: python tools/difficulty_bands.py --test g4-x3-puba,g4-x3-pubb,g4-x3-exam --arms fast,t1kr60 [--base v11]
       [--exclude-prefix g4-x] [--archive C:/dev/g4-rollouts]
"""
import argparse
import collections
import glob
import json
import os

MIN_PRIOR = 4
BANDS = [("hard (<= 30%)", 0.0, 0.30), ("upper-mid (31-60%)", 0.30001, 0.60), ("easier (> 60%)", 0.60001, 1.0)]


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="comma-separated archive dirs of the test being read")
    ap.add_argument("--arms", required=True, help="comma-separated challenger arms")
    ap.add_argument("--base", default="v11")
    ap.add_argument("--exclude-prefix", default="", help="also keep archives with this prefix out of the prior")
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    tests = [t.strip() for t in a.test.split(",") if t.strip()]
    skip = set(tests)
    prior = collections.defaultdict(lambda: [0, 0])
    for path in glob.glob(os.path.join(a.archive, "*", "rows.jsonl")):
        name = os.path.basename(os.path.dirname(path))
        # g4-e1-replay holds gold patches and replayed edits, not agent runs
        if name in skip or name.startswith("l1") or "12b" in name or name == "g4-e1-replay" or (
                a.exclude_prefix and name.startswith(a.exclude_prefix)):
            continue
        for r in load_rows(path):
            # 'Sandbox execution error' = our setup failed (TPU pilot public tasks), not an agent outcome
            if r.get("id") and "resolved" in r and not r.get("crash") and "Sandbox execution error" not in str(r.get("err")):
                prior[r["id"]][0] += bool(r.get("resolved"))
                prior[r["id"]][1] += 1
    res = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))   # task -> arm -> [solved, tries, timeouts]
    for t in tests:
        for r in load_rows(os.path.join(a.archive, t, "rows.jsonl")):
            x = res[r["id"]][r["arm"]]
            x[0] += bool(r.get("resolved"))
            x[1] += 1
            x[2] += "timeout" in str(r.get("err")).lower()

    def band_of(tid):
        s, n = prior[tid]
        if n < MIN_PRIOR:
            return "unknown (< %d prior runs)" % MIN_PRIOR
        return next(name for name, lo, hi in BANDS if lo <= s / n <= hi)

    names = [b[0] for b in BANDS] + ["unknown (< %d prior runs)" % MIN_PRIOR]
    print(f"test {'+'.join(tests)}: {len(res)} tasks; prior runs per task median "
          f"{sorted(prior[t][1] for t in res)[len(res) // 2]}")
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        print(f"\n  {arm} vs {a.base}")
        tot = [0, 0, 0, 0]
        for band in names:
            ids = [t for t in res if band_of(t) == band and arm in res[t] and a.base in res[t]]
            if not ids:
                continue
            sc = sum(res[t][arm][0] for t in ids)
            sb = sum(res[t][a.base][0] for t in ids)
            w = sum(res[t][arm][0] > res[t][a.base][0] for t in ids)
            l = sum(res[t][arm][0] < res[t][a.base][0] for t in ids)
            tc = sum(res[t][arm][2] for t in ids)
            tb = sum(res[t][a.base][2] for t in ids)
            tot = [tot[0] + sc, tot[1] + sb, tot[2] + w, tot[3] + l]
            print(f"    {band:26s} {len(ids):3d} tasks: {arm} {sc:3d} vs {a.base} {sb:3d} solved ({sc - sb:+d}; wins {w}, "
                  f"losses {l}); timeouts {tc} vs {tb}")
        print(f"    {'all':26s}      : {arm} {tot[0]:3d} vs {a.base} {tot[1]:3d} ({tot[0] - tot[1]:+d}; wins {tot[2]}, losses {tot[3]})")


if __name__ == "__main__":
    main()
