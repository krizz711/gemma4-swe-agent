"""Research loop, step 2b: the cuts that separate root causes from symptoms in the failure taxonomy.

1. Issue type: solve rate and failure mix for title-like vs described issues, per difficulty band.
2. Fix size: solve rate by number of gold files.
3. C1 runs (saw the fix region, never edited): what the rest of the run did after first seeing it.
4. D3 runs: whether the agent's own last check passed (it believed the fix) - the verification gap.
5. Lineage: the taxonomy for the v11 line only (v11, v11a-f, v15) vs everything else.

Usage: python tools/research_loop/cuts.py [--runs research/loop/runs.jsonl.gz]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from classify import band, classify, near  # noqa: E402


def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(os.path.dirname(__file__), "..", "..", "research", "loop", "runs.jsonl.gz"))
    a = ap.parse_args()
    runs = [json.loads(l) for l in gzip.open(a.runs, "rt", encoding="utf-8") if l.strip()]
    runs = [r for r in runs if r["gold"]]
    for r in runs:
        r["_band"] = band(r["prior"])
        if not r["resolved"]:
            r["_cat"], r["_flags"] = classify(r)

    print("1. ISSUE TYPE (title-like = under 25 words without links)")
    for b in ("hard", "upper-mid", "easier", "all"):
        sub = [r for r in runs if b == "all" or r["_band"] == b]
        for v in (True, False):
            s = [r for r in sub if r["vague"] is v]
            f = [r for r in s if not r["resolved"]]
            mix = collections.Counter(r["_cat"][0] for r in f)
            print(f"  {b:9s} {'title-like' if v else 'described ':10s} solved {pct(sum(r['resolved'] for r in s), len(s)):18s} "
                  f"failures: no-commit C {mix['C'] / max(len(f), 1):.0%}, localization B {mix['B'] / max(len(f), 1):.0%}, "
                  f"fix D {mix['D'] / max(len(f), 1):.0%}")

    print("\n2. FIX SIZE (gold files)")
    for b in ("hard", "all"):
        sub = [r for r in runs if b == "all" or r["_band"] == b]
        for k, lab in ((1, "1 file"), (2, "2+ files")):
            s = [r for r in sub if (len(r["gold"]) == 1) == (k == 1)]
            print(f"  {b:5s} {lab:8s} solved {pct(sum(r['resolved'] for r in s), len(s))}")

    print("\n3. C1 (saw the fix region, never edited): the run after it first saw the region")
    c1 = [r for r in runs if not r["resolved"] and r["_cat"] == "C1"]
    first_seen, after = [], collections.Counter()
    for r in c1:
        steps = [rd["step"] for rd in r["reads"] if rd["file"] in r["gold"] and near(rd["start"], rd["end"] or rd["start"], r["gold"][rd["file"]])]
        steps += [e["step"] for e in r["edits"] if e["file"] in r["gold"] and e["start"] is not None and near(e["start"], e["end"] or e["start"], r["gold"][e["file"]])]
        if not steps:
            continue
        s0 = min(steps)
        first_seen.append(s0)
        after["steps after first seeing it"] += max(r["steps"] - s0, 0)
        after["re-reads of the region"] += sum(1 for st in steps if st > s0)
        after["edit attempts that failed (broken/refused)"] += sum(1 for e in r["edits"] if e["step"] > s0 and e["status"] != "applied")
        after["runs that ran code after seeing it"] += int(r["n_checks"] > 0)
    n = len(first_seen)
    if n:
        fs = sorted(first_seen)
        print(f"  {n} runs; first saw the region at tool step {fs[n // 2]} (median), then {after['steps after first seeing it'] / n:.1f} "
              f"more steps; {after['re-reads of the region'] / n:.1f} re-reads of the region; "
              f"{after['edit attempts that failed (broken/refused)'] / n:.2f} failed edit attempts; "
              f"{after['runs that ran code after seeing it'] / n:.0%} ran code (experiments)")
        endings = collections.Counter("time cap" if "time cap" in r["_flags"] else "call cap" if "call cap" in r["_flags"] else "ended"
                                      for r in c1)
        print(f"  how they ended: {dict(endings)}")

    print("\n4. D3 (right region, wrong fix): did the agent believe it?")
    d3 = [r for r in runs if not r["resolved"] and r["_cat"] == "D3"]
    for b in ("hard", "all"):
        s = [r for r in d3 if b == "all" or r["_band"] == b]
        cnt = collections.Counter(next((f for f in r["_flags"] if f in ("own check passed", "no check after last edit",
                                                                       "submitted after a failing check")), "?") for r in s)
        print(f"  {b:5s} {len(s)} runs: " + ", ".join(f"{k} {pct(v, len(s))}" for k, v in cnt.most_common()))

    print("\n5. LINEAGE: v11 line (v11, v11a-f, v15) vs all others, failure groups")
    for lab, keep in (("v11 line", lambda r: str(r["arm"]).startswith("v11") or r["arm"] == "v15"),
                      ("others", lambda r: not (str(r["arm"]).startswith("v11") or r["arm"] == "v15"))):
        for b in ("hard", "all"):
            f = [r for r in runs if keep(r) and not r["resolved"] and (b == "all" or r["_band"] == b)]
            tot = [r for r in runs if keep(r) and (b == "all" or r["_band"] == b)]
            mix = collections.Counter(r["_cat"] for r in f)
            print(f"  {lab:8s} {b:5s} solved {pct(len(tot) - len(f), len(tot)):18s} failures: " +
                  ", ".join(f"{c} {mix[c] / max(len(f), 1):.0%}" for c in ("C1", "B1", "B3", "B4", "D2", "D3", "D1", "DX")))


if __name__ == "__main__":
    main()
