"""Research loop, step 2: put every failed run in exactly one primary failure category, from measurable signals only.

Input: research/loop/runs.jsonl.gz (normalize.py). A run's "fix region" is the gold patch's hunks (base-commit lines,
+-MARGIN lines). Primary category, first rule that matches:
  F0 sandbox/setup failure      crashed, or the grader exited -1 before any tool call (not the agent's fault)
  -- no source change reached the patch (patch_chars == 0, or no applied edit) --
  C1 saw the fix region, never edited       planning: it read or tried to edit the gold region, then made no change
  B2 found the file, never the region       localization (function level); no change
  B1 never opened a gold file               localization (file level); no change
  -- a non-empty patch --
  B3 edited only wrong files                localization (file level)
  B4 right file, wrong region               localization (function level; line-located edits only)
  D1 patch breaks test collection           implementation: grader pytest exit 2/4/5 (syntax/import/collection error)
  D2 right region, missed gold files        implementation: incomplete multi-file fix
  D3 right region, wrong fix                implementation / understanding; sub-flags below
  DX right file, region unknown             file-level edit tools (edit_file / write_file / shell) cannot be placed
Sub-flags on D3 (verification and understanding indicators): no check after the last edit; last check failed but
submitted; own check passed (grader failed anyway); title-like issue. Harness contributors on every failure: the time
cap, the call cap, >= 2 harness summaries, a streak of >= 3 broken calls.

Usage: python tools/research_loop/classify.py [--runs research/loop/runs.jsonl.gz] [--out research/loop/taxonomy.json]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os

MARGIN = 15
CATS = [("F0", "sandbox/setup failure (not the agent)"),
        ("C1", "saw the fix region, never edited"),
        ("B2", "found a gold file, never the region; no edit"),
        ("B1", "never opened a gold file; no edit"),
        ("B3", "edited only wrong files"),
        ("B4", "right file, wrong region"),
        ("D1", "patch breaks test collection"),
        ("D2", "right region, missed other gold files"),
        ("D3", "right region, wrong fix"),
        ("DX", "right file, region unknown (file-level edit tool)")]
GROUP = {"F0": "F harness/infra", "C1": "C planning (no commit)", "B1": "B localization", "B2": "B localization",
         "B3": "B localization", "B4": "B localization", "D1": "D implementation", "D2": "D implementation",
         "D3": "D/A fix quality (implementation or understanding)", "DX": "D/A fix quality (implementation or understanding)"}


def near(lo, hi, hunks, margin=MARGIN):
    return any(lo <= e + margin and hi >= s - margin for s, e, _ in hunks)


def band(prior):
    if prior is None:
        return "unknown"
    return "hard" if prior <= 0.30 else ("upper-mid" if prior <= 0.60 else "easier")


def classify(r: dict) -> tuple[str, list[str]]:
    """(primary category, flags) for one failed run."""
    flags = []
    if "timeout" in r["err"].lower():
        flags.append("time cap")
    if "tool call budget" in r["err"].lower() or (r.get("tool_calls") or 0) >= 28:
        flags.append("call cap")
    if r.get("summaries", 0) >= 2:
        flags.append(">=2 summaries")
    if r.get("max_broken_streak", 0) >= 3:
        flags.append("broken-call streak")
    if r.get("crash") or (r.get("exit") == -1 and not r.get("tool_calls")):
        return "F0", flags
    gold = r["gold"] or {}
    gfiles = set(gold)
    applied = [e for e in r["edits"] if e["status"] == "applied"]
    attempted = [e for e in r["edits"] if e["file"]]
    saw_region = any(rd["file"] in gold and near(rd["start"], rd["end"] or rd["start"], gold[rd["file"]]) for rd in r["reads"]) \
        or any(e["file"] in gold and e["start"] is not None and near(e["start"], e["end"] or e["start"], gold[e["file"]])
               for e in attempted)
    opened_file = any(rd["file"] in gfiles for rd in r["reads"]) or any(e["file"] in gfiles for e in attempted)
    if not applied or r.get("patch_chars") == 0:
        return ("C1" if saw_region else "B2" if opened_file else "B1"), flags
    edited = {e["file"] for e in applied}
    if not edited & gfiles:
        return "B3", flags
    located = [e for e in applied if e["file"] in gfiles and e["start"] is not None]
    if located and not any(near(e["start"], e["end"] or e["start"], gold[e["file"]]) for e in located):
        return "B4", flags
    if r.get("exit") in (2, 4, 5):
        return "D1", flags
    if gfiles - edited:
        return "D2", flags
    if not located:
        return "DX", flags
    if r.get("checks_after_last_edit", 0) == 0:
        flags.append("no check after last edit")
    elif r.get("last_check_failed"):
        flags.append("submitted after a failing check")
    else:
        flags.append("own check passed")
    if r.get("vague"):
        flags.append("title-like issue")
    return "D3", flags


def main():
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    ap.add_argument("--runs", default=os.path.join(root, "research", "loop", "runs.jsonl.gz"))
    ap.add_argument("--out", default=os.path.join(root, "research", "loop", "taxonomy.json"))
    a = ap.parse_args()
    runs = [json.loads(l) for l in gzip.open(a.runs, "rt", encoding="utf-8")]
    failed = [r for r in runs if r["gold"] and not r["resolved"]]
    res = collections.defaultdict(collections.Counter)
    flag_cnt = collections.defaultdict(collections.Counter)
    for r in failed:
        cat, flags = classify(r)
        r["_cat"], r["_flags"] = cat, flags
        for key in ("all", band(r["prior"])):
            res[key][cat] += 1
            for f in flags:
                flag_cnt[(key, cat)][f] += 1
    out = {}
    for key in ("all", "hard", "upper-mid", "easier", "unknown"):
        n = sum(res[key].values())
        if not n:
            continue
        agent_n = n - res[key]["F0"]
        print(f"\n== {key}: {n} failed runs ({agent_n} excluding sandbox failures)")
        rows = []
        for cat, desc in CATS:
            k = res[key][cat]
            share = k / agent_n if cat != "F0" and agent_n else None
            top = ", ".join(f"{f} {c}" for f, c in flag_cnt[(key, cat)].most_common(4))
            print(f"  {cat} {desc:48s} {k:5d}  {'' if share is None else f'{share:6.1%}'}   {top}")
            rows.append(dict(cat=cat, desc=desc, n=k, share=share, flags=dict(flag_cnt[(key, cat)])))
        grp = collections.Counter()
        for cat, _ in CATS:
            if cat != "F0":
                grp[GROUP[cat]] += res[key][cat]
        print("  by group: " + "; ".join(f"{g} {c / agent_n:.0%}" for g, c in grp.most_common()))
        out[key] = dict(n=n, agent_n=agent_n, rows=rows, groups={g: c for g, c in grp.items()})
    solved = [r for r in runs if r["gold"] and r["resolved"]]
    s_saw = sum(1 for r in solved if any(rd["file"] in r["gold"] and near(rd["start"], rd["end"] or rd["start"], r["gold"][rd["file"]])
                                         for rd in r["reads"]))
    print(f"\nsolved runs with gold: {len(solved)}; read the fix region before editing: {s_saw / max(len(solved), 1):.0%}")
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
