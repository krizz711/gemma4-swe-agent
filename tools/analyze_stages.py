"""Step-by-step anatomy of agent runs: classify every tool call into a work stage and find where runs break.

For each run (one arm, one task) the calls are labelled:
  N notes   S search (grep/find/ls)   R read (nl/sed/cat/read_file)   X experiment (python /tmp, python -c)
  E edit (edit-lines/edit_file/write_file)   V verify (verify skill, pytest)   D git diff/status   P submit   O other
Against the gold patch it records when the run first READ the file / region the fix belongs in, and when it first
EDITED there. Prints a funnel (where runs drop out), per-stage call counts, and compact action strings of failures.
Usage: python tools/analyze_stages.py ARM DIR [DIR ...]   (each DIR has rows.jsonl + calls.jsonl.gz)
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = {}
for f in (ROOT / "data" / "tasks.jsonl", ROOT / "research" / "synth_pr" / "tasks.jsonl",
          ROOT / "research" / "synth_rebench" / "tasks.jsonl"):
    if not f.exists():
        continue
    for l in f.read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            TASKS[d["instance_id"]] = d


def gold_hunks(patch):
    hunks, cur = collections.defaultdict(list), None
    for line in patch.splitlines():
        m = re.match(r"^\+\+\+ b/(\S+)", line)
        if m:
            cur = m.group(1); continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? ", line)
        if m and cur:
            a = int(m.group(1)); hunks[cur].append((a, a + int(m.group(2) or 1)))
    return hunks


def norm(p):
    return p.replace("/workspace/", "").lstrip("./").strip("'\"")


def classify(name, args):
    """-> (stage, file or None, (start, end) or None)"""
    if name in ("edit_file", "write_file"):
        return "E", norm(args.get("filepath", "")), None
    if name == "read_file":
        s, e = args.get("start_line"), args.get("end_line")
        return "R", norm(args.get("filepath", "")), (s, e) if s else None
    if name == "submit_patch":
        return "P", None, None
    if name == "get_status":
        return "O", None, None
    if name == "run_skill_script":
        skill = str(args.get("skill_name", ""))
        a = args.get("args") if isinstance(args.get("args"), dict) else {}
        if "edit" in skill:
            if "text" in a:
                return "E", norm(str(a.get("file", ""))), (a.get("start"), a.get("end"))
            return "R", norm(str(a.get("file", ""))), (a.get("start"), a.get("end"))
        if "verify" in skill:
            return "V", None, None
        if "locate" in skill:
            return "S", None, None
        return "O", None, None
    if name == "run_command":
        c = str(args.get("command", ""))
        if "/tmp/notes" in c:
            return "N", None, None
        m = re.search(r"nl -ba\s+(\S+)\s*\|\s*sed -n '(\d+),(\d+)p'", c) or re.search(r"sed -n '(\d+),(\d+)p'\s+(\S+)", c)
        if m:
            g = m.groups()
            f, s, e = (g[0], g[1], g[2]) if not g[0].isdigit() else (g[2], g[0], g[1])
            return "R", norm(f), (int(s), int(e))
        if re.search(r"(^|\s)(cat|nl|head|tail)\s+\S+\.py", c):
            f = re.search(r"(\S+\.py)", c)
            return "R", norm(f.group(1)) if f else None, None
        if re.search(r"git (diff|status)", c):
            return "D", None, None
        if re.search(r"pytest|unittest", c):
            return "V", None, None
        if re.search(r"python3?\s+(-c|/tmp/)|cat >\s*/tmp/", c):
            return "X", None, None
        if re.search(r"\b(grep|git grep|find|ls|rg)\b", c):
            return "S", None, None
        return "O", None, None
    return "O", None, None


def overlaps(rng, hunks, pad=15):
    if not rng or rng[0] is None:
        return False
    try:
        s, e = int(rng[0]), int(rng[1] if rng[1] is not None else rng[0])
    except (TypeError, ValueError):
        return False
    return any(s <= b + pad and e >= a - pad for a, b in hunks)


def main():
    arm, dirs = sys.argv[1], sys.argv[2:]
    runs = []
    for d in map(Path, dirs):
        rows = {(r["arm"], r["id"]): r for r in map(json.loads, (d / "rows.jsonl").read_text().splitlines()) if r}
        results, seq, compacted = {}, collections.defaultdict(list), set()
        for l in gzip.open(d / "calls.jsonl.gz", "rt", encoding="utf-8"):
            r = json.loads(l)
            if r.get("arm") != arm or not r.get("task"):
                continue
            msgs = r.get("messages") or []
            if any("conversation history" in str(m.get("content", ""))[:200] for m in msgs[:2]):
                compacted.add(r["task"]); continue
            for m in msgs:
                if m.get("role") == "tool":
                    results[m.get("tool_call_id")] = str(m.get("content"))
            for t in (r.get("response") or {}).get("tool_calls") or []:
                try:
                    a = json.loads(t["function"]["arguments"])
                except Exception:
                    a = {}
                seq[r["task"]].append((t["id"], t["function"]["name"], a, r.get("completion_tokens") or 0, r.get("dur") or 0))
        for task, calls in seq.items():
            row = rows.get((arm, task))
            if not row or task not in TASKS:
                continue
            hunks = gold_hunks(TASKS[task]["patch"])
            first = {}
            stages = []
            for i, (cid, name, a, ctok, dur) in enumerate(calls, 1):
                stg, f, rng = classify(name, a)
                ok = not any(k in results.get(cid, "") for k in ("not present", "NOT APPLIED", "REFUSED", "old_string not found",
                                                                  "No such file", "Bad range", "INVALID_ARGUMENTS"))
                stages.append(stg if ok or stg != "E" else "e")
                if f and f in hunks:
                    if stg == "R":
                        first.setdefault("read_file", i)
                        if rng is None or overlaps(rng, hunks[f]):
                            first.setdefault("read_region", i)
                    if stg == "E" and ok:
                        first.setdefault("edit_file", i)
                        if rng is None or overlaps(rng, hunks[f]):
                            first.setdefault("edit_region", i)
                if stg == "E" and ok:
                    first.setdefault("any_edit", i)
            runs.append(dict(task=task, solved=bool(row["resolved"]), n=len(calls), stages="".join(stages), first=first,
                             compacted=task in compacted, err=str(row.get("err") or "")))
    n = len(runs)
    print(f"{arm}: {n} runs, {sum(r['solved'] for r in runs)} solved\n")
    print("FUNNEL (how far runs get)")
    steps = [("read the file the fix belongs in", "read_file"), ("read the exact region of the fix", "read_region"),
             ("landed any edit", "any_edit"), ("edited the right file", "edit_file"), ("edited the right region", "edit_region")]
    for label, k in steps:
        hit = [r for r in runs if k in r["first"]]
        print(f"  {label:36s} {len(hit):3d}/{n}  (solved among them {sum(r['solved'] for r in hit)})  "
              f"median call {st.median([r['first'][k] for r in hit]) if hit else '-'}")
    print(f"  {'solved':36s} {sum(r['solved'] for r in runs):3d}/{n}")
    print("\nWHERE THE CALLS GO (mean per run)")
    names = dict(N="notes", S="search", R="read", X="experiment", E="edit", e="failed edit", V="verify/test", D="diff", P="submit", O="other")
    for grp, sel in (("solved", [r for r in runs if r["solved"]]), ("failed", [r for r in runs if not r["solved"]])):
        c = collections.Counter("".join(r["stages"] for r in sel))
        print(f"  {grp:7s} ({len(sel)} runs): " + ", ".join(f"{names[k]} {c[k]/max(1,len(sel)):.1f}" for k in "SRXEeVDNPO"))
    print("\nFAILED RUNS that read the fix region but never edited it (calls after first seeing it):")
    for r in runs:
        if not r["solved"] and "read_region" in r["first"] and "edit_region" not in r["first"]:
            k = r["first"]["read_region"]
            print(f"  {r['task']:22s} saw region at call {k:2d}, then: {r['stages'][k:]}  {'[compacted]' if r['compacted'] else ''}")
    print("\nACTION STRINGS of failed runs (S search R read X experiment E edit e failed-edit V verify D diff P submit N notes O other)")
    for r in sorted((r for r in runs if not r["solved"]), key=lambda r: r["task"]):
        print(f"  {r['task']:22s} {r['stages']}")


if __name__ == "__main__":
    main()
