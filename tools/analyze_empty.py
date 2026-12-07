"""Why do runs end with an empty patch? Classify every empty-patch run of one or more eval notebooks from its trace.

  A  never attempted an edit (only searched, read, ran scripts)
  B  attempted edits, none applied (malformed call, refused, would not compile, bad range)
  C  an edit was applied but the final patch is empty (reverted, or only test/scratch files changed)
For each run: calls, time, whether a cap was hit, and what the calls were spent on.
Usage: python tools/analyze_empty.py research/g4-big-pub-r1 research/g4-big-pub-r2 research/g4-big-exam
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def call_kind(name, args):
    if name in ("edit_file", "write_file"):
        return "edit"
    if name == "run_skill_script":
        a = args.get("args") or {}
        if args.get("skill_name") == "edit-lines" or "edit_lines" in str(args.get("file_path", "")):
            return "edit" if "text" in a else "read"
        return "skill_other"
    if name == "submit_patch":
        return "submit"
    if name in ("read_file",):
        return "read"
    if name != "run_command":
        return name
    c = str(args.get("command", ""))
    if re.search(r"\bnl -ba\b|\bsed -n\b|\bcat (?!>)|\bhead\b.*\.py|\bless\b", c):
        return "read"
    if re.search(r"\bgrep\b|\bgit grep\b|\bfind\b|\bls\b|\brg\b", c):
        return "search"
    if re.search(r"cat\s*>|<<\s*'?EOF", c):
        return "script_write"
    if re.search(r"\bpytest\b|unittest", c):
        return "test"
    if re.search(r"python\S*\s+(-c|/tmp|\S+\.py)", c):
        return "script_run"
    if "py_compile" in c:
        return "compile"
    if re.search(r"git (diff|status)", c):
        return "diff"
    return "other"


def edit_outcome(obs: str) -> str:
    o = obs or ""
    if "Replaced lines" in o or "Created " in o or '"status": "ok"' in o and "edit" in o.lower() and "Replaced" in o:
        return "applied"
    if "NOT APPLIED" in o:
        return "would_not_compile"
    if "REFUSED" in o:
        return "refused"
    if "Bad range" in o:
        return "bad_range"
    if "mandatory input parameters" in o or "missing" in o.lower() and "param" in o.lower():
        return "malformed_args"
    if '"status": "error"' in o:
        return "error_" + (re.search(r'"error_type": "(\w+)"', o).group(1) if re.search(r'"error_type": "(\w+)"', o) else "other")
    if "No such file" in o:
        return "no_such_file"
    return "unclear"


def main():
    C = collections.Counter()
    sub = collections.defaultdict(collections.Counter)
    spend = collections.defaultdict(collections.Counter)
    first_edit = []
    examples = collections.defaultdict(list)
    n_rows = 0
    for d in map(Path, sys.argv[1:]):
        for line in open(d / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            n_rows += 1
            if r.get("patch_chars"):
                continue
            tr = d / f"results_{r['arm']}_w{r['worker']}" / "traces" / f"trace_{r['id']}.json"
            if not tr.exists():
                C["no_trace"] += 1
                continue
            steps = json.loads(tr.read_text(encoding="utf-8")).get("steps", [])
            calls = []
            for s in steps:
                for tc in s.get("tool_calls") or []:
                    a = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                    obs = (s.get("observation") or {}).get("content") if isinstance(s.get("observation"), dict) else s.get("observation")
                    calls.append((call_kind(tc.get("function_name"), a), str(obs or "")))
            edits = [(i, edit_outcome(o)) for i, (k, o) in enumerate(calls) if k == "edit"]
            applied = [e for e in edits if e[1] == "applied"]
            cap = "calls" if (r.get("tool_calls") or 0) >= 27 else ("time" if (r.get("agent_s") or 0) >= 465 else "neither")
            cat = "A_no_edit_attempt" if not edits else ("B_edits_all_failed" if not applied else "C_applied_but_empty")
            C[cat] += 1
            sub[cat]["cap:" + cap] += 1
            for k, _ in calls:
                spend[cat][k] += 1
            if cat == "B_edits_all_failed":
                for _, o in edits:
                    sub[cat]["edit:" + o] += 1
            if edits:
                first_edit.append(edits[0][0] + 1)
            if len(examples[cat]) < 3:
                examples[cat].append((d.name, r["arm"], r["id"], len(calls), round(r.get("agent_s") or 0),
                                      " ".join(k[:6] for k, _ in calls)))
    total = sum(v for k, v in C.items() if k != "no_trace")
    print(f"{n_rows} runs, {total} with an empty patch ({total / n_rows:.0%}); traces missing: {C['no_trace']}")
    for cat in sorted(k for k in C if k != "no_trace"):
        n = C[cat]
        calls_total = sum(spend[cat].values())
        print(f"\n{cat}: {n} runs ({n / total:.0%} of empty)")
        print("   ", dict(sub[cat].most_common(8)))
        print("    calls spent on:", ", ".join(f"{k} {v / n:.1f}" for k, v in spend[cat].most_common(8)), f"(per run; {calls_total / n:.1f} calls)")
        for e in examples[cat]:
            print("    e.g.", e[:5], e[5][:160])
    if first_edit:
        first_edit.sort()
        print(f"\nfirst edit attempt (runs that tried): median call {first_edit[len(first_edit) // 2]}, "
              f"p75 {first_edit[3 * len(first_edit) // 4]}")


if __name__ == "__main__":
    main()
