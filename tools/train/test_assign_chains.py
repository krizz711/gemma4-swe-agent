"""assign_chains groups recorded calls into runs without trusting the recorder's (sometimes wrong) labels.

Synthetic: two interleaved runs with a stray record labeled with the other run, a compaction chain, and an
uncorroborated single-call compaction chain. Real: on recorded runs, every kept chain is internally consistent (one
system message, one issue text) and every record whose label disagreed with its content was returned or dropped.
Usage: python tools/train/test_assign_chains.py
"""
import collections
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from render_sft import assign_chains, is_summary_call, issue_text  # noqa: E402


def rec(task, t, msgs, arm="a"):
    return {"task": task, "arm": arm, "t_start": t, "messages": msgs}


def synthetic() -> bool:
    S = {"role": "system", "content": "SYS"}
    A0 = [S, {"role": "user", "content": "issue A"}]
    B0 = [S, {"role": "user", "content": "issue B"}]
    step = lambda m, k: m + [{"role": "assistant", "content": None, "tool_calls": [{"id": k}]}, {"role": "tool", "content": k}]
    A1, A2, A3 = step(A0, "a1"), step(step(A0, "a1"), "a2"), step(step(step(A0, "a1"), "a2"), "a3")
    B1, B2 = step(B0, "b1"), step(step(B0, "b1"), "b2")
    Acomp = [S, {"role": "user", "content": [{"type": "text", "text": "For context: summary A"}]}]
    Acomp1 = step(Acomp, "ac1")
    Bcomp = [S, {"role": "user", "content": [{"type": "text", "text": "For context: summary B"}]}]
    records = [rec("A", 1, A0), rec("B", 2, B0), rec("A", 3, A1), rec("A", 4, B1),   # B1 is a stray labeled A
               rec("B", 5, B2), rec("A", 6, A2), rec("A", 7, A3),
               rec("A", 8, Acomp), rec("A", 9, Acomp1),                              # compaction chain of 2: kept
               rec("B", 10, Bcomp)]                                                  # lone compaction: dropped
    runs, relabeled, dropped = assign_chains(records)
    a = [[r["t_start"] for r in ch] for ch in runs[("a", "A")]]
    b = [[r["t_start"] for r in ch] for ch in runs[("a", "B")]]
    ok = a == [[1, 3, 6, 7], [8, 9]] and b == [[2, 4, 5]] and relabeled == 1 and dropped == 1
    print(f"synthetic: A chains {a}, B chains {b}, relabeled {relabeled}, dropped {dropped} ->", "OK" if ok else "FAIL")
    return ok


def real() -> bool:
    ok = True
    for src in ("g4-rollout-v8-r2", "exam_v10_v8", "arms_pub4"):
        recs = [json.loads(l) for l in gzip.open(ROOT / "research" / src / "calls.jsonl.gz", "rt", encoding="utf-8")]
        recs = [r for r in recs if r.get("task") and r.get("ok") and isinstance(r.get("response"), dict)
                and not is_summary_call(r)]
        runs, relabeled, dropped = assign_chains(recs)
        kept = [r for chs in runs.values() for ch in chs for r in ch]
        inconsistent = 0
        for chs in runs.values():
            systems = {r["messages"][0]["content"] for ch in chs for r in ch}
            issues = {issue_text(r) for ch in chs for r in ch if issue_text(r) is not None}
            inconsistent += len(systems) > 1 or len(issues) > 1
        n_ids = len({id(r) for r in kept})
        good = inconsistent == 0 and n_ids == len(kept) and len(kept) + dropped == len(recs)
        print(f"{src}: {len(recs)} records -> {len(runs)} runs, {relabeled} relabeled, {dropped} dropped; "
              f"runs with more than one system or issue: {inconsistent} ->", "OK" if good else "FAIL")
        ok &= good
    return ok


if __name__ == "__main__":
    ok = synthetic() & real()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
