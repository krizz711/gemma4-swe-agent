"""E1 analysis: what kind of wrong are our wrong patches? Reads the replay notebook's rows (official grader on CPU).

Validity gates, per row:
  gold     the task's gold patch resolved in the same notebook (else the task's environment is suspect)
  faithful the replayed patch has exactly the original run's patch length (else a change outside the replayed edits
           was missed: a script or command wrote a file)
  sanity   recorded-resolved runs must resolve again in replay (reported as a whole)
Category of each failed, valid replay (task-level record with evidence):
  1 new-behaviour  only tests the task's test patch adds or changes (or its FAIL_TO_PASS list) fail
  2 regression     pre-existing tests fail (2a only those, 2b together with new-behaviour tests)
  3 incomplete     the run missed a gold file (category D2) and new-behaviour tests fail
  4 believed       the agent's own last check after its last edit passed (a cross-cut of 1-3, from the trajectory)
  5 environment    collection / import errors that do not touch a file the patch changed, or no failing test was
                   reported although the grader failed
Design-split and held-out results are reported separately; only design-split results may inform a design.

Usage: python tools/research_loop/e1_analyze.py RUN_DIR [--replays research/loop/e1_replays.jsonl]
Writes research/loop/e1_records.jsonl and prints the tables.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
FUNC_CTX = re.compile(r"^@@ [^@]+ @@\s*(?:async\s+)?def\s+(test\w*)")
ADDED_DEF = re.compile(r"^\+\s*(?:async\s+)?def\s+(test\w*)")
CLASS_CTX = re.compile(r"^@@ [^@]+ @@\s*class\s+(\w+)")


def test_patch_names(test_patch: str) -> set[str]:
    """Test function names a test patch adds or changes (from added defs and hunk function context)."""
    names = set()
    for line in (test_patch or "").splitlines():
        for rx in (FUNC_CTX, ADDED_DEF):
            m = rx.match(line)
            if m:
                names.add(m.group(1))
    return names


def node_name(node: str) -> tuple[str, str]:
    """('tests/test_x.py', 'test_name') from a pytest node id 'tests/test_x.py::Class::test_name[param]'."""
    path, _, rest = node.partition("::")
    return path, rest.split("::")[-1].split("[")[0]


def load_tasks():
    tasks = {}
    for p in [os.path.join("C:/dev/g4-dl/comp_tasks", "tasks.jsonl")] + glob.glob("C:/dev/g4-rollouts/*/tasks*.jsonl"):
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8"):
            try:
                t = json.loads(line)
            except ValueError:
                continue
            tid = t.get("instance_id")
            if tid and tid not in tasks and t.get("test_patch"):
                f2p = t.get("FAIL_TO_PASS") if isinstance(t.get("FAIL_TO_PASS"), list) else []
                tasks[tid] = dict(new=test_patch_names(t["test_patch"]), f2p={node_name(x)[1] for x in f2p},
                                  test_files={l[6:].strip() for l in t["test_patch"].splitlines() if l.startswith("+++ b/")},
                                  gold_files=set())
    return tasks


def categorize(row: dict, task: dict) -> tuple[str, dict]:
    failed = [x.split(" ", 1)[1] for x in row.get("failed_tests") or [] if " " in x]
    names = [node_name(x)[1] for x in failed]
    new = task["new"] | task["f2p"]
    ev = dict(failed=failed[:12], new_tests=sorted(new)[:12])
    if not failed:
        tail = row.get("test_tail", "")
        ev["tail"] = tail[-300:]
        return "5 environment (no failing test reported)", ev
    errs = [x for x in row.get("failed_tests") or [] if x.startswith("ERROR")]
    if errs and len(errs) == len(failed) and not any(n in new for n in names):
        return "5 environment (collection errors outside the new tests)", ev
    is_new = [n in new for n in names]
    if all(is_new):
        return ("3 incomplete multi-file" if row.get("category") == "D2" else "1 new behaviour wrong/missing"), ev
    if any(is_new):
        return "2b regression + new behaviour", ev
    return "2a regression only", ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--replays", default=os.path.join(ROOT, "research", "loop", "e1_replays.jsonl"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.run_dir, "rows.jsonl"), encoding="utf-8") if l.strip()]
    bench = {json.loads(l)["task"]: json.loads(l) for l in open(os.path.join(ROOT, "research", "splits", "hm_benchmark.jsonl"))}
    tasks = load_tasks()
    gold_ok = {r["task"]: bool(r.get("resolved")) for r in rows if r.get("kind") == "gold"}
    reps = [r for r in rows if r.get("kind") == "replay"]
    print(f"rows {len(rows)}: gold {len(gold_ok)} (resolved {sum(gold_ok.values())}), replays {len(reps)}, "
          f"crashes {sum(1 for r in rows if r.get('crash'))}")
    sanity = [r for r in reps if r.get("orig_resolved")]
    s_ok = sum(1 for r in sanity if r.get("resolved"))
    s_faith = sum(1 for r in sanity if len(r.get("patch") or "") == r.get("orig_patch_chars"))
    print(f"sanity: {s_ok}/{len(sanity)} recorded-resolved runs resolve again; {s_faith}/{len(sanity)} exact patch length")
    records, cats = [], collections.defaultdict(collections.Counter)
    invalid = collections.Counter()
    for r in reps:
        if r.get("orig_resolved"):
            continue
        b = bench.get(r["task"], {})
        split = b.get("split", "not in benchmark")
        rec = dict(task=r["task"], band=r.get("band"), split=split, archive=r.get("archive"), arm=r.get("arm"),
                   rep_id=r.get("rep_id"), orig_category=r.get("category"), patch=r.get("patch", ""),
                   replay_resolved=bool(r.get("resolved")), exit=r.get("exit"), failed_tests=r.get("failed_tests"),
                   own_check_passed=(r.get("checks_after_last_edit") or 0) > 0 and r.get("last_check_failed") is False,
                   vague=r.get("vague"))
        if r.get("crash"):
            rec["e1_category"] = "invalid: notebook crash"
        elif not gold_ok.get(r["task"]):
            rec["e1_category"] = "invalid: gold patch fails in this environment"
        elif len(r.get("patch") or "") != r.get("orig_patch_chars"):
            rec["e1_category"] = "invalid: replay not faithful (patch length differs)"
        elif r.get("resolved"):
            rec["e1_category"] = "5 environment (resolved in replay, failed originally)"
        else:
            rec["e1_category"], rec["evidence"] = categorize(r, tasks.get(r["task"], dict(new=set(), f2p=set())))
        if rec["e1_category"].startswith("invalid"):
            invalid[rec["e1_category"]] += 1
        records.append(rec)
        for key in ("all", split, f"{split}/{rec['band']}"):
            cats[key][rec["e1_category"]] += 1
    out = os.path.join(ROOT, "research", "loop", "e1_records.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"failed replays: {len(records)}; invalid {sum(invalid.values())}: {dict(invalid)}")
    for key in ("all", "design", "design/hard", "design/medium", "heldout", "not in benchmark"):
        c = cats.get(key)
        if not c:
            continue
        valid = {k: v for k, v in c.items() if not k.startswith("invalid")}
        n = sum(valid.values())
        print(f"\n== {key}: {n} valid failed replays")
        for k, v in sorted(valid.items()):
            print(f"   {k:55s} {v:4d}  {v / max(n, 1):5.0%}")
    believed = [r for r in records if not r["e1_category"].startswith(("invalid", "5"))]
    for k in sorted({r["e1_category"] for r in believed}):
        sub = [r for r in believed if r["e1_category"] == k]
        print(f"   own check passed within '{k}': {sum(r['own_check_passed'] for r in sub)}/{len(sub)}")
    print("wrote", out)


if __name__ == "__main__":
    main()
