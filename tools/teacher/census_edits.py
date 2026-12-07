"""Second census: how the teacher's resolved runs reach their SOURCE fix (scratch scripts and tests excluded).

For each resolved, non-excluded run:
  - source files of the fix: files in model_patch that existed before (not created) and are not tests
  - source-only changed lines (the repair size Gemma must produce)
  - call index of the first editor edit on a fix file, and the number of editor edits on fix files
  - how many of the run's calls are reads/searches that touched a fix file before that first edit ("useful" exploration)
  - whether every change to fix files came through str_replace_editor (str_replace/insert/create), i.e. replayable
Usage: python tools/teacher/census_edits.py PARQUET [--limit N] [--out research/teacher/census_edits.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from census import BASH_WRITES, excluded, is_test


def fix_files(patch: str):
    """-> {path: (n_plus, n_minus)} for modified (not newly created) non-test files."""
    out, cur, new = {}, None, False
    for line in (patch or "").splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
        if m:
            cur, new = m.group(2), False
            continue
        if line.startswith("new file mode") or line.startswith("--- /dev/null"):
            new = True
        if cur is None or new or is_test(cur):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            out.setdefault(cur, [0, 0])[0] += 1
        elif line.startswith("-") and not line.startswith("---"):
            out.setdefault(cur, [0, 0])[1] += 1
    return out


def rel(path: str) -> str:
    p = str(path or "")
    p = re.sub(r"^/workspace/[^/]+/", "", p)       # OpenHands mounts the repo at /workspace/<name>/
    return p.lstrip("./")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="research/teacher/census_edits.json")
    a = ap.parse_args()
    pf = pq.ParquetFile(a.parquet)
    rows = []
    n = 0
    for batch in pf.iter_batches(batch_size=256, columns=["repo", "trajectory", "model_patch", "resolved"]):
        for row in batch.to_pylist():
            n += 1
            if a.limit and n > a.limit:
                break
            if not row["resolved"] or excluded(row["repo"]):
                continue
            ff = fix_files(row["model_patch"])
            if not ff:
                continue
            k, first_edit, n_edits, reads_before, bash_touch, other_before = 0, None, 0, 0, 0, 0
            for m in row["trajectory"] or []:
                for tc in (m.get("tool_calls") or []):
                    name = tc["function"]["name"]
                    if name in ("think", "task_tracker", "finish"):
                        continue
                    k += 1
                    try:
                        args = json.loads(tc["function"]["arguments"] or "{}")
                    except Exception:
                        args = {}
                    if name == "str_replace_editor":
                        p = rel(args.get("path", ""))
                        hit = any(p == f or p.endswith("/" + f) or f.endswith(p) for f in ff) if p else False
                        if args.get("command") in ("str_replace", "insert", "create") and hit:
                            n_edits += 1
                            first_edit = first_edit or k
                        elif first_edit is None:
                            reads_before += hit
                            other_before += not hit
                    elif name == "execute_bash":
                        c = str(args.get("command", ""))
                        if BASH_WRITES.search(c) and any(f.split("/")[-1] in c for f in ff):
                            bash_touch += 1
                        if first_edit is None:
                            other_before += 1
            plus = sum(v[0] for v in ff.values())
            minus = sum(v[1] for v in ff.values())
            rows.append(dict(calls=k, first_edit=first_edit, n_edits=n_edits, reads_fix_before=reads_before,
                             other_before=other_before, files=len(ff), lines=plus + minus, bash_touch=bash_touch))
        if a.limit and n > a.limit:
            break

    def q(xs):
        xs = sorted(x for x in xs if x is not None)
        return {p: xs[int(p / 100 * (len(xs) - 1))] for p in (10, 25, 50, 75, 90)} if xs else {}

    N = len(rows)
    out = {
        "resolved_runs_with_source_fix": N,
        "first_source_edit_call": q([r["first_edit"] for r in rows]),
        "no_editor_edit_on_fix_files": sum(r["first_edit"] is None for r in rows),
        "fix_files_also_changed_by_bash": sum(r["bash_touch"] > 0 for r in rows),
        "source_lines_changed": q([r["lines"] for r in rows]),
        "source_size_buckets": dict(collections.Counter("1-5" if r["lines"] <= 5 else "6-30" if r["lines"] <= 30
                                                        else "31-100" if r["lines"] <= 100 else "101+" for r in rows)),
        "source_files": dict(sorted(collections.Counter(min(r["files"], 6) for r in rows).items())),
        "editor_edits_on_fix_files": q([r["n_edits"] for r in rows]),
        "reads_of_fix_files_before_first_edit": q([r["reads_fix_before"] for r in rows]),
        "other_calls_before_first_edit": q([r["other_before"] for r in rows]),
        "replayable_editor_only_and_<=100_lines": sum(r["first_edit"] is not None and r["bash_touch"] == 0
                                                     and r["lines"] <= 100 for r in rows),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
