"""Census of the teacher trajectories (nebius/SWE-rebench-openhands-trajectories) before designing the converter.

Measures what decides whether behaviour cloning onto our agent is feasible:
  - how many runs are resolved, and how many remain after excluding competition and exam repos
  - tool calls per run (our agent has 28), by action type (bash / editor view / str_replace / create / insert / think)
  - how source files are changed: editor only (convertible to edit-lines exactly) or also by bash (sed -i, redirects, python)
  - scratch files created inside the repo (reproduce scripts) that our agent would write to /tmp instead
  - fix size (files and changed lines in model_patch): the multi-line fixes Gemma is weak at
  - rough length in tokens (chars / 3.5)
Usage: python tools/teacher/census.py PARQUET [--limit N] [--out research/teacher/census.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics as st
from pathlib import Path

import pyarrow.parquet as pq

EXCLUDE_REPOS = {"fastapi/fastapi", "psf/requests", "textualize/rich", "encode/httpx"}
EXCLUDE_NAMES = {"emoji", "isort", "pyparsing"}          # our held-out exam repos
BASH_WRITES = re.compile(r"\bsed\s+-i\b|(?<![<>2&])>(?!&)\s*\S|\btee\b|\bmv\b|\bcp\b|\brm\b|\bpatch\b|\bgit\s+(apply|checkout|stash)|"
                         r"open\([^)]*['\"][wa]['\"]|write_text|\.write\(")


def excluded(repo: str) -> bool:
    r = (repo or "").lower()
    return r in EXCLUDE_REPOS or r.split("/")[-1] in EXCLUDE_NAMES


def patch_stats(p: str):
    files = re.findall(r"^diff --git a/(\S+)", p or "", re.M)
    plus = sum(1 for l in (p or "").splitlines() if l.startswith("+") and not l.startswith("+++"))
    minus = sum(1 for l in (p or "").splitlines() if l.startswith("-") and not l.startswith("---"))
    return files, plus, minus


def is_test(path: str) -> bool:
    return bool(re.search(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$", path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="research/teacher/census.json")
    a = ap.parse_args()
    pf = pq.ParquetFile(a.parquet)
    C = collections.Counter()
    calls_res, chars_res, lines_res, files_res = [], [], [], []
    action_mix = collections.Counter()
    repos_res = collections.Counter()
    budget_fit = collections.Counter()
    n = 0
    for batch in pf.iter_batches(batch_size=256, columns=["repo", "trajectory", "model_patch", "resolved", "exit_status"]):
        for row in batch.to_pylist():
            n += 1
            C["rows"] += 1
            C[f"exit:{row['exit_status']}"] += 1
            res = bool(row["resolved"])
            C["resolved"] += res
            if excluded(row["repo"]):
                C["excluded_repo"] += 1
                C["excluded_repo_resolved"] += res
                continue
            if not res:
                continue
            traj = row["trajectory"] or []
            kinds = collections.Counter()
            bash_writes = editor_creates_scratch = 0
            for m in traj:
                for tc in (m.get("tool_calls") or []):
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"] or "{}")
                    except Exception:
                        args = {}
                        kinds["unparsable_args"] += 1
                    if name == "str_replace_editor":
                        cmd = args.get("command", "?")
                        kinds[f"editor:{cmd}"] += 1
                        if cmd == "create":
                            path = str(args.get("path", ""))
                            files, _, _ = patch_stats(row["model_patch"])
                            rel = path.replace("/workspace/", "").split("/", 1)[-1] if path.startswith("/workspace/") else path
                            if not any(rel.endswith(f) or f.endswith(rel) for f in files):
                                editor_creates_scratch += 1
                    elif name == "execute_bash":
                        kinds["bash"] += 1
                        if BASH_WRITES.search(str(args.get("command", ""))):
                            bash_writes += 1
                    else:
                        kinds[name] += 1
            action_mix.update(kinds)
            n_calls = sum(v for k, v in kinds.items() if k not in ("think", "task_tracker", "finish"))
            files, plus, minus = patch_stats(row["model_patch"])
            src_files = [f for f in files if not is_test(f)]
            chars = sum(len(str(m.get("content") or "")) for m in traj) + sum(
                len(tc["function"]["arguments"] or "") for m in traj for tc in (m.get("tool_calls") or []))
            C["kept_resolved"] += 1
            C["kept_editor_only_edits"] += (bash_writes == 0)
            C["kept_with_scratch_creates"] += (editor_creates_scratch > 0)
            C["patch_touches_tests"] += (len(src_files) < len(files))
            calls_res.append(n_calls)
            chars_res.append(chars)
            lines_res.append(plus + minus)
            files_res.append(len(src_files))
            repos_res[row["repo"]] += 1
            for cap in (20, 28, 40, 60):
                budget_fit[cap] += (n_calls <= cap)
            budget_fit["28_and_editor_only"] += (n_calls <= 28 and bash_writes == 0)
            budget_fit["28_editor_only_<=24k_tok"] += (n_calls <= 28 and bash_writes == 0 and chars / 3.5 <= 24000)
            if a.limit and n >= a.limit:
                break
        if a.limit and n >= a.limit:
            break

    def q(xs):
        xs = sorted(xs)
        return {p: xs[int(p / 100 * (len(xs) - 1))] for p in (10, 25, 50, 75, 90)} if xs else {}

    k = max(C["kept_resolved"], 1)
    lines_b = collections.Counter("1-5" if x <= 5 else "6-30" if x <= 30 else "31+" for x in lines_res)
    out = {
        "counts": dict(C),
        "resolved_rate_all": round(C["resolved"] / max(C["rows"], 1), 3),
        "calls_per_resolved_run": q(calls_res),
        "tokens_per_resolved_run": {p: int(v / 3.5) for p, v in q(chars_res).items()},
        "changed_lines_per_fix": q(lines_res),
        "fix_size_buckets": dict(lines_b),
        "src_files_per_fix": dict(collections.Counter(files_res)),
        "budget_fit_counts": {str(kk): v for kk, v in budget_fit.items()},
        "budget_fit_share": {str(kk): round(v / k, 3) for kk, v in budget_fit.items()},
        "action_mix_per_run": {kk: round(v / k, 2) for kk, v in action_mix.most_common(14)},
        "distinct_repos_resolved": len(repos_res),
        "top_repos": repos_res.most_common(10),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
