"""Exact scorer-side formats used when converting teacher runs into our agent's conversations.

Every string here is copied from, or validated against, recorded v8 requests (research/*/calls.jsonl.gz):
  - the workspace tree the harness puts in the first user message
  - tool result envelopes: run_command ok/error, skill scripts, submit_patch
  - `nl -ba` read output
"""
from __future__ import annotations

import json
import re

STDOUT_LIMIT = 5000                      # harness max_stdout_chars


def tree_sort_key(path: str):
    """`sort` in the sandbox orders like glibc en_US collation: case and punctuation are ignored first.
    Validated against the recorded fastapi_9425 prompt (tools/teacher/test_scorer_format.py)."""
    return (re.sub(r"[^a-z0-9]", "", path.lower()), path.lower(), path)


def workspace_tree(paths: list[str], dirs: set[str] | None = None) -> str:
    """Emulate `find . -maxdepth 3 -not -path "./.git/*" -not -name "*.pyc" -not -name "__pycache__" | sort | head -150`
    on the snapshot the harness builds: no "." line and no hidden entries (as in recorded prompts).
    paths: repo-relative file paths. dirs: repo-relative directories (derived from paths when None)."""
    if dirs is None:
        dirs = {"/".join(p.split("/")[:i]) for p in paths for i in range(1, p.count("/") + 1)}
    entries = set()
    for p in list(paths) + list(dirs):
        parts = p.split("/")
        if len(parts) > 3 or any(x.startswith(".") for x in parts):
            continue
        if parts[-1].endswith(".pyc") or "__pycache__" in parts:
            continue
        entries.add("./" + p)
    return "\n".join(sorted(entries, key=tree_sort_key)[:150])


def run_ok(stdout: str, stderr: str = "") -> str:
    return json.dumps({"status": "ok", "stdout": stdout[:STDOUT_LIMIT], "stderr": stderr[:STDOUT_LIMIT], "exit_code": 0},
                      ensure_ascii=False)


def run_error(stdout: str, stderr: str, code: int) -> str:
    return json.dumps({"status": "error", "error_type": "CommandError",
                       "error_message": (stderr or stdout)[:STDOUT_LIMIT],
                       "details": {"stdout": stdout[:STDOUT_LIMIT], "stderr": stderr[:STDOUT_LIMIT], "exit_code": code}},
                      ensure_ascii=False)


def skill_result(skill: str, script: str, stdout: str, stderr: str = "") -> str:
    status = "success" if not stderr else ("warning" if stdout else "error")
    return json.dumps({"skill_name": skill, "file_path": script, "stdout": stdout, "stderr": stderr, "status": status},
                      ensure_ascii=False)


def submit_result(patch: str) -> str:
    return json.dumps({"status": "ok", "patch_size": len(patch), "files_changed": patch.count("diff --git")})


def nl_ba(lines: list[str], a: int, b: int) -> str:
    """Output of `nl -ba FILE | sed -n 'A,Bp'`: 6-wide right-aligned numbers, a tab, the line."""
    a, b = max(1, a), min(b, len(lines))
    return "".join(f"{i:>6}\t{lines[i - 1]}\n" for i in range(a, b + 1))
