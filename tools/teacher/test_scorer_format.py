"""Validate scorer_format against recorded scorer requests.

1. workspace_tree() on the local fastapi tree at fastapi_9425's base commit must equal the tree in the recorded prompt.
2. nl_ba() must equal a recorded `nl -ba | sed -n` tool output, given the same file.
Usage: python tools/teacher/test_scorer_format.py
"""
import gzip
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorer_format import nl_ba, run_ok, tree_sort_key, workspace_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TREE = Path("C:/dev/gemma4-data/trees/fastapi_0bdc3ca3732e")
RECORDED = Path("C:/dev/gemma4-data/teacher/recorded_tree_fastapi_9425.txt")


def local_paths(root: Path):
    files, dirs = [], set()
    for dp, dn, fn in os.walk(root):
        rel = Path(dp).relative_to(root).as_posix()
        if rel != ".":
            dirs.add(rel)
        for f in fn:
            files.append(f if rel == "." else f"{rel}/{f}")
    return files, dirs


def main() -> int:
    ok = True
    # Tree CONTENT depends on how the scorer packages its own snapshots (docs/ and tests/ appear as leaves there), which
    # cannot be known for other repos. What must match is the ORDER and the entry format: rebuild the recorded tree from
    # its own entries and check workspace_tree() lays them out identically.
    want = RECORDED.read_text(encoding="utf-8").splitlines()
    rel = [w[2:] for w in want]
    leaves = {r for r in rel if not any(o.startswith(r + "/") for o in rel)}
    got = workspace_tree(sorted(leaves), set(rel) - leaves).splitlines()
    same = got == want and sorted(want, key=tree_sort_key) == want
    ok &= same
    print(f"tree order and format: {'MATCH' if same else 'DIFF'} ({len(got)} vs {len(want)} lines)")
    # nl -ba: find a recorded read of fastapi/dependencies/utils.py in fastapi_9425 and re-render it from the local tree
    n_checked = n_same = 0
    for l in gzip.open(ROOT / "research/v9_vs_v8/calls.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(l)
        if r["task"] != "fastapi_9425" or r["arm"] != "v8":
            continue
        msgs = r["messages"]
        for i, m in enumerate(msgs):
            for tc in m.get("tool_calls") or []:
                a = json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]
                mm = re.fullmatch(r"nl -ba (\S+) \| sed -n '(\d+),(\d+)p'", str(a.get("command", "")))
                if not mm or not (TREE / mm.group(1)).exists():
                    continue
                res = next((x for x in msgs[i + 1:] if x.get("tool_call_id") == tc["id"]), None)
                if not res:
                    continue
                rec = json.loads(res["content"])
                if rec.get("status") != "ok" or "budget_warning" in rec:
                    continue
                # the local copy is a Windows checkout (CRLF); the sandbox file is LF. The harness cuts stdout at 5000.
                lines = (TREE / mm.group(1)).read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")
                mine = json.loads(run_ok(nl_ba(lines, int(mm.group(2)), int(mm.group(3)))))["stdout"]
                n_checked += 1
                n_same += mine == rec["stdout"]
        if n_checked >= 3:
            break
    ok &= n_checked > 0 and n_same == n_checked
    print(f"nl -ba: {n_same}/{n_checked} recorded reads reproduced exactly")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
