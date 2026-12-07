"""How many Open-SWE-Traces trajectories survive each rule of a 1:1 conversion to our tools (no conversion yet).

Rules, in order (a run failing one is counted there and not checked further):
  python + resolved, eval repos excluded | <= MAX_CALLS tool calls | no turn with parallel tool calls |
  no shell command that writes a repo file (we replay edits from the editor only) |
  editor edits only files of the final patch, never tests | approx tokens <= MAX_TOKENS after the harness's 5000-char
  output cut | share of tool steps with written reasoning >= MIN_REASONED
Usage: python tools/teacher/opentraces_funnel.py SHARD.parquet [...]
"""
import collections
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from census import BASH_WRITES, excluded  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
MAX_CALLS, MAX_TOKENS, MIN_REASONED, CUT = 28, 16384, 0.75, 5000
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def patch_files(patch):
    return set(re.findall(r"^\+\+\+ b/(\S+)", patch or "", re.M))


def funnel(rows):
    C = collections.Counter()
    kept = []
    for r in rows:
        if (r["language"] or "").lower() not in ("python", "py") or r["resolved"] != 1 or excluded(r["repo"]):
            continue
        C["0 python resolved, not eval repo"] += 1
        msgs = r["messages"]
        asst = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
        calls = [tc for m in asst for tc in m["tool_calls"]]
        if len(calls) > MAX_CALLS:
            continue
        C[f"1 <= {MAX_CALLS} calls"] += 1
        if any(len(m["tool_calls"]) > 1 for m in asst):
            continue
        C["2 no parallel calls"] += 1
        meta = r.get("metadata") or {}
        files = patch_files((meta.get("model_patch") or {}).get("patch"))
        ok = True
        for tc in calls:
            fn = tc["function"]
            try:
                a = json.loads(fn["arguments"])
            except Exception:
                ok = False
                break
            # Shell writes are NOT pre-filtered: BASH_WRITES (written for the nebius teacher) flags DeepSeek's
            # `rm -f /tmp/repro.py` cleanups, balanced `git stash ... git stash pop` checks and `>` inside
            # `python -c` code. The converter's round trip (replayed editor edits == model_patch) rejects any run
            # whose shell commands really changed a patch file.
            if fn["name"] == "str_replace_editor" and a.get("command") in ("str_replace", "insert", "create"):
                rel = re.sub(r"^/workspace/[^/]+/", "", str(a.get("path", "")))
                if TEST_PATH.search(rel) or rel not in files:
                    ok = False
                    break
        if not ok:
            continue
        C["3 editor edits only patch files, never tests"] += 1
        chars = 0
        for m in msgs[2:]:                                  # system + user are replaced by ours
            if m["role"] == "tool":
                chars += min(len(m.get("content") or ""), CUT)
            else:
                chars += len(m.get("reasoning_content") or "") + len(m.get("content") or "")
                chars += sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls") or [])
        if chars / 3.3 + 4500 > MAX_TOKENS:                 # + our system prompt, task prompt and tool schemas
            continue
        C[f"4 fits ~{MAX_TOKENS} tokens"] += 1
        reasoned = sum(1 for m in asst if (m.get("reasoning_content") or "").strip())
        if reasoned / max(len(asst), 1) < MIN_REASONED:
            continue
        C[f"5 >= {MIN_REASONED:.0%} of steps reasoned"] += 1
        kept.append(r)
    return C, kept


def main():
    total = collections.Counter()
    steps = 0
    for f in sys.argv[1:]:
        rows = pq.read_table(f).to_pylist()
        C, kept = funnel(rows)
        total.update(C)
        steps += sum(1 for r in kept for m in r["messages"] if m["role"] == "assistant" and m.get("tool_calls"))
    for k in sorted(total):
        print(f"  {k:55s} {total[k]}")
    print(f"  tool steps in the kept runs: {steps}")


if __name__ == "__main__":
    main()
