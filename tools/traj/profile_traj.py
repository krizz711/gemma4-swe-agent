"""Profile an OpenHands trajectory parquet (Nebius SWE-rebench or NVIDIA SWE-Hero), streaming in batches.

Reports tool usage, length, and how many resolved trajectories fit our budget (28 calls, 32k context), counting
only calls that map onto our tools (think / task_tracker become thought text).
Usage: python -I tools/traj/profile_traj.py <file.parquet> [--show]
"""
import collections
import json
import sys

import pyarrow.parquet as pq

FOLD = {"think", "task_tracker"}
path = sys.argv[1]
show = "--show" in sys.argv
pf = pq.ParquetFile(path)
cols = pf.schema_arrow.names
print("columns:", cols, "| rows:", pf.metadata.num_rows)
resolved_known = "resolved" in cols
want = [c for c in ("repo", "trajectory", "resolved") if c in cols]

tools, str_cmds, repos = collections.Counter(), collections.Counter(), collections.Counter()
calls_all, real, n_rows, n_res = [], [], 0, 0
for batch in pf.iter_batches(batch_size=256, columns=want):
    for row in batch.to_pylist():
        n_rows += 1
        res = (row.get("resolved") == 1) if resolved_known else True
        n_res += res
        k_all = k_map = 0
        chars = 0
        for m in row["trajectory"]:
            chars += len(m.get("content") or "")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name")
                args = fn.get("arguments") or ""
                chars += len(args)
                tools[name] += 1
                k_all += 1
                k_map += name not in FOLD
                if name == "str_replace_editor":
                    try:
                        str_cmds[json.loads(args).get("command")] += 1
                    except Exception:
                        str_cmds["<bad json>"] += 1
        calls_all.append(k_all)
        if res:
            real.append((k_map, chars / 3.5, row["repo"]))
            repos[row["repo"]] += 1
        if show and n_rows == 1:
            for m in row["trajectory"][:5]:
                print(f"--- {m['role']}: {(m.get('content') or '')[:500]!r}")

calls_all.sort()
q = lambda xs, p: xs[int(p * (len(xs) - 1))]
print(f"rows {n_rows}, resolved {n_res}")
print("tool calls per trajectory (all): median", q(calls_all, .5), "p10", q(calls_all, .1), "p25", q(calls_all, .25))
print("tools:", tools.most_common())
print("str_replace_editor commands:", str_cmds.most_common())
for cap in (20, 28, 35, 45):
    ok = [x for x in real if x[0] <= cap]
    print(f"resolved with <= {cap} mappable calls: {len(ok)} of {len(real)}; of those <= 24k tokens: "
          f"{sum(1 for x in ok if x[1] <= 24000)} (repos {len({x[2] for x in ok if x[1] <= 24000})})")
