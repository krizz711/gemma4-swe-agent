"""Where does the agent's context go? Characters of tool output per tool (and per skill), from recorded calls.

Compaction fires around 14k tokens and replaces the issue with a summary, so big outputs bring it forward.
Usage: python tools/context_budget.py research/l2_v2/calls.jsonl.gz
"""
import collections
import gzip
import json
import sys

per_tool, n_tool = collections.Counter(), collections.Counter()
sizes = collections.defaultdict(list)
for path in sys.argv[1:]:
    seen = set()
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        name_of = {}
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = fn.get("name")
                    if name == "run_skill_script":
                        try:
                            a = fn.get("arguments")
                            a = json.loads(a) if isinstance(a, str) else a
                            name = f"skill:{a.get('skill_name')}"
                        except Exception:
                            pass
                    name_of[tc.get("id")] = name
            elif m.get("role") == "tool" and m.get("tool_call_id") not in seen:
                seen.add(m.get("tool_call_id"))
                name = name_of.get(m.get("tool_call_id"), "?")
                c = len(str(m.get("content") or ""))
                per_tool[name] += c
                n_tool[name] += 1
                sizes[name].append(c)
tot = sum(per_tool.values())
print(f"total tool-output chars {tot:,} (~{tot // 4:,} tokens)")
for name, c in per_tool.most_common():
    s = sorted(sizes[name])
    print(f"  {name:22s} {c / tot:6.1%}  calls {n_tool[name]:4d}  median {s[len(s) // 2]:6,}  p90 {s[int(.9 * (len(s) - 1))]:6,} chars")
