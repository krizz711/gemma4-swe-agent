"""How often did ADK compact the history mid-run? (Then the last request alone misses earlier model turns.)

A run is 'linear' when every request's messages start with the previous request's messages plus its response.
Usage: python tools/train/check_compaction.py research/l2_v2/calls.jsonl.gz [...]
"""
import collections
import gzip
import json
import sys


def sig(m):
    tcs = [(tc.get("function") or {}).get("name") for tc in (m.get("tool_calls") or [])]
    return (m.get("role"), (m.get("content") or "")[:200] if isinstance(m.get("content"), str) else "", tuple(tcs))


def main():
    for path in sys.argv[1:]:
        runs = collections.defaultdict(list)
        for line in gzip.open(path, "rt", encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok") and isinstance(r.get("response"), dict):
                runs[(r.get("arm"), r["task"])].append(r)
        breaks = collections.Counter()
        for key, calls in runs.items():
            calls.sort(key=lambda r: r["t_start"])
            for prev, cur in zip(calls, calls[1:]):
                expect = [sig(m) for m in prev["messages"]] + [sig(prev["response"])]
                got = [sig(m) for m in cur["messages"]][: len(expect)]
                if got != expect:
                    breaks[key] += 1
        n = len(runs)
        print(f"{path}: {n} task-runs; with a history break (compaction): {len(breaks)}; breaks per affected run: "
              f"{sorted(breaks.values(), reverse=True)[:12]}")


if __name__ == "__main__":
    main()
