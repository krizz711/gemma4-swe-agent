"""Per arm: how often the harness's conversation summary fired inside the agent's budget, and what it cost.

The scorer (HARNESS_README 7.2) and our eval notebooks run ADK's EventsCompactionConfig with token_threshold 14,336 and
event_retention_size 5: before every model call whose context passed 14,336 tokens, Gemma itself is asked to summarize
the older events (thinking on, same budget as the agent), and that call counts against the 8-minute cap. In the v11
medium test this was 1.18 summaries per run, median 34 s each, 10.5% of model time. Earlier reasoning stays in the
prompt, so long thinking fills the context too.

Usage: python tools/compaction_audit.py RUN_DIR [RUN_DIR ...]   (dirs holding calls.jsonl.gz and rows.jsonl)
"""
import collections
import gzip
import json
import statistics as st
import sys

SUMMARY = "The following is a conversation history between a user and an AI"


def main(dirs):
    runs, rows = collections.defaultdict(list), {}
    for d in dirs:
        for line in open(f"{d}/rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            rows[r["run_id"]] = r
        with gzip.open(f"{d}/calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                first_user = next((m for m in c.get("messages") or [] if m.get("role") == "user"), {})
                resp = c.get("response") if isinstance(c.get("response"), dict) else {}
                runs[(c["arm"], c["run_id"])].append(dict(
                    t=c["t_start"], dur=c["dur"] or 0, pt=c.get("prompt_tokens") or 0,
                    summary=str(first_user.get("content", "")).startswith(SUMMARY),
                    tools=[tc["function"]["name"] for tc in resp.get("tool_calls") or []]))
    print(f"{'arm':8s} {'runs':>4s} {'summ/run':>8s} {'0/1/2/3+ runs':>14s} {'s each':>6s} {'share':>6s} "
          f"{'timeouts with 0/1/2+':>21s}")
    for arm in sorted({k[0] for k in runs}):
        keys = [k for k in runs if k[0] == arm]
        counts, cost, model, timeouts = [], [], 0.0, collections.Counter()
        for k in keys:
            cs = sorted(runs[k], key=lambda x: x["t"])
            model += sum(c["dur"] for c in cs)
            done = next((i for i, c in enumerate(cs) if "submit_patch" in c["tools"]), len(cs))
            n = sum(1 for c in cs[:done] if c["summary"])     # after submit_patch the patch is already captured
            cost += [c["dur"] for c in cs[:done] if c["summary"]]
            counts.append(n)
            if "timeout" in str(rows.get(k[1], {}).get("err")).lower():
                timeouts[min(n, 2)] += 1
        hist = collections.Counter(min(n, 3) for n in counts)
        print(f"{arm:8s} {len(keys):4d} {st.mean(counts):8.2f} {'/'.join(str(hist[i]) for i in range(4)):>14s} "
              f"{st.median(cost) if cost else 0:6.0f} {sum(cost) / model:6.1%} "
              f"{'/'.join(str(timeouts[i]) for i in range(3)):>21s}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["C:/dev/g4-rollouts/g4-medium-test-a", "C:/dev/g4-rollouts/g4-medium-test-b"])
