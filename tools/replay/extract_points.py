"""Extract hesitation decision points from recorded runs, for the nudge-replay experiment.

A decision point is one recorded model request where the run had already READ the region the gold fix belongs in,
had not yet landed a successful edit, and the model's original answer was again not an edit (it kept exploring).
Each point keeps the exact request (messages, tools) so a GPU notebook can re-ask the model with and without a
supervisor line appended to the last tool output, and count how often the next call becomes an edit.

Usage: python tools/replay/extract_points.py OUT.jsonl ARM:DIR [ARM:DIR ...]   (at most 3 points per run)
"""
from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_stages import TASKS, classify, gold_hunks, overlaps  # noqa: E402

FAIL_MARKS = ("not present", "NOT APPLIED", "REFUSED", "old_string not found", "No such file", "Bad range",
              "INVALID_ARGUMENTS")


def runs_of(arm, d):
    """-> {task: [record, ...]} in call order, summariser calls dropped; plus the tools list of the arm."""
    per, tools = collections.defaultdict(list), None
    for l in gzip.open(Path(d) / "calls.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(l)
        if r.get("arm") != arm or not r.get("task") or not r.get("ok"):
            continue
        tools = tools or r.get("tools")
        msgs = r.get("messages") or []
        if any("conversation history" in str(m.get("content", ""))[:200] for m in msgs[:2]):
            continue
        per[r["task"]].append(r)
    return per, tools


def main():
    out, specs = Path(sys.argv[1]), sys.argv[2:]
    pts, stats = [], collections.Counter()
    for spec in specs:
        arm, d = spec.split(":", 1)
        rows = {r["id"]: r for r in map(json.loads, (Path(d) / "rows.jsonl").read_text().splitlines()) if r and r.get("arm") == arm}
        per, tools = runs_of(arm, d)
        if not tools:
            print(f"{spec}: no tools recorded, skipped"); continue
        for task, recs in per.items():
            if task not in TASKS or task not in rows:
                continue
            hunks = gold_hunks(TASKS[task]["patch"])
            results = {}
            for r in recs:
                for m in r["messages"]:
                    if m.get("role") == "tool":
                        results[m.get("tool_call_id")] = str(m.get("content"))
            n_call, seen_at, edited, reads, searches = 0, None, False, collections.Counter(), 0
            eligible = []
            for j, r in enumerate(recs):
                calls = (r.get("response") or {}).get("tool_calls") or []
                parsed = []
                for t in calls:
                    try:
                        a = json.loads(t["function"]["arguments"])
                    except Exception:
                        a = {}
                    parsed.append((t.get("id"), t["function"]["name"], a))
                stg0 = classify(parsed[0][1], parsed[0][2])[0] if parsed else "O"
                last = r["messages"][-1] if r["messages"] else {}
                if (seen_at is not None and not edited and n_call - seen_at >= 2 and stg0 != "E"
                        and last.get("role") == "tool"):
                    lr = max(reads.items(), key=lambda kv: kv[1])[0] if reads else None
                    eligible.append(dict(j=j, n_call=n_call, since=n_call - seen_at, reads=sum(reads.values()),
                                         searches=searches, most_read=lr, orig_stage=stg0))
                for cid, name, a in parsed:
                    n_call += 1
                    stg, f, rng = classify(name, a)
                    ok = not any(k in results.get(cid, "") for k in FAIL_MARKS)
                    if stg == "R" and f:
                        key = (f, int(rng[0]) if rng and rng[0] else None, int(rng[1]) if rng and rng[1] else None)
                        reads[key] += 1
                        if f in hunks and (rng is None or overlaps(rng, hunks[f])) and seen_at is None:
                            seen_at = n_call
                    if stg == "S":
                        searches += 1
                    if stg == "E" and ok:
                        edited = True
            if not eligible:
                continue
            pick = [eligible[0]] if len(eligible) < 3 else [eligible[0], eligible[len(eligible) // 2], eligible[-1]]
            if len(eligible) == 2:
                pick = eligible
            solved = bool(rows[task]["resolved"])
            stats["runs_solved" if solved else "runs_failed"] += 1
            for e in pick:
                r = recs[e["j"]]
                pts.append(dict(pid=f"{arm}|{Path(d).name}|{task}|{e['j']}", arm=arm, src=Path(d).name, task=task,
                                solved=solved, n_call=e["n_call"], since=e["since"], reads=e["reads"],
                                searches=e["searches"], most_read=e["most_read"], orig_stage=e["orig_stage"],
                                gold={f: v for f, v in hunks.items()}, messages=r["messages"], tools=tools))
                stats["points_solved" if solved else "points_failed"] += 1
    with out.open("w", encoding="utf-8") as fh:
        for p in pts:
            fh.write(json.dumps(p) + "\n")
    print(dict(stats), f"-> {out} ({out.stat().st_size // 2**20} MB)")


if __name__ == "__main__":
    main()
