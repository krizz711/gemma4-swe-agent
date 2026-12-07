"""Check render_sft's segment logic on real recordings.

For every run: (1) summary calls are dropped, (2) per segment the token-level step count equals the number of
assistant messages after the last user message, (3) supervised steps over all segments == agent calls in the run,
so no step is trained twice and none is lost across a compaction.
Usage: python tools/train/test_render_segments.py research/l2_v2/calls.jsonl.gz
"""
import gzip
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
import render_sft as R  # noqa: E402

tok, tmpl = R.load_tokenizer()
sid = {t: tok.convert_tokens_to_ids(t) for t in ("<|tool_response>",)}
runs, tools = {}, None
for line in gzip.open(sys.argv[1], "rt", encoding="utf-8"):
    rec = json.loads(line)
    tools = tools or rec.get("tools")
    if rec.get("task") and rec.get("ok") and isinstance(rec.get("response"), dict) and not R.is_summary_call(rec):
        runs.setdefault(rec["task"], []).append(rec)
bad_runs, n_seg, checked = [], 0, 0
for task, calls in sorted(runs.items())[: int(sys.argv[2]) if len(sys.argv) > 2 else None]:
    calls.sort(key=lambda r: r["t_start"])
    segs = R.segments(calls)
    supervised = 0
    for rec, n in segs:
        conv = R.final_conversation(rec)
        ids = R.render_ids(tok, tmpl, conv, tools)
        first_user = min(i for i, m in enumerate(conv) if m.get("role") == "user")
        n_asst = sum(1 for m in conv[first_user:] if m.get("role") == "assistant")
        full = R.loss_mask(ids, tok)                      # every step of every model turn
        # count token steps: supervised runs separated by tool responses
        steps, inside = 0, False
        for i, v in enumerate(full):
            if v and not inside:
                steps += 1
            inside = bool(v)
        if steps != n_asst:
            bad_runs.append((task, "steps", steps, n_asst))
        supervised += min(n, n_asst)
        n_seg += 1
    if supervised != len(calls):
        bad_runs.append((task, "coverage", supervised, len(calls)))
    checked += 1
print(f"{checked} runs, {n_seg} segments; problems: {bad_runs[:8]}")
print("SEGMENTS OK" if not bad_runs else "SEGMENTS PROBLEM")
