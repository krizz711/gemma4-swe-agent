"""render_ids (contents as text parts, as vLLM templates them) reproduces the server's prompt exactly.

1. Server truth: every recorded agent request (summary calls excluded) is rendered with add_generation_prompt and
   compared with the prompt_tokens vLLM reported for it. render_ids must match all of them; the old plain-string
   render must be exactly one token short on all of them (the bug this fixes).
2. Training effect: for recorded segments and converted teacher conversations, the new ids are the old ids with ONE
   token inserted (the space before the first <|tool>declaration), and the loss mask is the old mask with a 0 at that
   position: no supervised token is added, lost or moved.
Usage: python tools/train/test_served_render.py [N_CALLS_PER_SOURCE]
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from render_sft import (final_conversation, is_summary_call, load_tokenizer, loss_mask,  # noqa: E402
                        parse_args_to_dicts, render_ids, segments)

SOURCES = [ROOT / "research/exam_v10_v8/calls.jsonl.gz", ROOT / "research/g4-rollout-v8-r2/calls.jsonl.gz",
           ROOT / "research/v9_vs_v8/calls.jsonl.gz"]
CONVERTED = ROOT / "research/teacher/converted_v11.jsonl"
TOOLS_V8 = ROOT / "research/teacher/v8_tools.json"


def plain_ids(tok, tmpl, msgs, tools, gen):
    text = tok.apply_chat_template(parse_args_to_dicts(msgs), tools=tools, chat_template=tmpl,
                                   add_generation_prompt=gen, tokenize=False, enable_thinking=True)
    return tok("<bos>" + text, add_special_tokens=False)["input_ids"]


def one_insert(old, new, tok):
    """Index of the single token `new` has in addition to `old`, or None if they differ in any other way."""
    if len(new) != len(old) + 1:
        return None
    i = next((k for k in range(len(old)) if old[k] != new[k]), len(old))
    return i if new[i + 1:] == old[i:] else None


def main() -> int:
    n_calls = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    tok, tmpl = load_tokenizer()
    tool_open = tok.convert_tokens_to_ids("<|tool>")
    ok = True

    # 1. server truth
    exact = short_by_one = total = 0
    misses = []
    runs = {}
    for src in SOURCES:
        # Tools are recorded once per run, and the recorder's arm/task labels are wrong on ~1% of records under
        # parallel workers (render_sft.clean_runs). Key the tool list by the request's own system message instead:
        # the system message identifies the bundle, and the bundle fixes the tool list.
        tools_by_system, seen = {}, 0
        recs = [json.loads(line) for line in gzip.open(src, "rt", encoding="utf-8")]
        for r in recs:
            if r.get("tools") and r.get("messages") and r["messages"][0].get("role") == "system":
                tools_by_system.setdefault(r["messages"][0]["content"], r["tools"])
        for r in recs:
            key = (r.get("arm"), r.get("task"))
            sys_text = r["messages"][0].get("content") if r.get("messages") else None
            tools = tools_by_system.get(sys_text)
            if r.get("ok") and isinstance(r.get("response"), dict) and r.get("task"):
                runs.setdefault((src.name,) + key, []).append(dict(r, tools=tools))
            if seen >= n_calls or not r.get("prompt_tokens") or is_summary_call(r) or tools is None:
                continue
            seen += 1
            total += 1
            new = len(render_ids(tok, tmpl, r["messages"], tools, add_generation_prompt=True))
            old = len(plain_ids(tok, tmpl, r["messages"], tools, True))
            exact += new == r["prompt_tokens"]
            short_by_one += old == r["prompt_tokens"] - 1
            if new != r["prompt_tokens"]:
                misses.append((src.parent.name, r.get("task"), new - r["prompt_tokens"]))
    print(f"server truth: {exact}/{total} exact with render_ids; plain-string render one short on {short_by_one}/{total}")
    for m in misses[:10]:
        print("  miss", m)
    ok &= total >= 500 and exact == total and short_by_one == total

    # 2. training effect: recorded segments (with each run's own tools) and converted teacher conversations
    checked = bad = 0
    for key in sorted(runs, key=str)[:60]:
        calls = sorted(runs[key], key=lambda r: r["t_start"])
        tools = next((c["tools"] for c in calls if c["tools"]), None)
        if tools is None or any(is_summary_call(c) for c in calls[:1]):
            continue
        for rec, n in segments([c for c in calls if not is_summary_call(c)]):
            conv = final_conversation(rec)
            pairs = [(plain_ids(tok, tmpl, conv, tools, False), render_ids(tok, tmpl, conv, tools))]
            for old, new in pairs:
                checked += 1
                i = one_insert(old, new, tok)
                good = (i is not None and new[i + 1] == tool_open and tok.convert_ids_to_tokens(new[i]) == "▁"
                        and loss_mask(new, tok, last_k=n) == loss_mask(old, tok, last_k=n)[:i] + [0] + loss_mask(old, tok, last_k=n)[i:])
                bad += not good
    tools_v8 = json.load(open(TOOLS_V8))
    for line in list(open(CONVERTED, encoding="utf-8"))[:150]:
        c = json.loads(line)
        conv = [{k: v for k, v in m.items() if k != "reasoning_source"} for m in c["messages"]]
        old, new = plain_ids(tok, tmpl, conv, tools_v8, False), render_ids(tok, tmpl, conv, tools_v8)
        checked += 1
        i = one_insert(old, new, tok)
        good = (i is not None and new[i + 1] == tool_open and tok.convert_ids_to_tokens(new[i]) == "▁"
                and loss_mask(new, tok) == loss_mask(old, tok)[:i] + [0] + loss_mask(old, tok)[i:])
        bad += not good
    print(f"training effect: {checked} renders; {bad} differ in any way other than one masked space before <|tool>")
    ok &= checked >= 250 and bad == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
