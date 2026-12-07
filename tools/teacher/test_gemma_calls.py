"""gemma_calls.parse_call is the exact inverse of the chat template's tool-call rendering.

Round trip: every tool call of the converted teacher conversations and of recorded Gemma runs is rendered by the
served chat template, cut out of the rendered text, parsed, and compared with the original call (name and arguments).
Plus malformed inputs that must give None, never a wrong call.
Usage: python tools/teacher/test_gemma_calls.py
"""
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "train"))
from gemma_calls import parse_call  # noqa: E402
from render_sft import as_served, load_tokenizer  # noqa: E402

CALL_RE = re.compile(r"<\|tool_call>(.*?)<tool_call\|>", re.S)


def calls_of(msgs):
    out = []
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            a = tc["function"]["arguments"]
            out.append({"name": tc["function"]["name"], "arguments": json.loads(a) if isinstance(a, str) else a})
    return out


def main() -> int:
    tok, tmpl = load_tokenizer()
    tools = json.load(open(ROOT / "research/teacher/v8_tools.json"))
    convs = [json.loads(l)["messages"] for l in open(ROOT / "research/teacher/converted_v11.jsonl", encoding="utf-8")][:300]
    for line in list(gzip.open(ROOT / "research/g4-rollout-v8-r2/calls.jsonl.gz", "rt", encoding="utf-8"))[::40]:
        r = json.loads(line)
        if r.get("messages") and r["messages"][0].get("role") == "system":
            convs.append(r["messages"])
    n = bad = n_unrep = 0
    for msgs in convs:
        msgs = [{k: v for k, v in m.items() if k != "reasoning_source"} for m in msgs]
        want = calls_of(msgs)
        text = tok.apply_chat_template(as_served(msgs), tools=tools, chat_template=tmpl, add_generation_prompt=False,
                                       tokenize=False, enable_thinking=True)
        got = [parse_call(x) for x in CALL_RE.findall(text)]
        # the template renders a call once per assistant message with tool_calls, in order. A string argument that
        # itself contains the quote token <|"|> has no faithful rendering; for those the parser must return None.
        unrep = ['<|"|>' in json.dumps(w["arguments"], ensure_ascii=False).replace('\\"', '"') for w in want]
        n += len(want)
        n_unrep += sum(unrep)
        expect = [None if u else w for w, u in zip(want, unrep)]
        if got != expect:
            bad += 1
            for w, g in zip(expect, got):
                if w != g:
                    print("MISMATCH", json.dumps(w)[:200], "\n   got", json.dumps(g)[:200])
                    break
    print(f"round trip: {n} calls in {len(convs)} conversations ({n_unrep} not representable, parsed as None); "
          f"{bad} conversations mismatch")
    malformed = ['call:run_command{command:<|"|>ls}', "run_command{command:1}", "call:x{a:b}", 'call:x{a:<|"|>1<|"|>',
                 '<|tool_call>call:x{a:[1,2}', 'call:x{a:1} trailing', '']
    wrong = [m for m in malformed if parse_call(m) is not None]
    print("malformed inputs that parsed:", wrong)
    ok = n >= 2000 and bad == 0 and not wrong
    ok &= parse_call('<|tool_call>call:f{a:{b:[1,true,None,<|"|>x, y}<|"|>]},c:-2.5}<tool_call|>') == \
        {"name": "f", "arguments": {"a": {"b": [1, True, None, "x, y}"]}, "c": -2.5}}
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
