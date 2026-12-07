"""Regression test: the 17 Oct render_sft refactor (step_token_spans split out of loss_mask) changes no mask.

OLD_LOSS_MASK below is a frozen verbatim copy of loss_mask as of commit c2c28f4 (before the refactor). Every segment
of real recorded runs is rendered with the served chat template and masked by the old and the new function, with
the options the pipelines use: whole run, last_k (compaction segments) and bad_steps (masked error steps).
Usage: C:/dev/gemma4-venv/Scripts/python tools/train/test_render_regression.py [N_RUNS]
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from render_sft import (final_conversation, is_summary_call, load_tokenizer, loss_mask,  # noqa: E402
                        n_assistant_steps, render_ids, segments)

SOURCES = [ROOT / "research/g4-rollout-v8-r2/calls.jsonl.gz", ROOT / "research/v9_vs_v8/calls.jsonl.gz",
           ROOT / "research/exam_v10_v8/calls.jsonl.gz"]


def OLD_LOSS_MASK(ids, tok, last_k=None, bad_steps=()):
    sid = {t: tok.convert_tokens_to_ids(t) for t in ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>")}
    model_ids = tok("model\n", add_special_tokens=False)["input_ids"]
    mask = [0] * len(ids)
    steps, cur, in_model, in_resp, i = [], [], False, False, 0
    while i < len(ids):
        t = ids[i]
        if not in_model:
            if t == sid["<|turn>"] and ids[i + 1:i + 1 + len(model_ids)] == model_ids:
                in_model = True
                i += 1 + len(model_ids)
                continue
            i += 1
            continue
        if t == sid["<|tool_response>"]:
            in_resp = True
            if cur:
                steps.append(cur); cur = []
        if not in_resp:
            cur.append(i)
        if t == sid["<tool_response|>"]:
            in_resp = False
        elif t == sid["<turn|>"] and not in_resp:
            steps.append(cur); cur = []
            if i + 1 < len(ids) and ids[i + 1] == sid["<|turn>"]:
                in_model = False
        i += 1
    if cur:
        steps.append(cur)
    first = 0 if last_k is None else max(0, len(steps) - last_k)
    for j, span in enumerate(steps):
        if j >= first and j not in bad_steps:
            for i in span:
                mask[i] = 1
    return mask


def main() -> int:
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    tok, tmpl = load_tokenizer()
    compared = differ = 0
    for src in SOURCES:
        runs, tools = {}, None
        for line in gzip.open(src, "rt", encoding="utf-8"):
            r = json.loads(line)
            tools = tools or r.get("tools")
            if r.get("task") and r.get("ok") and isinstance(r.get("response"), dict) and not is_summary_call(r):
                runs.setdefault((r.get("arm"), r["task"]), []).append(r)
        for key in sorted(runs, key=str)[:n_runs]:
            calls = sorted(runs[key], key=lambda r: r["t_start"])
            for rec, n_calls in segments(calls):
                conv = final_conversation(rec)
                ids = render_ids(tok, tmpl, conv, tools)
                n = n_assistant_steps(conv)
                for kw in ({}, {"last_k": n_calls}, {"bad_steps": {0, n // 2}}, {"last_k": 2, "bad_steps": {n - 1}}):
                    compared += 1
                    differ += OLD_LOSS_MASK(ids, tok, **kw) != loss_mask(ids, tok, **kw)
    print(f"{compared} mask comparisons on real traces; {differ} differ")
    ok = compared >= 400 and differ == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
