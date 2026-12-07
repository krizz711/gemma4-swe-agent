"""Render converted teacher conversations exactly as SFT examples (served chat template, same as tools/train/render_sft.py)
and check them: every assistant message is exactly one token step, token length fits, loss lands only on model turns.

Usage: C:/dev/gemma4-venv/Scripts/python tools/teacher/render_check.py research/teacher/converted_sample.jsonl
       [--out research/teacher/rendered_sample.jsonl] [--max-tokens 16384]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
sys.path.insert(0, str(HERE))
from render_sft import (bad_step_indices, load_tokenizer, loss_mask, n_assistant_steps,  # noqa: E402
                        n_token_steps, parse_args_to_dicts, render_ids)
from convert import v8_tools  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("converted")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    tok, tmpl = load_tokenizer()
    tools = v8_tools()
    lens, sup, ok, bad_align, too_long, masked = [], [], 0, 0, 0, 0
    fh = open(a.out, "w", encoding="utf-8") if a.out else None
    for line in open(a.converted, encoding="utf-8"):
        ex = json.loads(line)
        conv = parse_args_to_dicts(ex["messages"])
        ids = render_ids(tok, tmpl, conv, tools)
        if len(ids) > a.max_tokens:
            too_long += 1
            continue
        n_asst = n_assistant_steps(conv)
        if n_token_steps(ids, tok) != n_asst:
            bad_align += 1
            continue
        bad = bad_step_indices(conv)
        masked += len(bad)
        m = loss_mask(ids, tok, bad_steps=bad)
        lens.append(len(ids))
        sup.append(sum(m))
        ok += 1
        if fh:
            fh.write(json.dumps({"task": ex["instance_id"], "arm": "teacher", "segment": 0, "n_new_steps": n_asst,
                                 "resolved": True, "input_ids": ids, "loss_mask": m}) + "\n")
    if fh:
        fh.close()
    q = lambda xs: {p: sorted(xs)[int(p / 100 * (len(xs) - 1))] for p in (10, 50, 90)} if xs else {}
    print(f"rendered {ok}; misaligned {bad_align}; longer than {a.max_tokens}: {too_long}; error steps masked {masked}")
    print(f"tokens per example {q(lens)}; supervised tokens per example {q(sup)} "
          f"({100 * sum(sup) / max(sum(lens), 1):.1f}% of all tokens)")


if __name__ == "__main__":
    main()
