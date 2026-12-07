"""Same-task preference pairs for DPO from archived collection runs (rows.jsonl + calls.jsonl.gz with run_id).

chosen = a SOLVED run, rejected = a FAILED run of the same task under the same bundle (identical system prompt, tools
and issue). Each run is rendered as the scorer's vLLM sees it (render_sft.render_ids) from its first segment: the issue
chain up to the first compaction. That segment holds the decisions that separate solved from failed runs (reads and
searches before the first edit, when to edit, iterating, submitting once) and keeps one shared prompt. A segment over
--max-tokens is cut after the last whole step that fits.

Loss masks cover the model-written steps from the first token where the two sequences differ (the shared prefix cancels
in DPO). Harness-error steps are masked on the chosen side (do not push malformed calls up) and kept on the rejected side.
Repos are split exactly as select_rft.py (stable hash, --holdout 0.2), so RFT and DPO hold out the same repos: training
pairs come from training repos only, pairs on held-out repos go to val.jsonl (preference accuracy on unseen repos).

Writes OUT/train.jsonl, OUT/val.jsonl (one pair per line: task, chosen/rejected {input_ids, loss_mask}, run keys) and
OUT/manifest.json.
Usage: python tools/train/build_dpo.py C:/dev/g4-rollouts/g4-r3-5050-p1 [...] --out research/dpo/v1 [--max-pairs-per-task 4]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_sft import (assign_chains, bad_step_indices, final_conversation, is_summary_call, load_tokenizer,  # noqa: E402
                        n_assistant_steps, render_ids, step_token_spans)
from select_rft import held_out, repo_of  # noqa: E402


def cut_to_fit(ids, spans, max_tokens):
    """Keep whole steps only: (ids, spans) ending after the last step that ends within max_tokens."""
    if len(ids) <= max_tokens:
        return ids, spans
    k = sum(1 for s in spans if s[-1] < max_tokens)
    return (ids[:spans[k - 1][-1] + 1], spans[:k]) if k else ([], [])


def side_mask(n, spans, start, skip=()):
    """1 on the tokens of every step not in skip, from token index start on."""
    m = [0] * n
    for j, span in enumerate(spans):
        if j not in skip:
            for i in span:
                if i >= start:
                    m[i] = 1
    return m


def pair_masks(c, r):
    """Masks for one pair of rendered runs (dicts with ids, spans, bad). None if their prompts differ."""
    p = c["spans"][0][0]
    if r["spans"][0][0] != p or c["ids"][:p] != r["ids"][:p]:
        return None
    lcp = next((i for i, (x, y) in enumerate(zip(c["ids"], r["ids"])) if x != y), min(len(c["ids"]), len(r["ids"])))
    return side_mask(len(c["ids"]), c["spans"], lcp, c["bad"]), side_mask(len(r["ids"]), r["spans"], lcp), lcp, p


def task_source(task):
    return "rebench" if task.startswith("reb_") else "pr_mirror" if task.startswith("syn_pr_") else         "synthetic" if task.startswith("syn_") else "public"


def load_runs(d, tok, tmpl, max_tokens, min_steps, stats, skip_arms):
    """{(arm, task): rendered first segment} for every run of one archived eval with a row (adapter arms skipped)."""
    rows = {(r.get("arm") or "main", r["id"]): r for r in map(json.loads, open(d / "rows.jsonl", encoding="utf-8"))
            if not skip_arms.match(str(r.get("arm") or "main"))}
    recs, tools_by_system = [], {}
    with gzip.open(d / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if rec.get("tools") and msgs and msgs[0].get("role") == "system":
                tools_by_system.setdefault(msgs[0]["content"], rec["tools"])
            if rec.get("task") and rec.get("ok") and isinstance(rec.get("response"), dict) and not is_summary_call(rec):
                recs.append(rec)
    by_run, _, _ = assign_chains(recs)
    out = {}
    for key, chains in by_run.items():
        row = rows.get((key[0] or "main", key[1]))
        if row is None:
            stats["no_row"] += 1
            continue
        conv = final_conversation(chains[0][-1])
        tools = tools_by_system.get(conv[0].get("content")) if conv and conv[0].get("role") == "system" else None
        if tools is None:
            stats["no_tools"] += 1
            continue
        ids = render_ids(tok, tmpl, conv, tools)
        spans = step_token_spans(ids, tok)
        # A run that ends with a text reply renders as `...<turn|>\n`: the trailing newline is not a model step
        while spans and not tok.decode([ids[i] for i in spans[-1]]).strip():
            spans.pop()
        if len(spans) != n_assistant_steps(conv):
            stats["misaligned"] += 1
            continue
        stats["longer_than_max"] += len(ids) > max_tokens
        ids, spans = cut_to_fit(ids, spans, max_tokens)
        if len(spans) < min_steps:
            stats["too_few_steps"] += 1
            continue
        out[key] = dict(task=key[1], arm=key[0], src=d.name, resolved=bool(row.get("resolved")), system=conv[0]["content"],
                        ids=ids, spans=spans, bad={j for j in bad_step_indices(conv) if j < len(spans)},
                        calls=row.get("tool_calls"), segments=len(chains))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", type=float, default=0.2, help="share of repos held out (same hash as select_rft.py)")
    ap.add_argument("--max-pairs-per-task", type=int, default=4, help="so a few tasks with many runs do not dominate")
    ap.add_argument("--max-tokens", type=int, default=16384, help="per side; the TPU trainer's largest bucket")
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-arms", default=r"^(a\d|a3[b-d]?|lora|e\d|fin|final|adapter|l2e|l2fin)",
                    help="arms to leave out (trained adapters: pairs must be the base model's own behaviour)")
    ap.add_argument("--val-tasks", default="", help="file of task ids that go to val and never to train (e.g. the held-out "
                                                    "medium tasks, research/splits/mixed_eval_v2.txt)")
    ap.add_argument("--train-tasks", default="", help="file of task ids: train pairs only from these (e.g. mixed_train_v2.txt)")
    a = ap.parse_args()
    val_tasks = set(Path(a.val_tasks).read_text().split()) if a.val_tasks else set()
    train_tasks = set(Path(a.train_tasks).read_text().split()) if a.train_tasks else None
    tok, tmpl = load_tokenizer()
    stats = collections.Counter()
    runs = {}
    for d in map(Path, a.dirs):
        for (arm, task), r in load_runs(d, tok, tmpl, a.max_tokens, a.min_steps, stats, re.compile(a.skip_arms, re.I)).items():
            runs[(d.name, arm, task)] = r
    groups = collections.defaultdict(list)          # same task AND same bundle: one prompt per pair
    for r in runs.values():
        groups[(r["task"], r["system"])].append(r)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w", encoding="utf-8", newline="\n"),
             "val": open(out / "val.jsonl", "w", encoding="utf-8", newline="\n")}
    summary = {k: collections.defaultdict(list) for k in files}
    for (task, _), rs in sorted(groups.items(), key=lambda kv: kv[0][0]):
        win, lose = [r for r in rs if r["resolved"]], [r for r in rs if not r["resolved"]]
        pairs = [(c, r) for c in win for r in lose]
        rng.shuffle(pairs)
        split = "val" if task in val_tasks or held_out(repo_of(task), a.holdout) else "train"
        if split == "train" and train_tasks is not None and task not in train_tasks:
            continue
        kept = 0
        for c, r in pairs:
            if kept >= a.max_pairs_per_task:
                break
            pm = pair_masks(c, r)
            if pm is None:
                stats["prompt_differs"] += 1
                continue
            mc, mr, lcp, p = pm
            if not sum(mc) or not sum(mr):
                stats["nothing_to_compare"] += 1
                continue
            files[split].write(json.dumps({
                "task": task, "chosen_run": [c["src"], c["arm"]], "rejected_run": [r["src"], r["arm"]],
                "prefix_tokens": lcp, "prompt_tokens": p,
                "chosen": {"input_ids": c["ids"], "loss_mask": mc}, "rejected": {"input_ids": r["ids"], "loss_mask": mr}}) + "\n")
            kept += 1
            s = summary[split]
            s["tasks"].append(task)
            s["source"].append(task_source(task))
            s["len_c"].append(len(c["ids"])); s["len_r"].append(len(r["ids"]))
            s["train_c"].append(sum(mc)); s["train_r"].append(sum(mr))
            s["steps_c"].append(len(c["spans"])); s["steps_r"].append(len(r["spans"]))
            s["shared_steps"].append(sum(1 for sp in c["spans"] if sp[-1] < lcp))
            s["calls_c"].append(c["calls"] or 0); s["calls_r"].append(r["calls"] or 0)
    for f in files.values():
        f.close()
    med = lambda v: round(st.median(v)) if v else None
    man = dict(inputs=a.dirs, holdout=a.holdout, max_pairs_per_task=a.max_pairs_per_task, max_tokens=a.max_tokens,
               runs_rendered=len(runs), skipped=dict(stats))
    for split, s in summary.items():
        man[split] = dict(pairs=len(s["tasks"]), tasks=len(set(s["tasks"])), pairs_by_source=dict(collections.Counter(s["source"])),
                          trained_tokens=sum(s["train_c"]) + sum(s["train_r"]),
                          median_tokens_chosen=med(s["len_c"]), median_tokens_rejected=med(s["len_r"]),
                          median_steps_chosen=med(s["steps_c"]), median_steps_rejected=med(s["steps_r"]),
                          median_shared_steps=med(s["shared_steps"]),
                          median_run_calls_chosen=med(s["calls_c"]), median_run_calls_rejected=med(s["calls_r"]))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
