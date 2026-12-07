"""Assemble the SFT set from stage-B output (+ rehearsal), with hard gates on what may be trained.

Gates (an example that fails one is rejected and counted, never repaired):
  - the record is marked complete: true   (diag runs keep incomplete conversations; those must never be trained)
  - every assistant step that makes a tool call has non-empty reasoning from a known source
  - the rendered example aligns step for step with its messages, every tool step has a thought block and a
    tool-call opener, and the example fits --max-tokens
  - rehearsal rows: same-length input_ids / loss_mask of 0/1, at least one trained token, within --max-tokens
Reasoning sources: natural (Gemma's own thought; its own call matched the teacher's), hinted (written while making the
matching call with a planning note in view), prefilled (written in Gemma's native thought channel with the note in
view, for a step Gemma would not take itself). hinted + prefilled are "assisted". Policy --assisted:
  train   (default) STaR rationalization: assisted thoughts are trained like natural ones. The model learns to PRODUCE
          this reasoning followed by the action, which is what it then does at inference: no train/inference gap.
          (Masking instead would leave a thought in the context that the model never learns to write: the call is
          learned conditioned on hindsight it cannot reproduce. 'exclude' drops ~100%: edit steps are almost never
          natural, by the very nature of the teacher data.)
  mask    ablation: assisted thoughts stay in the context with zero loss
  exclude ablation: conversations with any assisted step are dropped
Any other source (e.g. the retired 'rationalized') is rejected.
--per-step (after diag5, where no conversation had a passing thought on every step): stage-B --per-step conversations
are accepted although incomplete. Steps with source 'context' keep their thought in the history and get ZERO loss on
the whole step; only natural/hinted/prefilled steps are trained. A conversation with no trained step is rejected.
Teacher conversations (convert_os.py, Open-SWE-Traces) need --per-step too: 'teacher' steps carry the teacher's own
reasoning and are trained; 'teacher_silent' steps have no reasoning (so no thought block) and get zero loss.
Output is a versioned bundle <out>-<UTC time>-<id>/ holding sft.jsonl + manifest.json. It is validated (row count
matches the manifest) and only then promoted by ONE atomic switch of the pointer file <out>.current. Earlier bundles
and the pointer are untouched before that switch, so a failure anywhere leaves the previous valid dataset current;
an unpromoted bundle is deleted. Read the current dataset with current_bundle(out). Repeated conversation ids are
rejected (a re-run notebook cannot double examples).
Usage: python tools/teacher/assemble_sft.py --reasoned R1.jsonl [R2 ...] --rehearsal research/teacher/rehearsal_r2.jsonl
       --out research/teacher/sft/v1 [--assisted train|mask|exclude] [--alt-system FILE]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
from render_sft import (bad_step_indices, load_tokenizer, loss_mask, n_assistant_steps,  # noqa: E402
                        n_token_steps, parse_args_to_dicts, render_ids, step_token_spans)

TEACHER = "teacher"          # convert_os.py: the teacher's OWN reasoning before its own action (trained)
SILENT = "teacher_silent"    # convert_os.py: a teacher step with no written reasoning (history only, zero loss)
SOURCES = ("natural", "hinted", "prefilled", TEACHER)
ASSISTED = ("hinted", "prefilled")
CONTEXT = "context"          # --per-step: an untrained thought on a step whose thoughts all failed
UNTRAINED = (CONTEXT, SILENT)
THOUGHT_OPEN, THOUGHT_CLOSE = 100, 101          # <|channel> ... <channel|> (checked in tools/teacher/test_assemble.py)
TOOL_CALL_OPEN = 48                             # <|tool_call>


class Bad(Exception):
    pass


def check_record(conv: dict, per_step: bool = False) -> list[str]:
    """-> the reasoning source of every assistant step, in order ('final' for the closing text turn).
    per_step: a stage-B --per-step conversation may be incomplete; its failed steps carry source 'context' (a thought
    kept only so the history looks as at inference) and get zero loss. Without per_step only complete records pass."""
    if conv.get("complete") is not True and not (per_step and conv.get("per_step") is True):
        raise Bad("not_complete")
    allowed = SOURCES + UNTRAINED if per_step else SOURCES
    out = []
    for m in conv["messages"]:
        if m.get("role") != "assistant":
            continue
        if m.get("tool_calls"):
            src = m.get("reasoning_source")
            if src not in allowed:
                raise Bad(f"step_source_{src}")
            has_thought = bool((m.get("reasoning_content") or "").strip())
            if src == SILENT and has_thought:
                raise Bad("silent_step_with_reasoning")
            if src != SILENT and not has_thought:
                raise Bad("step_without_reasoning")
            out.append(src)
        else:
            out.append("final")
    if per_step and not any(s in SOURCES for s in out):
        raise Bad("no_trained_step")
    return out


def is_assisted(src: str) -> bool:
    return src in ASSISTED


def clean_messages(conv: dict, system: str | None) -> list:
    msgs = [{k: v for k, v in m.items() if k != "reasoning_source"} for m in conv["messages"]]
    if system is not None:
        msgs[0] = dict(msgs[0], content=system)
    return parse_args_to_dicts(msgs)


def thought_span(ids, span):
    """Token indices of the thought block (<|channel> through <channel|>) inside one step, or []."""
    try:
        a = next(k for k, i in enumerate(span) if ids[i] == THOUGHT_OPEN)
        b = next(k for k, i in enumerate(span) if k > a and ids[i] == THOUGHT_CLOSE)
    except StopIteration:
        return []
    return span[a:b + 1]


def cut_after_trained_step(conv, msgs, tok, tmpl, tools, max_tokens):
    """per_step and too long: the longest prefix of the conversation that ends with the tool result of a TRAINED step
    and fits max_tokens (later steps are context only, so nothing trainable is lost beyond the cut).
    -> (conv prefix, msgs prefix, ids) or None."""
    cuts = [i + 1 for i, m in enumerate(conv["messages"])
            if m.get("role") == "tool" and i > 0 and conv["messages"][i - 1].get("reasoning_source") in SOURCES]
    for end in reversed(cuts):
        ids = render_ids(tok, tmpl, msgs[:end], tools)
        if len(ids) <= max_tokens:
            return dict(conv, messages=conv["messages"][:end]), msgs[:end], ids
    return None


def render(conv, system, tok, tmpl, tools, max_tokens, assisted="train", per_step=False, whole_only=False):
    sources = check_record(conv, per_step)
    if assisted == "exclude" and any(is_assisted(s) for s in sources):
        raise Bad("has_assisted_step")
    msgs = clean_messages(conv, system)
    ids = render_ids(tok, tmpl, msgs, tools)
    if len(ids) > max_tokens and whole_only:
        # a cut keeps the run's start and drops its finish (edit, submit): half the A2/A3 rows were cut, and A2 learned
        # to explore longer and commit less, so a whole-only set trains complete runs only
        raise Bad("too_long_whole")
    if len(ids) > max_tokens and per_step:
        cut = cut_after_trained_step(conv, msgs, tok, tmpl, tools, max_tokens)
        if cut is None:
            raise Bad("too_long")
        conv, msgs, ids = cut
        sources = check_record(conv, per_step)
    if len(ids) > max_tokens:
        raise Bad("too_long")
    if n_token_steps(ids, tok) != n_assistant_steps(msgs) or n_assistant_steps(msgs) != len(sources):
        raise Bad("misaligned")
    bad = bad_step_indices(msgs)
    mask = loss_mask(ids, tok, bad_steps=bad)
    spans = step_token_spans(ids, tok)
    masked_thoughts = 0
    for span, src in zip(spans, sources):
        if src == "final":
            continue
        if src == SILENT:
            # no reasoning, so the template writes no thought block: the step is history only, never a target
            if thought_span(ids, span):
                raise Bad("silent_step_with_thought_block")
            if TOOL_CALL_OPEN not in [ids[i] for i in span]:
                raise Bad("tool_step_without_tool_call")
            for i in span:
                mask[i] = 0
            continue
        if not thought_span(ids, span):
            raise Bad("tool_step_without_thought_block")
        if TOOL_CALL_OPEN not in [ids[i] for i in span]:
            raise Bad("tool_step_without_tool_call")
        if src == CONTEXT:
            # the whole step (thought and call) stays in the context with zero loss: its thought did not lead to
            # the teacher's call, so neither half is a target
            for i in span:
                mask[i] = 0
            continue
        if assisted == "mask" and is_assisted(src):
            for i in thought_span(ids, span):
                mask[i] = 0
            masked_thoughts += 1
    return ids, mask, sources, masked_thoughts, len(bad)


def check_rehearsal_row(ex: dict, max_tokens: int):
    ids, m = ex.get("input_ids"), ex.get("loss_mask")
    if not isinstance(ids, list) or not isinstance(m, list) or len(ids) != len(m) or not ids:
        raise Bad("rehearsal_shape")
    if any(x not in (0, 1) for x in m):
        raise Bad("rehearsal_mask_values")
    if sum(m) == 0:
        raise Bad("rehearsal_nothing_trained")
    if len(ids) > max_tokens:
        raise Bad("rehearsal_too_long")
    if ex.get("arm") == "teacher":
        raise Bad("rehearsal_is_teacher_data")


def current_bundle(out) -> Path | None:
    """The bundle the pointer `<out>.current` names, or None. Consumers read data and manifest from this bundle only."""
    ptr = Path(str(out) + ".current")
    if not ptr.exists():
        return None
    return ptr.parent / ptr.read_text(encoding="utf-8").strip()


def promote(out, bundle: Path):
    """Switch the pointer to `bundle` in ONE atomic step (os.replace of a small file)."""
    ptr = Path(str(out) + ".current")
    tmp = ptr.with_name(ptr.name + f".{os.getpid()}.tmp")
    tmp.write_text(bundle.name, encoding="utf-8")
    os.replace(tmp, ptr)


def assemble(a) -> dict:
    """Write a NEW versioned bundle <out>-<UTC time>-<pid>/ with sft.jsonl + manifest.json, validate that the
    manifest matches the data, then promote it with one atomic pointer switch. Earlier bundles and the current pointer
    are never touched before that switch, so any failure leaves the previous valid dataset in place."""
    import datetime as dt
    import shutil
    tok, tmpl = load_tokenizer()
    tools = json.load(open(a.tools))
    alt = Path(a.alt_system).read_text(encoding="utf-8") if a.alt_system else None
    rng = random.Random(a.seed)
    C = collections.Counter()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import uuid
    bundle = out.parent / f"{out.name}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
    bundle.mkdir()
    data, man = bundle / "sft.jsonl", bundle / "manifest.json"
    promoted = False
    seen = set()
    try:
        with data.open("w", encoding="utf-8") as fh:
            for f in a.reasoned:
                for line in open(f, encoding="utf-8"):
                    conv = json.loads(line)
                    C["teacher_in"] += 1
                    # teacher runs carry their own id, so two different runs of one task are two examples
                    # (select_os --per-task); stage-B records are keyed by task, so a re-run notebook still cannot double
                    cid = conv.get("trajectory_id") or conv.get("instance_id")
                    if cid in seen:
                        C["reject:duplicate_conversation"] += 1
                        continue
                    seen.add(cid)
                    use_alt = alt is not None and rng.random() < a.alt_frac
                    try:
                        ids, mask, sources, mt, nbad = render(conv, alt if use_alt else None, tok, tmpl, tools,
                                                              a.max_tokens, a.assisted, a.per_step, a.whole_only)
                    except Bad as e:
                        C[f"reject:{e}"] += 1
                        continue
                    C["teacher_kept"] += 1
                    C["prompt:" + ("alt" if use_alt else "v8")] += 1
                    C["masked_thought_steps"] += mt
                    C["error_steps_masked"] += nbad
                    for s in sources:
                        C["step:" + s] += 1
                    C["tokens"] += len(ids)
                    C["trained_tokens"] += sum(mask)
                    fh.write(json.dumps({"task": conv["instance_id"], "arm": "teacher", "segment": 0,
                                         "n_new_steps": len(sources), "resolved": True,
                                         "prompt": "alt" if use_alt else "v8", "input_ids": ids,
                                         "loss_mask": mask}) + "\n")
            for f in a.rehearsal:
                for line in open(f, encoding="utf-8"):
                    ex = json.loads(line)
                    C["rehearsal_in"] += 1
                    try:
                        check_rehearsal_row(ex, a.max_tokens)
                    except Bad as e:
                        C[f"reject:{e}"] += 1
                        continue
                    for _ in range(a.rehearsal_repeat):
                        fh.write(json.dumps(dict(ex, arm="rehearsal")) + "\n")
                        C["rehearsal_rows"] += 1
                        C["trained_tokens"] += sum(ex["loss_mask"])
        if C["teacher_kept"] == 0:
            raise RuntimeError("no teacher example passed the gates; nothing promoted")
        manifest = dict(C)
        manifest["config"] = {"assisted": a.assisted, "per_step": a.per_step, "alt_system": a.alt_system,
                              "alt_frac": a.alt_frac, "rehearsal_repeat": a.rehearsal_repeat,
                              "max_tokens": a.max_tokens, "whole_only": a.whole_only, "seed": a.seed,
                              "inputs": a.reasoned + a.rehearsal}
        man.write_text(json.dumps(manifest, indent=1))
        # validate the bundle as a consumer would see it before promoting it
        n_rows = sum(1 for _ in open(data, encoding="utf-8"))
        if n_rows != C["teacher_kept"] + C["rehearsal_rows"]:
            raise RuntimeError(f"bundle has {n_rows} rows, manifest says {C['teacher_kept'] + C['rehearsal_rows']}")
        if json.loads(man.read_text())["teacher_kept"] != C["teacher_kept"]:
            raise RuntimeError("manifest does not read back")
        promote(out, bundle)
        promoted = True
        manifest["bundle"] = str(bundle)
        return manifest
    finally:
        if not promoted:
            shutil.rmtree(bundle, ignore_errors=True)    # an unpromoted bundle is never left to be mistaken for data


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reasoned", nargs="+", required=True)
    ap.add_argument("--rehearsal", nargs="*", default=[], help="already-rendered SFT jsonl (input_ids + loss_mask)")
    ap.add_argument("--rehearsal-repeat", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tools", default="research/teacher/v8_tools.json")
    ap.add_argument("--assisted", choices=["train", "mask", "exclude"], default="train")
    ap.add_argument("--per-step", action="store_true",
                    help="accept stage-B --per-step conversations: train only the steps whose thought passed")
    ap.add_argument("--alt-system", default="")
    ap.add_argument("--alt-frac", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--whole-only", action="store_true",
                    help="reject conversations that do not fit --max-tokens whole (no cut): every row keeps its finish")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(assemble(parse()), indent=1))
