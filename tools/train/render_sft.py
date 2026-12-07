"""Render recorded agent runs (calls.jsonl.gz from the L2/rollout notebooks) into SFT examples.

Each example = the token ids the scorer's vLLM would see for the whole trajectory, rendered with the
served model's own chat template (`research/model_files/chat_template.jinja`), with contents as text parts as vLLM
sends them (as_served). This matches vLLM's prompt_tokens exactly (tools/train/test_served_render.py). Also writes a
0/1 loss mask:
  1 = model-written tokens after `<|turn>model\\n` (thoughts, tool calls, final text, closing `<turn|>`)
  0 = everything else, including every `<|tool_response>...<tool_response|>` block inside the model turn.

Usage:
  python tools/train/render_sft.py --calls research/l2_v2/calls.jsonl.gz [--calls ...] \
      --rows research/l2_v2/rows.jsonl --out research/sft/proof.jsonl [--only-resolved] [--max-tokens 16384]
"""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import json
from pathlib import Path

from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
MODEL_FILES = HERE.parent.parent / "research" / "model_files"


def load_tokenizer():
    tok = PreTrainedTokenizerFast(tokenizer_file=str(MODEL_FILES / "tokenizer.json"))
    tmpl = (MODEL_FILES / "chat_template.jinja").read_text(encoding="utf-8")
    return tok, tmpl


def parse_args_to_dicts(messages):
    """vLLM parses history tool-call arguments from JSON strings into dicts before templating."""
    m = copy.deepcopy(messages)
    for x in m:
        for tc in x.get("tool_calls") or []:
            a = tc.get("function", {}).get("arguments")
            if isinstance(a, str):
                try:
                    tc["function"]["arguments"] = json.loads(a)
                except json.JSONDecodeError:
                    pass
    return m


def as_served(messages):
    """The messages as vLLM templates them: tool-call arguments parsed into dicts, and every string content wrapped
    as one text part (vLLM does this for this chat template). With parts the template writes a space after the system
    text, so rendering plain strings gives one token fewer than the server sees (just before the first
    `<|tool>declaration`). Checked against vLLM's prompt_tokens on recorded requests: tools/train/test_served_render.py."""
    m = parse_args_to_dicts(messages)
    for x in m:
        if isinstance(x.get("content"), str):
            x["content"] = [{"type": "text", "text": x["content"]}]
    return m


def render_ids(tok, tmpl, messages, tools, add_generation_prompt=False):
    """Token ids of a conversation exactly as the scorer's vLLM sees it (one <bos>, served chat template)."""
    text = tok.apply_chat_template(as_served(messages), tools=tools, chat_template=tmpl,
                                   add_generation_prompt=add_generation_prompt, tokenize=False, enable_thinking=True)
    return tok("<bos>" + text, add_special_tokens=False)["input_ids"]


def final_conversation(rec):
    """The last request's messages plus the model's response to it = the whole (post-compaction) trajectory."""
    msgs = parse_args_to_dicts(rec["messages"])
    resp = rec.get("response") or {}
    if isinstance(resp, dict):
        turn = {"role": "assistant", "content": resp.get("content")}
        if resp.get("tool_calls"):
            turn["tool_calls"] = parse_args_to_dicts([{"tool_calls": resp["tool_calls"]}])[0]["tool_calls"]
        if resp.get("reasoning_content"):
            turn["reasoning_content"] = resp["reasoning_content"]
        msgs.append(turn)
    return msgs


def strip_hint(conv, hint):
    """Hint-then-hide: remove the practice hint from user messages. Returns None if the model's own text mentions it
    (the trajectory would then explain an insight the hint-free issue cannot justify)."""
    for m in conv:
        if m.get("role") == "assistant":
            own = f'{m.get("content") or ""} {m.get("reasoning_content") or ""}'.lower()
            if "hint" in own:
                return None
    out = []
    for m in conv:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                m = {**m, "content": c.replace(hint, "")}
            elif isinstance(c, list):
                m = {**m, "content": [{**p, "text": p["text"].replace(hint, "")} if isinstance(p, dict) and "text" in p else p
                                      for p in c]}
        out.append(m)
    if any(hint.strip() and hint.strip()[:60] in json.dumps(x.get("content"), default=str) for x in out if x.get("role") == "user"):
        return None   # not stripped cleanly (e.g. re-wrapped text): drop rather than train on a leaked hint
    return out


def n_assistant_steps(conv):
    first_user = min((i for i, m in enumerate(conv) if m.get("role") == "user"), default=len(conv))
    return sum(1 for m in conv[first_user:] if m.get("role") == "assistant")


def n_token_steps(ids, tok):
    full = loss_mask(ids, tok)
    runs, inside = 0, False
    for v in full:
        if v and not inside:
            runs += 1
        inside = bool(v)
    return runs


def loss_mask(ids, tok, last_k=None, bad_steps=()):
    """1 on model-written tokens of the final model turn, 0 on tool responses and everything before.

    The model turn holds steps separated by tool responses: step 0, response 0, step 1, ... With last_k, only the
    last last_k steps are supervised (earlier ones were retained across a compaction and trained in the previous
    segment). Steps listed in bad_steps (their tool call errored) get zero loss.
    """
    steps = step_token_spans(ids, tok)
    mask = [0] * len(ids)
    first = 0 if last_k is None else max(0, len(steps) - last_k)
    for j, span in enumerate(steps):
        if j >= first and j not in bad_steps:
            for i in span:
                mask[i] = 1
    return mask


def step_token_spans(ids, tok):
    """Token indices of every model-written step, in order (shared by loss_mask and the teacher assembler)."""
    sid = {t: tok.convert_tokens_to_ids(t) for t in ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>")}
    model_ids = tok("model\n", add_special_tokens=False)["input_ids"]
    # Steps across ALL model turns, in order: the harness inserts a user nudge after a text-only reply, which
    # starts a second model turn inside the same segment.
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
            # A step that has visible text plus a tool call is closed with <turn|> and the run goes on with the
            # tool response and no new header, so the model turn ends only when another turn header follows.
            steps.append(cur); cur = []
            if i + 1 < len(ids) and ids[i + 1] == sid["<|turn>"]:
                in_model = False
        i += 1
    if cur:
        steps.append(cur)
    return steps


SUMMARY_PREFIX = "The following is a conversation history between a user and an AI agent"
# Harness-level failures only (a malformed call, a refused path, old_string not found). A command that runs and
# fails (exit_code != 0, a failing test) is a legitimate step and stays supervised.
ERROR_MARKERS = ('"status": "error"', "mandatory input parameters are not present")
# Also failures (audit 28 Oct, tools/audit_training_data.py: 3-5% of the steps RFT1-3 trained on): the skill runner's
# own argument errors ({"error": "Argument 'skill_name' is required.", "error_code": "INVALID_ARGUMENTS"}), and edits
# the edit-lines skill refused while exiting 0 (it prints why and leaves the file unchanged).
SKILL_ERROR_MARKERS = ('"error_code": "INVALID_ARGUMENTS"', '"error_code": "SKILL_NOT_FOUND"')
REFUSED_EDIT_MARKERS = ("NOT APPLIED", "NOT CREATED", "REFUSED:", "Bad range ", "No such file:", "edit_lines needs args",
                        "start and end must be line numbers", "Give either text (to replace the lines) or delete true")


def is_summary_call(rec):
    m = rec.get("messages") or []
    return len(m) == 1 and str(m[0].get("content", "")).startswith(SUMMARY_PREFIX)


def segments(calls):
    """Split one run's agent calls (time order, summary calls removed) at compactions.

    A compaction replaces the user message (the issue) with a summary, so a new segment starts whenever the
    user message changes. Returns [(final_call_of_segment, n_calls_in_segment)].
    """
    out, prev_user, n, last = [], None, 0, None
    for rec in calls:
        user = json.dumps([m for m in rec["messages"] if m.get("role") == "user"][:1], sort_keys=True, default=str)
        if prev_user is not None and user != prev_user:
            out.append((last, n)); n = 0
        prev_user, last, n = user, rec, n + 1
    if last is not None:
        out.append((last, n))
    return out


def issue_text(rec):
    """The first user message if it is the task's issue (a string), None after a compaction (a list of parts)."""
    u = [m for m in rec["messages"] if m.get("role") == "user"][:1]
    return u[0]["content"] if u and isinstance(u[0].get("content"), str) else None


def assign_chains(records):
    """Group agent calls into runs WITHOUT trusting the recorder's labels, which are wrong on ~1% of records when
    workers run in parallel (a record carries another worker's task or arm).

    Each call's messages extend the previous call's in the same run, so every record (time order, summary calls
    removed) is linked to the latest earlier chain whose last record's messages are a strict prefix of its own; a
    record that extends none starts a chain (the run's first call, or the first call after a compaction). A chain
    belongs to the run most of its records are labeled with, so strays rejoin their true run. Kept per run: chains of
    two or more calls, and a single-call chain only if it is the run's issue chain with the run's majority issue text.
    Returns ({(arm, task): [chain, ...] in time order}, n_relabeled, n_dropped)."""
    chains, by_head = [], collections.defaultdict(list)   # a fitting chain shares the first two messages
    for rec in sorted(records, key=lambda r: r["t_start"]):
        m = rec["messages"]
        head = json.dumps(m[:2], sort_keys=True, default=str)
        fits = [ch for ch in by_head[head]
                if len(m) > len(ch[-1]["messages"]) and m[:len(ch[-1]["messages"])] == ch[-1]["messages"]]
        # Replicate arms (same bundle, same task) send identical requests until their first responses differ, so
        # several chains can fit; then the record's own label (right on ~99% of records) decides.
        own = [ch for ch in fits if (ch[0].get("arm"), ch[0]["task"]) == (rec.get("arm"), rec["task"])]
        if fits:
            (own or fits)[-1].append(rec)
        else:
            chains.append([rec])
            by_head[head].append(chains[-1])
    runs, relabeled = {}, 0
    for ch in chains:
        label = collections.Counter((r.get("arm"), r["task"]) for r in ch).most_common(1)[0][0]
        relabeled += sum((r.get("arm"), r["task"]) != label for r in ch)
        runs.setdefault(label, []).append(ch)
    out, dropped = {}, 0
    for key, chs in runs.items():
        issues = collections.Counter(issue_text(r) for ch in chs for r in ch if issue_text(r) is not None)
        main_issue = issues.most_common(1)[0][0] if issues else None
        keep = [ch for ch in chs if len(ch) > 1 or (main_issue is not None and issue_text(ch[0]) == main_issue)]
        dropped += sum(len(ch) for ch in chs if not any(ch is k for k in keep))
        if keep:
            out[key] = keep
    return out, relabeled, dropped


def bad_step_indices(conv):
    """Index (over all assistant steps after the first user message) of every step whose tool response errors."""
    bad, j = set(), -1
    started, names = False, {}
    for m in conv:
        if m.get("role") == "user":
            started = True
        elif m.get("role") == "assistant" and started:
            j += 1
            for tc in m.get("tool_calls") or []:
                names[tc.get("id")] = tc.get("function", {}).get("name")
        elif m.get("role") == "tool" and started and j >= 0:
            c = str(m.get("content", ""))
            # A CommandError is a command that ran and exited non-zero (a repro showing the bug, a red test): a
            # legitimate step that stays supervised. Every other error status is harness-level (malformed call,
            # budget, refused path) and is masked. Before 16 Oct this matched any "status": "error", so earlier SFT
            # sets also masked the legitimate CommandError steps.
            if any(s in c for s in ERROR_MARKERS) and '"error_type": "CommandError"' not in c:
                bad.add(j)
            elif any(s in c for s in SKILL_ERROR_MARKERS):
                bad.add(j)
            elif names.get(m.get("tool_call_id")) == "run_skill_script" and any(s in c for s in REFUSED_EDIT_MARKERS):
                bad.add(j)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", action="append", required=True)
    ap.add_argument("--rows", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-resolved", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--strip-hints", action="append", default=[],
                    help="issues.jsonl from a hinted rollout: remove each task's practice hint before rendering")
    ap.add_argument("--system-file", default="",
                    help="replace the system message with this file's text (render runs under another bundle's prompt)")
    ap.add_argument("--exclude-skill", action="append", default=[],
                    help="drop every run that called this skill anywhere (e.g. verify, which the v11 bundle lacks)")
    a = ap.parse_args()
    tok, tmpl = load_tokenizer()
    system_text = Path(a.system_file).read_text(encoding="utf-8") if a.system_file else None
    n_skill_excluded = 0
    hints = {}
    for f in a.strip_hints:
        for l in open(f, encoding="utf-8"):
            if l.strip() and json.loads(l).get("hint"):
                hints[json.loads(l)["instance_id"]] = json.loads(l)["hint"]
    n_hint_dropped = 0
    # Outcomes by run_id (rows and calls carry it since 24 Oct), so a solved run never marks another run that shares its
    # arm and task in a different archive (audit 28 Oct); (arm, task) only for older rows without one.
    resolved, resolved_ids = set(), set()
    for r in a.rows:
        for l in open(r, encoding="utf-8"):
            if l.strip() and json.loads(l).get("resolved"):
                row = json.loads(l)
                if row.get("run_id"):
                    resolved_ids.add(row["run_id"])
                else:
                    resolved.add((row.get("arm"), row["id"]))
    runs = {}
    tools_by_system = {}     # the tool list is recorded once per run; a bundle (= its system message) fixes it
    n_summary = n_relabeled = n_stray_dropped = 0
    for src_i, c in enumerate(a.calls):
        recs = []
        for line in gzip.open(c, "rt", encoding="utf-8"):
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if rec.get("tools") and msgs and msgs[0].get("role") == "system":
                tools_by_system.setdefault(msgs[0]["content"], rec["tools"])
            if not (rec.get("task") and rec.get("ok") and isinstance(rec.get("response"), dict)):
                continue
            if is_summary_call(rec):
                n_summary += 1
                continue
            recs.append(rec)
        by_run, relabeled, dropped = assign_chains(recs)      # per file: replicate runs of a task stay apart
        n_relabeled += relabeled
        n_stray_dropped += dropped
        for (arm, task), chains in by_run.items():
            runs[(src_i, arm, task)] = chains
    out, kept, skipped, n_steps, n_masked, misaligned, no_tools = Path(a.out), 0, 0, 0, 0, 0, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for (src_i, arm, task), chains in sorted(runs.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2])):
            rids = collections.Counter(r.get("run_id") for ch in chains for r in ch if r.get("run_id"))
            rid = rids.most_common(1)[0][0] if rids else None
            ok = rid in resolved_ids if rid else (arm, task) in resolved
            if a.only_resolved and not ok:
                continue
            calls = [r for ch in chains for r in ch]
            if a.exclude_skill and any(
                    t["function"]["name"] == "run_skill_script" and any(
                        f'"skill_name": "{s}"' in str(t["function"]["arguments"]).replace("'", '"') or
                        f'"skill_name":"{s}"' in str(t["function"]["arguments"]) for s in a.exclude_skill)
                    for r in calls for t in (r.get("response") or {}).get("tool_calls") or []):
                n_skill_excluded += 1
                continue
            for seg, chain in enumerate(chains):
                rec, n_calls = chain[-1], len(chain)
                conv = final_conversation(rec)
                tools = tools_by_system.get(conv[0].get("content")) if conv and conv[0].get("role") == "system" else None
                if tools is None:
                    no_tools += 1
                    continue
                if system_text is not None and conv and conv[0].get("role") == "system":
                    conv[0] = dict(conv[0], content=system_text)
                if task in hints:
                    # Later segments start from a compaction summary, which may restate the hint: keep segment 0 only.
                    conv = strip_hint(conv, hints[task]) if seg == 0 else None
                    if conv is None:
                        n_hint_dropped += 1
                        continue
                ids = render_ids(tok, tmpl, conv, tools)
                if len(ids) > a.max_tokens:
                    skipped += 1
                    continue
                # Strict alignment: every assistant message must be exactly one token step, and the segment's new
                # calls must all be present. Rare template corner cases (a tool call written as plain text, then a
                # harness nudge) break this; such segments are dropped rather than trained with a shifted mask.
                n_asst = n_assistant_steps(conv)
                if n_token_steps(ids, tok) != n_asst or n_calls > n_asst:
                    misaligned += 1
                    continue
                bad = bad_step_indices(conv)
                m = loss_mask(ids, tok, last_k=n_calls, bad_steps=bad)
                n_steps += n_calls
                n_masked += len(bad)
                fh.write(json.dumps({"task": task, "arm": arm, "segment": seg, "n_new_steps": n_calls,
                                     "resolved": ok, "input_ids": ids, "loss_mask": m}) + "\n")
                kept += 1
    print(f"{kept} segment examples from {len(runs)} runs written to {out}; {n_summary} summary calls dropped; "
          f"{n_steps} new steps supervised, {n_masked} error steps masked; {skipped} longer than {a.max_tokens} skipped; "
          f"{misaligned} misaligned segments dropped; {n_hint_dropped} hinted segments dropped ({len(hints)} hinted tasks); "
          f"{n_skill_excluded} runs excluded for skills {a.exclude_skill or '-'}; system message "
          f"{'replaced from ' + a.system_file if system_text is not None else 'as recorded'}; "
          f"{n_relabeled} mislabeled records returned to their run, {n_stray_dropped} uncorroborated single-call "
          f"records dropped, {no_tools} segments without a recorded tool list dropped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
