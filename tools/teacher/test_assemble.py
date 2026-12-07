"""Tests for assemble_sft on real converted runs, the real tokenizer and the served chat template.

No check may pass vacuously: before any loss-mask assertion, the expected thought span and tool-call span of every
tool step are asserted to EXIST.
  1 token ids the masking relies on
  2 all-natural record: every thought and every call trained
  3 mixed record, --assisted mask: natural thoughts trained, assisted thoughts zero, every call trained
  3 mixed natural/hinted/prefilled: default train trains every thought; --assisted mask zeroes assisted thoughts
  4 --assisted exclude rejects mixed records, keeps all-natural ones
  5 gate rejections: incomplete (diag), missing reasoning, unknown source
  6 rehearsal-row validation: shape, mask values, nothing trained, too long, teacher arm
  7 atomic output: a failing run leaves neither output nor manifest nor temp files
  8 end to end through assemble(): counts add up; decoded trained tokens of a natural step contain its reasoning and
    its tool name; decoded tokens of a masked assisted thought contain the assisted text and carry zero loss
Usage: C:/dev/gemma4-venv/Scripts/python tools/teacher/test_assemble.py
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "train"))
import assemble_sft as A  # noqa: E402
from render_sft import load_tokenizer, render_ids, step_token_spans  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def with_reasoning(conv, sources, complete=True):
    c = copy.deepcopy(conv)
    j = 0
    for m in c["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            src = sources[j % len(sources)]
            m["reasoning_content"] = f"REASON{j} the issue points here ({src})."
            m["reasoning_source"] = src
            j += 1
    c["complete"] = complete
    return c


def step_parts(ids, spans, sources):
    """-> [(src, thought_idx, call_idx)] for tool steps; asserts both parts exist (no vacuous checks)."""
    parts = []
    for span, src in zip(spans, sources):
        if src == "final":
            continue
        th = A.thought_span(ids, span)
        k = next((n for n, i in enumerate(span) if ids[i] == A.TOOL_CALL_OPEN), None)
        check(bool(th), f"  thought span exists ({src})")
        check(k is not None, f"  tool-call opener exists ({src})")
        parts.append((src, th, span[k:] if k is not None else []))
    check(len(parts) > 0, "  at least one tool step")
    return parts


def main() -> int:
    tok, tmpl = load_tokenizer()
    check(tok.convert_tokens_to_ids("<|channel>") == A.THOUGHT_OPEN and tok.convert_tokens_to_ids("<channel|>") == A.THOUGHT_CLOSE
          and tok.convert_tokens_to_ids("<|tool_call>") == A.TOOL_CALL_OPEN, "1 special token ids")
    tools = json.load(open(ROOT / "research/teacher/v8_tools.json"))
    base = json.loads(open(ROOT / "research/teacher/converted_sample.jsonl", encoding="utf-8").readline())

    print("2 all natural")
    ids, mask, src, mt, _ = A.render(with_reasoning(base, ["natural"]), None, tok, tmpl, tools, 16384)
    for s, th, call in step_parts(ids, step_token_spans(ids, tok), src):
        check(all(mask[i] for i in th) and all(mask[i] for i in call), f"  natural thought+call trained")
    check(mt == 0, "  no thought masked")

    mixed = with_reasoning(base, ["natural", "hinted", "prefilled"])
    print("3a mixed, --assisted train (default, STaR)")
    ids, mask, src, mt, _ = A.render(mixed, None, tok, tmpl, tools, 16384)
    parts = step_parts(ids, step_token_spans(ids, tok), src)
    check({s for s, _, _ in parts} == {"natural", "hinted", "prefilled"}, "  all three sources present")
    for s, th, call in parts:
        check(all(mask[i] for i in th) and all(mask[i] for i in call), f"  {s} thought+call trained")
    check(mt == 0, "  no thought masked")

    print("3b mixed, --assisted mask (ablation)")
    ids, mask, src, mt, _ = A.render(mixed, None, tok, tmpl, tools, 16384, assisted="mask")
    parts = step_parts(ids, step_token_spans(ids, tok), src)
    for s, th, call in parts:
        if s == "natural":
            check(all(mask[i] for i in th), "  natural thought trained")
        else:
            check(not any(mask[i] for i in th), f"  {s} thought has zero loss")
        check(all(mask[i] for i in call), f"  {s} call trained")
    check(mt == sum(1 for s, _, _ in parts if s != "natural"), "  masked count = assisted steps")

    print("4 --assisted exclude (ablation)")
    try:
        A.render(mixed, None, tok, tmpl, tools, 16384, assisted="exclude")
        check(False, "  mixed record rejected")
    except A.Bad as e:
        check(str(e) == "has_assisted_step", f"  mixed record rejected ({e})")
    ids, mask, src, mt, _ = A.render(with_reasoning(base, ["natural"]), None, tok, tmpl, tools, 16384, assisted="exclude")
    check(mt == 0, "  all-natural record still kept under exclude")

    print("4b --per-step: context steps stay in the history with zero loss, the passing steps are trained")
    ps = with_reasoning(base, ["natural", "context", "prefilled"], complete=False)
    ps["per_step"] = True
    try:
        A.render(ps, None, tok, tmpl, tools, 16384)
        check(False, "  per-step record rejected without --per-step")
    except A.Bad as e:
        check(str(e) == "not_complete", f"  per-step record rejected without --per-step ({e})")
    ids, mask, src, mt, _ = A.render(ps, None, tok, tmpl, tools, 16384, per_step=True)
    parts = step_parts(ids, step_token_spans(ids, tok), src)
    check({s for s, _, _ in parts} == {"natural", "context", "prefilled"}, "  all three step sources present")
    for s, th, call in parts:
        if s == "context":
            check(not any(mask[i] for i in th) and not any(mask[i] for i in call), "  context thought+call zero loss")
        else:
            check(all(mask[i] for i in th) and all(mask[i] for i in call), f"  {s} thought+call trained")
    # the context steps' thoughts are really in the rendered history (not dropped by the template)
    text = tok.decode(ids)
    ctx_reasons = [m["reasoning_content"] for m in ps["messages"] if m.get("reasoning_source") == "context"]
    check(bool(ctx_reasons) and all(r in text for r in ctx_reasons), "  context thoughts rendered in the history")
    # same conversation, same render; only the context spans lose their loss
    full = with_reasoning(base, ["natural", "context", "prefilled"])
    for m in full["messages"]:
        if m.get("reasoning_source") == "context":
            m["reasoning_source"] = "natural"
    ids2, mask2, _, _, _ = A.render(full, None, tok, tmpl, tools, 16384)
    spans = step_token_spans(ids, tok)
    ctx_idx = {i for span, s in zip(spans, src) if s == "context" for i in span}
    check(ids2 == ids and all((mask[i] == 0) if i in ctx_idx else (mask[i] == mask2[i]) for i in range(len(ids))),
          "  only the context spans differ from the all-trained render")
    only_ctx = with_reasoning(base, ["context"], complete=False)
    only_ctx["per_step"] = True
    try:
        A.render(only_ctx, None, tok, tmpl, tools, 16384, per_step=True)
        check(False, "  all-context record rejected")
    except A.Bad as e:
        check(str(e) == "no_trained_step", f"  all-context record rejected ({e})")
    not_marked = with_reasoning(base, ["natural", "context"], complete=False)
    try:
        A.render(not_marked, None, tok, tmpl, tools, 16384, per_step=True)
        check(False, "  incomplete record without the per_step mark rejected")
    except A.Bad as e:
        check(str(e) == "not_complete", f"  incomplete record without the per_step mark rejected ({e})")

    print("4c --per-step, too long: cut after the last trained step that fits")
    long_ps = with_reasoning(base, ["context"], complete=False)
    long_ps["per_step"] = True
    tool_steps = [m for m in long_ps["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
    for j in (1, 3):                              # trained steps 1 and 3; everything else is context
        tool_steps[j]["reasoning_source"] = "natural"
    full_ids, _, _, _, _ = A.render(long_ps, None, tok, tmpl, tools, 10 ** 6, per_step=True)
    # a limit between "prefix through step 3" and the full conversation forces the cut after step 3
    i3 = long_ps["messages"].index(tool_steps[3]) + 2
    pre3 = render_ids(tok, tmpl, A.clean_messages(dict(long_ps, messages=long_ps["messages"][:i3]), None), tools)
    limit = (len(pre3) + len(full_ids)) // 2
    ids, mask, src, _, _ = A.render(long_ps, None, tok, tmpl, tools, limit, per_step=True)
    check(ids == pre3 and len(ids) <= limit < len(full_ids), f"  cut after trained step 3 ({len(ids)} <= {limit} < {len(full_ids)})")
    check(src == ["context", "natural", "context", "natural"], f"  sources of the kept prefix {src}")
    parts = step_parts(ids, step_token_spans(ids, tok), src)
    for s, th, call in parts:
        trained = all(mask[i] for i in th) and all(mask[i] for i in call)
        silent = not any(mask[i] for i in th) and not any(mask[i] for i in call)
        check(trained if s == "natural" else silent, f"  {s} step {'trained' if s == 'natural' else 'zero loss'} after the cut")
    check(ids == full_ids[:len(ids)], "  the cut render is a token prefix of the full render")
    try:
        A.render(long_ps, None, tok, tmpl, tools, 100, per_step=True)
        check(False, "  nothing fits: rejected")
    except A.Bad as e:
        check(str(e) == "too_long", f"  nothing fits: rejected ({e})")
    try:
        A.render(long_ps, None, tok, tmpl, tools, limit, per_step=True, whole_only=True)
        check(False, "  --whole-only: a run that needs a cut is rejected")
    except A.Bad as e:
        check(str(e) == "too_long_whole", f"  --whole-only: a run that needs a cut is rejected ({e})")
    ids_w, _, src_w, _, _ = A.render(long_ps, None, tok, tmpl, tools, len(full_ids), per_step=True, whole_only=True)
    check(ids_w == full_ids and src_w[-1] == "final", "  --whole-only: a run that fits is kept whole, finish included")

    print("4d teacher conversations: 'teacher' trained, 'teacher_silent' (no reasoning) history only")
    tc = with_reasoning(base, ["teacher", "teacher_silent"])
    tc["per_step"] = True
    for m in tc["messages"]:
        if m.get("reasoning_source") == "teacher_silent":
            m["reasoning_content"] = ""
    ids, mask, src, _, _ = A.render(tc, None, tok, tmpl, tools, 10 ** 6, per_step=True)
    spans = step_token_spans(ids, tok)
    n_t = n_s = 0
    for span, s in zip(spans, src):
        if s == "teacher":
            th = A.thought_span(ids, span)
            call = [i for i in span if i >= (th[-1] if th else 0)]
            n_t += 1
            check(bool(th) and all(mask[i] for i in th) and all(mask[i] for i in call[1:]), "  teacher thought+call trained")
        elif s == "teacher_silent":
            n_s += 1
            check(not A.thought_span(ids, span) and not any(mask[i] for i in span),
                  "  silent step: no thought block, zero loss")
    check(n_t > 0 and n_s > 0, f"  both kinds present ({n_t} teacher, {n_s} silent)")
    for name, mutate, want in (
            ("silent step with reasoning", lambda m: m.update(reasoning_content="x") if m.get("reasoning_source") == "teacher_silent" else None, "silent_step_with_reasoning"),
            ("teacher step without reasoning", lambda m: m.update(reasoning_content="") if m.get("reasoning_source") == "teacher" else None, "step_without_reasoning")):
        bad = copy.deepcopy(tc)
        for m in bad["messages"]:
            mutate(m)
        try:
            A.render(bad, None, tok, tmpl, tools, 10 ** 6, per_step=True)
            check(False, f"  {name} rejected")
        except A.Bad as e:
            check(str(e) == want, f"  {name} rejected ({e})")
    try:
        A.render(tc, None, tok, tmpl, tools, 10 ** 6)
        check(False, "  teacher record needs --per-step")
    except A.Bad as e:
        check(str(e).startswith("step_source_"), f"  teacher record needs --per-step ({e})")

    print("5 gate rejections")
    no_reason = with_reasoning(base, ["natural"])
    next(m for m in no_reason["messages"] if m["role"] == "assistant" and m.get("tool_calls"))["reasoning_content"] = " "
    for name, conv, want in (("diag incomplete", with_reasoning(base, ["natural"], complete=False), "not_complete"),
                             ("missing reasoning", no_reason, "step_without_reasoning"),
                             ("unknown source", with_reasoning(base, ["guessed"]), "step_source_guessed"),
                             ("retired source", with_reasoning(base, ["rationalized"]), "step_source_rationalized")):
        try:
            A.render(conv, None, tok, tmpl, tools, 16384)
            check(False, f"  {name} rejected")
        except A.Bad as e:
            check(str(e) == want, f"  {name} rejected ({e})")

    print("6 rehearsal validation")
    good = {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1], "arm": "main"}
    for name, row, want in (("shape", dict(good, loss_mask=[0, 1]), "rehearsal_shape"),
                            ("values", dict(good, loss_mask=[0, 2, 1]), "rehearsal_mask_values"),
                            ("nothing trained", dict(good, loss_mask=[0, 0, 0]), "rehearsal_nothing_trained"),
                            ("too long", dict(good, input_ids=[1] * 9, loss_mask=[1] * 9), "rehearsal_too_long"),
                            ("teacher arm", dict(good, arm="teacher"), "rehearsal_is_teacher_data")):
        try:
            A.check_rehearsal_row(row, 8)
            check(False, f"  {name} rejected")
        except A.Bad as e:
            check(str(e) == want, f"  {name} rejected ({e})")
    A.check_rehearsal_row(good, 8)
    check(True, "  good row accepted")

    work = Path(tempfile.mkdtemp())
    tools_arg = ["--tools", str(ROOT / "research/teacher/v8_tools.json")]
    convs = [json.loads(l) for l in open(ROOT / "research/teacher/converted_sample.jsonl", encoding="utf-8")][:6]
    out = work / "sft" / "v1"

    def bundles():
        return sorted(p.name for p in out.parent.glob(out.name + "-*") if p.is_dir())

    def snapshot(b):
        return {f.name: f.read_bytes() for f in b.iterdir()}

    print("7a first successful run = the previous valid dataset")
    good_in = work / "good.jsonl"
    good_in.write_text(json.dumps(with_reasoning(convs[0], ["natural"])) + "\n", encoding="utf-8")
    A.assemble(A.parse(["--reasoned", str(good_in), "--out", str(out)] + tools_arg))
    old = A.current_bundle(out)
    check(old is not None and (old / "sft.jsonl").exists() and (old / "manifest.json").exists(), "  pointer -> bundle with data + manifest")
    old_files = snapshot(old)

    print("7b failure while writing data (corrupt second record)")
    broken = work / "broken.jsonl"
    broken.write_text(json.dumps(with_reasoning(convs[1], ["natural"])) + "\n{not json\n", encoding="utf-8")
    try:
        A.assemble(A.parse(["--reasoned", str(broken), "--out", str(out)] + tools_arg))
        check(False, "  corrupt input raises")
    except json.JSONDecodeError:
        check(True, "  corrupt input raises")
    check(A.current_bundle(out) == old and snapshot(old) == old_files, "  pointer and previous bundle untouched")
    check(bundles() == [old.name], "  no partial bundle left behind")

    print("7c failure at the promotion step")
    real_promote = A.promote

    def boom(*_a, **_k):
        raise OSError("injected: pointer switch failed")
    A.promote = boom
    try:
        A.assemble(A.parse(["--reasoned", str(good_in), "--out", str(out)] + tools_arg))
        check(False, "  promotion failure raises")
    except OSError:
        check(True, "  promotion failure raises")
    finally:
        A.promote = real_promote
    check(A.current_bundle(out) == old and snapshot(old) == old_files, "  pointer and previous bundle untouched")
    check(bundles() == [old.name], "  the complete-but-unpromoted bundle was removed")

    print("7d all-rejected run")
    bad_in = work / "bad.jsonl"
    bad_in.write_text(json.dumps(with_reasoning(base, ["natural"], complete=False)) + "\n", encoding="utf-8")
    try:
        A.assemble(A.parse(["--reasoned", str(bad_in), "--out", str(out)] + tools_arg))
        check(False, "  all-rejected run raises")
    except RuntimeError:
        check(True, "  all-rejected run raises")
    check(A.current_bundle(out) == old and bundles() == [old.name], "  previous dataset still current, nothing added")

    print("8 end to end (promotes a new bundle)")
    recs = [with_reasoning(convs[0], ["natural"]), with_reasoning(convs[1], ["natural"]),
            with_reasoning(convs[2], ["natural", "prefilled"]), with_reasoning(convs[3], ["natural"], complete=False),
            with_reasoning(convs[0], ["natural"])]                       # a repeated conversation (re-run notebook)
    inp = work / "reasoned.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    reh = work / "reh.jsonl"
    reh.write_text(json.dumps(good) + "\n" + json.dumps(dict(good, loss_mask=[0, 0, 0])) + "\n", encoding="utf-8")
    m = A.assemble(A.parse(["--reasoned", str(inp), "--rehearsal", str(reh), "--out", str(out), "--assisted", "mask"]
                           + tools_arg))
    new = A.current_bundle(out)
    check(new is not None and new != old and str(new) == m["bundle"], "  pointer moved to the new bundle")
    check(old.exists() and snapshot(old) == old_files, "  previous bundle kept intact")
    rows = [json.loads(l) for l in open(new / "sft.jsonl", encoding="utf-8")]
    check(m["teacher_in"] == 5 and m["teacher_kept"] == 3 and m.get("reject:not_complete") == 1
          and m.get("reject:duplicate_conversation") == 1, "  teacher counts add up (duplicate rejected)")
    check(m["rehearsal_in"] == 2 and m["rehearsal_rows"] == 2 and m.get("reject:rehearsal_nothing_trained") == 1,
          "  rehearsal counts add up (1 valid row x repeat 2)")
    check(len(rows) == 3 + 2 and json.loads((new / "manifest.json").read_text())["teacher_kept"] == 3,
          "  rows match the manifest in the same bundle")
    r = rows[2]                                                     # natural + prefilled record (--assisted mask)
    spans = step_token_spans(r["input_ids"], tok)
    msgs = [x for x in recs[2]["messages"] if x["role"] == "assistant"]
    for span, msg in zip(spans, msgs):
        if not msg.get("tool_calls"):
            continue
        th = A.thought_span(r["input_ids"], span)
        text = tok.decode([r["input_ids"][i] for i in th])
        want = msg["reasoning_content"].split(" (")[0]
        check(want in text, f"  decoded thought contains its reasoning ({msg['reasoning_source']})")
        lossy = any(r["loss_mask"][i] for i in th)
        check(lossy == (msg["reasoning_source"] == "natural"), f"  thought loss matches source ({msg['reasoning_source']})")
        trained = tok.decode([r["input_ids"][i] for i in span if r["loss_mask"][i]])
        check(msg["tool_calls"][0]["function"]["name"] in trained, "  trained tokens contain the tool name")
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
