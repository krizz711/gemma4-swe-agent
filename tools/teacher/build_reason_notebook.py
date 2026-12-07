"""Stage B (v4): Gemma writes the reasoning for every converted teacher step, in its own voice and native format.

For each conversation (tools/teacher/convert.py output, built for the v11 bundle), step by step, with Gemma's earlier
thoughts kept in the history exactly as the scorer sends them (reasoning + reasoning_content):
  1. natural    Gemma's next move on the true context (N_NATURAL samples). If its own call does the same thing as the
                teacher's (consistency.py, strict), keep that thought.
  2. hinted     else the planning note naming the next call is appended to the last message; one sample; the call
                must match, the thought must never reveal the note, and the thought must pass the follow check.
  3. prefilled  else Gemma writes ONLY its thought, in its native thought channel: the SERVER's own token ids for the
                context with the note, then `<|channel>thought\\n`, generated until `<channel|>`. Up to N_PREFILL tries;
                one is kept if it finished, never reveals the note, does not announce another action, and passes the
                follow check. This covers steps Gemma would not take itself (at edit steps it chose to read more 57/94
                times, and 21/40 times even when the note gave it the exact edit).
  4. dropped    else the conversation is dropped (DIAG keeps it, marked complete: false; the assembler refuses it).
     --per-step (v5, after diag5: no conversation had every step pass) keeps every conversation instead. A step with
     no passing thought keeps a CONTEXT thought (the first clean prefilled one, else a natural one) so the history
     looks as it does at inference; the assembler gives those steps zero loss and trains only the passing steps.
     Edits match on file + region (consistency region_only): the teacher's text is what training should teach.
     Repro-script steps (0/13 matched in diag5) only get a context thought.
Follow check (v4, after diag3): the note is removed, the thought is placed in the context exactly as the template
renders a past thought, and Gemma continues; all N_FOLLOW of its calls (gemma_calls.parse_call on the raw text) must
match the teacher's. In diag3, prefilled thoughts accepted without it often ended "let me look at the file again"
before an edit: training those pairs would teach a thought that does not lead to its action.
A render check runs first: the server's exact token ids (/tokenize) vs the local render our training renderer uses
(chat template + one <bos>), with the first divergence decoded. Results: verify_render.json.
Writes reasoned.jsonl, reason_steps.jsonl, reason_attempts.jsonl (every attempt, full thoughts), reason_stats.json.
Usage: python tools/teacher/build_reason_notebook.py --data munalsingh/g4-teacher-v1 --data-file converted_v11.jsonl
       --slug g4-teacher-reason-diag3 --shard 2/3 --max-convs 20 --diag [--push]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_eval_notebook import DOCKER, SETUP  # noqa: E402

SERVE = r'''
# Fail fast, BEFORE the 10-minute model load: a teammate without access to our private dataset gets no files here.
import json
_hits = glob.glob(f'/kaggle/input/**/{DATA_FILE}', recursive=True) + glob.glob(f'/kaggle/input/**/{TOOLS_FILE}', recursive=True)
assert len(_hits) >= 2, (f'input files {DATA_FILE} / {TOOLS_FILE} not attached: the dataset must be shared with this '
                         f'Kaggle account (found {_hits}; inputs: {sorted(glob.glob("/kaggle/input/*/*"))[:20]})')
from adk_submission import VllmConfig, VllmServer
from transformers import AutoTokenizer
import torch, urllib.request
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(next(iter(glob.glob('/kaggle/input/models/**/gemma-4-31b-it-qat-w4a16-ct/*', recursive=True))))
assert torch.cuda.device_count() == 4, f'expected 4xL4, got {torch.cuda.device_count()}'
TOK = AutoTokenizer.from_pretrained(str(MODEL_PATH))
vllm_cfg = VllmConfig(model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4',
                      reasoning_parser='gemma4', default_chat_template_kwargs={'enable_thinking': True},
                      max_model_len=32768, gpu_memory_utilization=0.80, enable_auto_tool_choice=True,
                      tensor_parallel_size=4, startup_timeout=60 * 25)
SERVER = VllmServer(vllm_cfg); SERVER.start()
MODEL_ID = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/v1/models').read())['data'][0]['id']
print('vLLM up; session', round(time.time() - T0), 's; model', MODEL_ID)
'''

HELPERS = r'''
import copy, random, threading
from concurrent.futures import ThreadPoolExecutor
CONVS = [json.loads(l) for l in open(next(iter(glob.glob(f'/kaggle/input/**/{DATA_FILE}', recursive=True))), encoding='utf-8')]
CONVS = CONVS[SHARD_I::SHARD_N][SKIP:SKIP + MAX_CONVS]
TOOLS = json.loads(open(next(iter(glob.glob(f'/kaggle/input/**/{TOOLS_FILE}', recursive=True)))).read())
_sys = {c['messages'][0]['content'] for c in CONVS}
print(len(CONVS), 'conversations;', len(_sys), 'distinct system message(s); mentions verify:',
      any('verify' in s.split('You are an agent')[0] for s in _sys))
LEAK = ('planning note', 'not part of the tool output')
FLAG = ('note says', 'the note', 'i was told', 'as instructed', 'the next call will be', 'hint')   # logged, not rejected
EDIT_WORDS = ('edit', 'modif', 'change', 'replace', 'update', 'fix', 'add ', 'implement', 'insert', 'remove', 'rewrite',
              'apply', 'patch')
OTHER_INTENT = ('let me read', 'let me look', 'let me view', 'i will read', "i'll read", 'let me check the',
                'let me see', 'look at the', 'view the', 'let me search', "i'll search", 'i will search', 'grep for',
                'let me find', 'verify skill', 'run verify', 'run the verify')
LAST_PROMPT_TOKENS = {}

def http(path, body):
    req = urllib.request.Request('http://127.0.0.1:8000' + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    # 1800 s: at concurrency 16 a long natural answer (8192 tokens) can take ~15 min; ps0-2 lost 17 conversations
    # to the old 900 s timeout
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())

def as_sent(msgs):
    """Messages exactly as the scorer's LiteLLM sends them: each past thought in BOTH `reasoning_content` and
    `reasoning`. With only reasoning_content (diag 1), Gemma made most later calls with no thought at all."""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k != 'reasoning_source'}      # our bookkeeping, not for vLLM
        if m.get('role') == 'assistant' and m.get('reasoning_content'):
            m['reasoning'] = m['reasoning_content']
        out.append(m)
    return out

def ask(msgs, n, temp):
    out = http('/v1/chat/completions', dict(model=MODEL_ID, messages=as_sent(msgs), tools=TOOLS, temperature=temp,
               top_p=0.95, n=n, max_tokens=8192, chat_template_kwargs={'enable_thinking': True},
               thinking_token_budget=2048))
    LAST_PROMPT_TOKENS[threading.get_ident()] = (out.get('usage') or {}).get('prompt_tokens')
    res = []
    for ch in out['choices']:
        m = ch['message']
        tc = (m.get('tool_calls') or [None])[0]
        res.append(((m.get('reasoning_content') or m.get('reasoning') or '').strip(),
                    {'name': tc['function']['name'], 'arguments': tc['function']['arguments']} if tc else {'name': None}))
    return res

def describe(call):
    a = call['arguments'] if isinstance(call['arguments'], dict) else json.loads(call['arguments'] or '{}')
    if call['name'] == 'run_command':
        return 'run_command with the command: ' + a.get('command', '')
    if call['name'] == 'run_skill_script':
        x = a.get('args', {})
        return (f"edit-lines on {x.get('file')} lines {x.get('start')}-{x.get('end')}, replacing them with:\n"
                + str(x.get('text', '')))
    return call['name']

def with_note(msgs, call):
    m = copy.deepcopy(msgs)
    note = f'\n\n(Planning note, not part of the tool output: the next call will be {describe(call)})'
    last = m[-1]
    if last['role'] == 'tool':
        try:
            d = json.loads(last['content'])
            key = 'stdout' if 'stdout' in d else ('error_message' if 'error_message' in d else None)
            if key is None:
                raise ValueError
            d[key] = (d[key] or '') + note
            last['content'] = json.dumps(d, ensure_ascii=False)
        except Exception:
            last['content'] = str(last['content']) + note
    else:
        last['content'] = str(last['content']) + note
    return m

def server_tokens(msgs):
    """The server's own token ids for this chat prompt (its template, its tokenizer, generation prompt included)."""
    r = http('/tokenize', dict(model=MODEL_ID, messages=as_sent(msgs), tools=TOOLS, add_generation_prompt=True,
                               chat_template_kwargs={'enable_thinking': True}))
    return r['tokens']

def parse_args(msgs):
    """vLLM turns history tool-call argument strings into objects before templating (as render_sft does)."""
    m = copy.deepcopy(msgs)
    for x in m:
        for tc in x.get('tool_calls') or []:
            a = tc.get('function', {}).get('arguments')
            if isinstance(a, str):
                try:
                    tc['function']['arguments'] = json.loads(a)
                except Exception:
                    pass
    return m

def as_parts(msgs):
    """String contents as one text part each, as vLLM templates them (render_sft.as_served does the same)."""
    m = copy.deepcopy(msgs)
    for x in m:
        if isinstance(x.get('content'), str):
            x['content'] = [{'type': 'text', 'text': x['content']}]
    return m

def local_tokens(msgs):
    """The render our TRAINING renderer uses (render_sft.render_ids): parsed arguments, contents as text parts,
    chat template, then exactly one <bos> in front."""
    text = TOK.apply_chat_template(as_parts(parse_args(as_sent(msgs))), tools=TOOLS, add_generation_prompt=True,
                                   tokenize=False, enable_thinking=True)
    if not text.startswith('<bos>'):
        text = '<bos>' + text
    return TOK(text, add_special_tokens=False)['input_ids']

THOUGHT_OPEN = TOK('<|channel>thought\n', add_special_tokens=False)['input_ids']
THOUGHT_CLOSE_ID = TOK.convert_tokens_to_ids('<channel|>')

def prefill(ctx, teacher):
    """Gemma writes only its thought, in the thought channel, for the context with the note."""
    ids = server_tokens(with_note(ctx, teacher))
    out = http('/v1/completions', dict(model=MODEL_ID, prompt=ids + THOUGHT_OPEN, max_tokens=2048, temperature=TEMP,
                                       top_p=0.95, stop_token_ids=[THOUGHT_CLOSE_ID]))
    ch = out['choices'][0]
    return (ch.get('text') or '').strip(), ch.get('finish_reason')

TOOL_CALL_CLOSE_ID = TOK.convert_tokens_to_ids('<tool_call|>')
TURN_CLOSE_ID = TOK.convert_tokens_to_ids('<turn|>')

def follow(ctx, thought, n):
    """The calls Gemma makes right after THIS thought on the true context, without the note (n samples): the
    thought is rendered exactly as the template renders a past thought, and the server continues from `<channel|>`.
    An assisted thought is kept only if every sample is the teacher's call, i.e. the thought itself leads there."""
    ids = server_tokens(ctx) + TOK('<|channel>thought\n' + thought + '\n<channel|>', add_special_tokens=False)['input_ids']
    out = http('/v1/completions', dict(model=MODEL_ID, prompt=ids, max_tokens=2048, temperature=TEMP, top_p=0.95, n=n,
                                       stop_token_ids=[TOOL_CALL_CLOSE_ID, TURN_CLOSE_ID], skip_special_tokens=False))
    res = []
    for ch in out['choices']:
        text = ch.get('text') or ''
        at = text.find('<|tool_call>')
        c = parse_call(text[at:]) if at >= 0 else None
        res.append({'name': c['name'], 'arguments': json.dumps(c['arguments'])} if c else
                   {'name': None, 'raw': text[:300]})
    return res

def matches(teacher, call, fix):
    """Edits match on file + region (the teacher's text is what training teaches); every other kind stays strict."""
    return bool(call.get('name')) and consistent(teacher, call, fix, region_only=kind(teacher)[0] == 'edit')

def follows(teacher, calls, fix):
    return len(calls) == N_FOLLOW and all(matches(teacher, c, fix) for c in calls)

def intent_ok(t, k):
    """False if the thought ends by announcing a different action than the teacher's step."""
    tail = t.lower()[-500:]
    if any(w in tail for w in ('verify skill', 'run verify', 'run the verify')):
        return False
    if k == 'edit':
        last = '.'.join(tail.split('.')[-3:])
        if any(w in last for w in OTHER_INTENT) and not any(w in last for w in EDIT_WORDS):
            return False
    return True

STATS = collections.Counter()
LOCK = threading.Lock()
# 'w', not 'a': re-running this cell starts clean instead of appending duplicates (assemble_sft also rejects repeats)
OUT = open('/kaggle/working/reasoned.jsonl', 'w', encoding='utf-8')
STEPS = open('/kaggle/working/reason_steps.jsonl', 'w', encoding='utf-8')
ATT = open('/kaggle/working/reason_attempts.jsonl', 'w', encoding='utf-8')

def log_attempt(conv, i, k, mode, teacher, call, t, ok, extra=None):
    with LOCK:
        ATT.write(json.dumps(dict({
            'id': conv['instance_id'], 'step': i, 'teacher_kind': k, 'mode': mode,
            'model_kind': kind(call)[0] if call and call.get('name') else None, 'consistent': ok,
            'leak': [x for x in LEAK if x in (t or '').lower()], 'flags': [x for x in FLAG if x in (t or '').lower()],
            'thought': t or '', 'call': json.dumps(call) if call else None, 'teacher_call': json.dumps(teacher),
            'prompt_tokens': LAST_PROMPT_TOKENS.get(threading.get_ident())}, **(extra or {})), ensure_ascii=False) + '\n')
        ATT.flush()

def process(conv):
    if time.time() > T0 + SESSION_CAP_S:
        return
    msgs = conv['messages']
    fix = conv.get('fix_files', [])
    complete = True
    for i, m in enumerate(msgs):
        if m['role'] != 'assistant' or not m.get('tool_calls'):
            continue
        tc = m['tool_calls'][0]['function']
        teacher = {'name': tc['name'], 'arguments': tc['arguments']}
        k = kind(teacher)[0]
        ctx = msgs[:i]
        src, thought = None, None
        context_thought = None        # PER_STEP: the thought kept (untrained) in the history when no thought passes
        # PER_STEP: repro scripts never matched (diag5 0/13, ps0-2 0/103: Gemma always writes its own), so they only
        # get a context thought. Every other kind gets all N_PREFILL tries: cutting them to 1 for non-edit steps
        # (ps0-2) dropped the pass rate from 46% to 19% and saved almost no time.
        assisted = not (PER_STEP and k == 'script_write')

        def attempt():
            src, thought, context_thought = None, None, None
            for t, call in ask(ctx, N_NATURAL, TEMP):
                ok = bool(t) and matches(teacher, call, fix)
                log_attempt(conv, i, k, 'natural', teacher, call, t, ok)
                if ok and src is None:
                    src, thought = 'natural', t
            if src is None and assisted:
                for t, call in ask(with_note(ctx, teacher), 1, TEMP):
                    ok = bool(t) and matches(teacher, call, fix) and not any(x in t.lower() for x in LEAK)
                    fol = follow(ctx, t, N_FOLLOW) if ok else []
                    fok = ok and follows(teacher, fol, fix)
                    log_attempt(conv, i, k, 'hinted', teacher, call, t, fok,
                                {'with_note_ok': ok, 'follow': [json.dumps(c) for c in fol]})
                    if fok:
                        src, thought = 'hinted', t
            tries = 0
            n_tries = N_PREFILL if assisted else 1
            while src is None and tries < n_tries:
                tries += 1
                t, finish = prefill(ctx, teacher)
                ok = bool(t) and finish == 'stop' and not any(x in t.lower() for x in LEAK) and intent_ok(t, k)
                fol = follow(ctx, t, N_FOLLOW) if ok and assisted else []
                fok = ok and assisted and follows(teacher, fol, fix)
                log_attempt(conv, i, k, 'prefilled', teacher, None, t, fok,
                            {'finish': finish, 'intent_ok': intent_ok(t, k) if t else None, 'try': tries,
                             'basic_ok': ok, 'follow': [json.dumps(c) for c in fol]})
                if fok:
                    src, thought = 'prefilled', t
                elif ok and context_thought is None:
                    context_thought = t
            if src is None and PER_STEP and context_thought is None:
                # last resort for the history: Gemma's own natural thought at this point (never trained)
                context_thought = next((t for t, _ in ask(ctx, 1, TEMP) if t and not any(x in t.lower() for x in LEAK)), None)
            return src, thought, context_thought

        # a server error (ps0-2: 17 timeouts) retries the step once before the conversation is given up
        for retry in (0, 1):
            try:
                src, thought, context_thought = attempt()
                break
            except Exception as e:
                with LOCK:
                    STATS['error_retried' if retry == 0 else 'error'] += 1
                    STATS['error:' + type(e).__name__] += 1
                if retry:
                    return
                time.sleep(30)
        with LOCK:
            STATS[f'{k}:{src}'] += 1
            STEPS.write(json.dumps({'id': conv['instance_id'], 'step': i, 'kind': k, 'source': src,
                                    'thought_chars': len(thought or '')}) + '\n'); STEPS.flush()
        if src is None:
            complete = False
            if PER_STEP and context_thought:
                # kept in the history so later steps see a thought here, as at inference; the assembler gives it no loss
                m['reasoning_content'] = context_thought
                m['reasoning_source'] = 'context'
                continue
            if not DIAG and not PER_STEP:
                with LOCK:
                    STATS['conv_dropped'] += 1
                return
            continue
        m['reasoning_content'] = thought
        m['reasoning_source'] = src
    with LOCK:
        STATS['conv_kept' if complete else ('conv_per_step' if PER_STEP else 'conv_incomplete_diag')] += 1
        conv['complete'] = complete
        conv['per_step'] = PER_STEP
        OUT.write(json.dumps(conv, ensure_ascii=False) + '\n'); OUT.flush()
'''

VERIFY = r'''
# Render check: the server's exact token ids vs the render our training renderer uses, at several steps of a few
# conversations; /tokenize vs a real chat request's prompt_tokens confirms /tokenize renders what chat requests get.
VER = []
for conv in CONVS[:4]:
    asst = [i for i, m in enumerate(conv['messages']) if m['role'] == 'assistant' and m.get('tool_calls')]
    for i in sorted({asst[0], asst[len(asst) // 2], asst[-1]}):
        ctx = conv['messages'][:i]
        rec = {'id': conv['instance_id'], 'step': i}
        try:
            s = server_tokens(ctx)
            l = local_tokens(ctx)
            chat = http('/v1/chat/completions', dict(model=MODEL_ID, messages=as_sent(ctx), tools=TOOLS, max_tokens=1,
                                                     chat_template_kwargs={'enable_thinking': True}))
            d = next((j for j, (a, b) in enumerate(zip(s, l)) if a != b), None)
            if d is None and len(s) != len(l):
                d = min(len(s), len(l))
            rec.update(n_server=len(s), n_local=len(l), n_chat=(chat.get('usage') or {}).get('prompt_tokens'),
                       identical=s == l, first_diff=d)
            if d is not None:
                rec['server_window'] = TOK.convert_ids_to_tokens(s[max(0, d - 4):d + 4])
                rec['local_window'] = TOK.convert_ids_to_tokens(l[max(0, d - 4):d + 4])
        except Exception as e:
            rec['error'] = f'{type(e).__name__}: {str(e)[:300]}'
        VER.append(rec)
        print(json.dumps(rec)[:400], flush=True)
# Follow smoke: the raw completion after a thought must come back with its special tokens (<|tool_call>, <|"|>),
# or parse_call reads nothing and every assisted thought would be rejected. Stop here instead of wasting the session.
_c0 = CONVS[0]['messages']
_i0 = next(i for i, m in enumerate(_c0) if m['role'] == 'assistant' and m.get('tool_calls'))
_fs = follow(_c0[:_i0], 'I will search the repository for the function the issue names.', 2)
VER.append({'follow_smoke': _fs})
Path('/kaggle/working/verify_render.json').write_text(json.dumps(VER, indent=1))
print('render check:', sum(r.get('identical', False) for r in VER), 'identical of', len(VER) - 1,
      '| tokenize == chat prompt:', sum(r.get('n_server') == r.get('n_chat') for r in VER), '| follow smoke:', _fs)
assert any(c.get('name') for c in _fs), f'follow() parsed no call from the raw completion: {_fs}'
'''

RUN = r'''
with ThreadPoolExecutor(CONC) as ex:
    for j, _ in enumerate(ex.map(process, CONVS)):
        if (j + 1) % 5 == 0:
            print(f'{j + 1}/{len(CONVS)} done at {time.time() - T0:.0f}s', dict(STATS), flush=True)
OUT.close(); STEPS.close(); ATT.close()
Path('/kaggle/working/reason_stats.json').write_text(json.dumps(dict(STATS), indent=1))
print('final', dict(STATS))
'''

REASON = HELPERS + RUN          # what the local dry test executes (it stubs the model calls)

SUMMARY = r'''
kinds = sorted({k.split(':')[0] for k in STATS if ':' in k and not k.startswith('error')})
print('per step kind: natural / hinted / prefilled / failed')
for k in kinds:
    v = [STATS.get(f'{k}:{s}', 0) for s in ('natural', 'hinted', 'prefilled', 'None')]
    print(f'  {k:13s}', '  '.join(f'{x:4d}' for x in v))
print('conversations kept', STATS.get('conv_kept', 0), 'dropped', STATS.get('conv_dropped', 0),
      'incomplete (diag)', STATS.get('conv_incomplete_diag', 0))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="owner/slug of the dataset with the converted conversations")
    ap.add_argument("--data-file", default="converted_v11.jsonl")
    ap.add_argument("--tools-file", default="v8_tools.json")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--max-convs", type=int, default=400)
    ap.add_argument("--shard", default="0/1", help="i/n: this notebook takes conversations i, i+n, i+2n, ...")
    ap.add_argument("--skip", type=int, default=0, help="skip this shard's first N conversations (already processed)")
    ap.add_argument("--natural", type=int, default=2)
    ap.add_argument("--follow", type=int, default=2, help="samples of the call after an assisted thought; all must match")
    ap.add_argument("--prefill-tries", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--cap-min", type=float, default=170)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true")
    ap.add_argument("--diag", action="store_true", help="never drop a conversation; log every attempt for diagnosis")
    ap.add_argument("--per-step", action="store_true",
                    help="keep every conversation; a step with no passing thought keeps a context thought "
                         "(reasoning_source 'context', untrained) and the assembler trains only the passing steps")
    a = ap.parse_args()
    # module body without its docstring and __future__ import (that import is a SyntaxError anywhere but a cell's top)
    consistency_src = (HERE / "consistency.py").read_text(encoding="utf-8").split('"""', 2)[2]
    consistency_src = consistency_src.replace("from __future__ import annotations\n", "")
    calls_src = (HERE / "gemma_calls.py").read_text(encoding="utf-8").split('"""', 2)[2]
    si, sn = (int(x) for x in a.shard.split("/"))
    cfg = (f"SHARD_I = {si}\nSHARD_N = {sn}\nDIAG = {a.diag!r}\nPER_STEP = {a.per_step!r}\n"
           f"DATA_FILE = {a.data_file!r}\nTOOLS_FILE = {a.tools_file!r}\nMAX_CONVS = {a.max_convs}\nSKIP = {a.skip}\n"
           f"N_NATURAL = {a.natural}\nN_FOLLOW = {a.follow}\nN_PREFILL = {a.prefill_tries}\n"
           f"TEMP = {a.temp}\nCONC = {a.conc}\nSESSION_CAP_S = {int(a.cap_min * 60)}\n")
    cells = [("markdown", "# Stage B v4: Gemma-voiced reasoning for converted teacher steps (follow-checked)"),
             ("code", cfg), ("code", SETUP), ("code", "import collections\n" + consistency_src),
             ("code", calls_src), ("code", SERVE),
             ("code", HELPERS), ("code", VERIFY), ("code", RUN), ("code", SUMMARY)]
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n"),
                     **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    lint = subprocess.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE.parent / "lint_notebook.py"), str(out)],
                          capture_output=True, text=True)
    print(f"wrote {out}\n{lint.stdout.strip()}")
    if lint.returncode != 0 or not a.push:
        return lint.returncode
    meta = {"id": f"munalsingh/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": not a.park, "enable_tpu": False,
            "enable_internet": False, "docker_image": DOCKER,
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", a.data],
            "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
            "model_sources": ["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"]}
    if not a.park:
        meta["machine_shape"] = "NvidiaL4"
    tmp = Path(tempfile.mkdtemp(prefix="kpush_"))
    shutil.copy(out, tmp / f"{a.slug}.ipynb")
    (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp), "-t",
                        str(int(a.cap_min * 60 + 1500))], env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print((r.stdout or "").strip(), (r.stderr or "").strip()[-600:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
