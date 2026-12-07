"""Nudge-replay notebook: does a supervisor line inside a tool output make Gemma edit instead of reading on?

Each decision point (tools/replay/extract_points.py) is a recorded request where the run had already read the gold
fix region but kept exploring. The notebook serves the model exactly as the scorer does, re-asks every point under
  base      the request unchanged (resampled: how often the model edits on its own here)
  generic   a [SUPERVISOR] line appended to the last tool output: reads so far, empty diff, edit now
  specific  the same line plus the region the run has read most (file and lines; a real supervisor knows this)
and records whether the next call is an edit, and whether that edit lands in the gold region.
Usage: python tools/replay/build_replay_notebook.py --data munalsingh/g4-replay-points --slug g4-nudge-replay [--push]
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
from adk_submission import VllmConfig, VllmServer
import torch
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(next(iter(glob.glob('/kaggle/input/models/**/gemma-4-31b-it-qat-w4a16-ct/*', recursive=True))))
assert torch.cuda.device_count() == 4, f'expected 4xL4, got {torch.cuda.device_count()}'
# Scorer settings (HARNESS_README 3.1): bf16 KV at 0.80, no adapters.
vllm_cfg = VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1',
    tool_call_parser='gemma4', reasoning_parser='gemma4',
    default_chat_template_kwargs={'enable_thinking': True},
    max_model_len=32768, gpu_memory_utilization=0.80,
    enable_auto_tool_choice=True, tensor_parallel_size=4, startup_timeout=60 * 25,
)
t_load = time.time()
SERVER = VllmServer(vllm_cfg)
SERVER.start()
print(f'vLLM up in {time.time()-t_load:.0f}s at {SERVER.base_url}; session at {time.time()-T0:.0f}s')
import json, urllib.request
MODEL_ID = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/v1/models').read())['data'][0]['id']
print('model id', MODEL_ID)
'''

REPLAY = r'''
import random, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
PTS = [json.loads(l) for l in open(next(iter(glob.glob(f'/kaggle/input/**/{DATA_FILE}', recursive=True))), encoding='utf-8')]
print(len(PTS), 'points')
NUDGE = ('[SUPERVISOR] {reads} reads and {searches} searches so far, and the diff is still empty. Runs that keep '
         'reading end with an empty diff and score zero. You have already read the code that matters: make your best '
         'fix now. Your next call is edit-lines on lines you have read. You can refine it afterwards.')

def nudged(p, cond):
    msgs = json.loads(json.dumps(p['messages']))
    if cond == 'base':
        return msgs
    line = NUDGE.format(reads=p['reads'], searches=p['searches'])
    if cond == 'specific' and p.get('most_read'):
        f, a, b = p['most_read']
        line += f' The code you have read most: {f}' + (f' lines {a}-{b}.' if a and b else '.')
    last = msgs[-1]
    try:
        d = json.loads(last['content'])
        key = 'stdout' if 'stdout' in d else ('error_message' if 'error_message' in d else None)
        if key is None:
            raise ValueError
        d[key] = (d[key] or '') + '\n\n' + line
        last['content'] = json.dumps(d, ensure_ascii=False)
    except Exception:
        last['content'] = str(last.get('content') or '') + '\n\n' + line
    return msgs

def is_test(path):
    return bool(re.search(r'(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)', path))

def judge(p, msg):
    """-> dict(kind, edit, gold_edit, file, start, end)"""
    tcs = (msg or {}).get('tool_calls') or []
    if not tcs:
        return dict(kind='none', edit=False, gold_edit=False)
    fn = tcs[0]['function']
    try:
        a = json.loads(fn.get('arguments') or '{}')
    except Exception:
        a = {}
    name = fn.get('name')
    kind = name
    if name == 'run_skill_script':
        skill = str(a.get('skill_name', ''))
        args = a.get('args') if isinstance(a.get('args'), dict) else {}
        if 'edit' in skill and 'text' in args:
            f = re.sub(r'^(\./)+', '', str(args.get('file', '')).replace('/workspace/', ''))
            try:
                s, e = int(args.get('start')), int(args.get('end'))
            except Exception:
                s = e = None
            gold = p['gold'].get(f) or []
            g = s is not None and any(s <= hb + 15 and e >= ha - 15 for ha, hb in gold)
            if f in p['gold'] and s == 1 and e == 0:
                g = False
            return dict(kind='edit', edit=True, gold_edit=bool(g), file=f, start=s, end=e, test_file=is_test(f))
        kind = 'skill:' + skill
    elif name == 'run_command':
        c = str(a.get('command', ''))
        kind = ('read' if re.search(r'\bnl -ba|sed -n|\bcat\s+\S+\.py', c) else 'search' if re.search(r'\b(grep|find|ls|rg)\b', c)
                else 'experiment' if re.search(r'python', c) else 'cmd')
    return dict(kind=kind, edit=False, gold_edit=False)

OUT = open('/kaggle/working/replay_results.jsonl', 'a', encoding='utf-8')
LOCK = threading.Lock()
def ask(p, cond, k):
    body = dict(model=MODEL_ID, messages=nudged(p, cond), tools=p['tools'], temperature=0.2, top_p=0.95,
                max_tokens=8192, chat_template_kwargs={'enable_thinking': True}, thinking_token_budget=2048)
    req = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=600).read())
        msg = r['choices'][0]['message']
        res = dict(judge(p, msg), ok=True, ctok=r.get('usage', {}).get('completion_tokens'),
                   think=(msg.get('reasoning_content') or msg.get('reasoning') or '')[-400:],
                   call=json.dumps((msg.get('tool_calls') or [{}])[0].get('function', {}))[:400])
    except Exception as e:
        res = dict(kind='error', edit=False, gold_edit=False, ok=False, err=str(e)[:300])
    rec = dict(pid=p['pid'], src=p['src'], arm=p['arm'], solved=p['solved'], cond=cond, k=k, dur=time.time() - t, **res)
    with LOCK:
        OUT.write(json.dumps(rec) + '\n'); OUT.flush()
    return rec

# Point-major order: every point gets all its conditions and samples before the next starts, so a run cut by the
# time cap still holds complete paired data for the points it reached.
jobs = [(p, c, k) for p in PTS for c in CONDS for k in range(N_SAMPLES)]
stop_at = T0 + SESSION_CAP_S
done = []
with ThreadPoolExecutor(CONC) as ex:
    pending, it = set(), iter(jobs)
    while True:
        while len(pending) < CONC and time.time() < stop_at:
            j = next(it, None)
            if j is None:
                break
            pending.add(ex.submit(ask, *j))
        if not pending:
            break
        fin = next(as_completed(pending))
        pending.discard(fin)
        done.append(fin.result())
        if len(done) % 60 == 0:
            print(f'{len(done)}/{len(jobs)} done at {time.time()-T0:.0f}s', flush=True)
OUT.close()
print(f'replay finished: {len(done)}/{len(jobs)} samples at session {time.time()-T0:.0f}s')
'''

SUMMARY = r'''
import collections
R = [json.loads(l) for l in open('/kaggle/working/replay_results.jsonl', encoding='utf-8')]
full = {pid for pid, n in collections.Counter(r['pid'] for r in R if r['ok']).items() if n == len(CONDS) * N_SAMPLES}
R = [r for r in R if r['pid'] in full]
print(f'{len(full)} points with complete data, {len(R)} samples')
for grp, sel in (('all', R), ('failed runs', [r for r in R if not r['solved']]), ('solved runs', [r for r in R if r['solved']])):
    print(f'\n== {grp}')
    for c in CONDS:
        x = [r for r in sel if r['cond'] == c]
        if not x:
            continue
        e = sum(r['edit'] for r in x); g = sum(r['gold_edit'] for r in x)
        print(f'  {c:9s} n={len(x):4d}  edit {e/len(x):6.1%}  gold-region edit {g/len(x):6.1%}  '
              f'test-file edit {sum(bool(r.get("test_file")) for r in x)}  next-call kinds {dict(collections.Counter(r["kind"] for r in x).most_common(5))}')
# paired, per point: edit rate under each nudge minus base
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    by[r['pid']][r['cond']].append(r['edit'])
for c in CONDS[1:]:
    d = [sum(v[c]) / len(v[c]) - sum(v['base']) / len(v['base']) for v in by.values()]
    up = sum(x > 0 for x in d); dn = sum(x < 0 for x in d)
    print(f'paired {c} - base: mean {sum(d)/len(d):+.3f} per point; points up {up}, down {dn}, same {len(d)-up-dn}')
'''


def build(data_file: str, conds: list[str], n_samples: int, conc: int, cap_s: int) -> dict:
    cfg = (f"DATA_FILE = {data_file!r}\nCONDS = {conds!r}\nN_SAMPLES = {n_samples}\nCONC = {conc}\n"
           f"SESSION_CAP_S = {cap_s}\n")
    cells = [("markdown", "# Nudge replay\nRe-ask recorded hesitation points with and without a supervisor line in the "
                          "last tool output; count how often the next call becomes an edit."),
             ("code", cfg), ("code", SETUP), ("code", SERVE), ("code", REPLAY), ("code", SUMMARY)]
    return {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4,
            "cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n"),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="owner/slug of the dataset holding the points file")
    ap.add_argument("--data-file", default="points.jsonl")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--conds", default="base,generic,specific")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--cap-min", type=float, default=48, help="stop sending new requests this many minutes into the session")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true")
    ap.add_argument("--timeout-hours", type=float, default=None)
    a = ap.parse_args()
    nb = build(a.data_file, a.conds.split(","), a.samples, a.conc, int(a.cap_min * 60))
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    lint = subprocess.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE.parent / "lint_notebook.py"), str(out)],
                          capture_output=True, text=True)
    print(lint.stdout.strip())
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
    cmd = ["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp)]
    if a.timeout_hours:
        cmd += ["-t", str(int(a.timeout_hours * 3600))]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout or "").strip(), (r.stderr or "").strip()[-800:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
