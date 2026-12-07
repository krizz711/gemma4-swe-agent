"""G0 runtime gate: how much does serving a LoRA adapter slow each model call, under the scorer's own settings?

The 15 Oct v8+LoRA (rank 32, all modules) submission ran past 12 h while v8 alone finished. Our paired evals could
not see this: every arm shared one LoRA-enabled server. Here each configuration gets its own server, started the way
the scorer starts it (adk_submission builds `--enable-lora --max-loras 1 --max-lora-rank r` only when an adapter
is mounted), with bf16 KV at 0.80:
  base        no adapter (v8 as submitted)
  r8_attn     rank 8 on q/k/v/o only
  r16_all     rank 16 on all seven modules (the planned v11 size)
  r32_all     rank 32 on all seven modules (the adapter that timed out)
Adapters are random (non-zero) in our exact PEFT export layout, so vLLM really applies them; the cost does not depend
on the values. The same recorded v8 requests are replayed one at a time, like the scorer's single agent, twice each:
max_tokens=1 (prefill) and a fixed number of decode tokens with ignore_eos (identical work in every configuration).
Usage: python tools/teacher/build_runtime_gate.py --data munalsingh/g4-g0-requests --slug g4-g0-runtime [--push] [--park]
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

GATE = r'''
import json, shutil, urllib.request, numpy as np
from safetensors.numpy import save_file
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
import torch
assert torch.cuda.device_count() == 4, f'expected 4xL4, got {torch.cuda.device_count()}'
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(next(iter(glob.glob('/kaggle/input/models/**/gemma-4-31b-it-qat-w4a16-ct/*', recursive=True))))
REQS = [json.loads(l) for l in open(next(iter(glob.glob(f'/kaggle/input/**/{DATA_FILE}', recursive=True))), encoding='utf-8')]
print(len(REQS), 'recorded requests')

_tc = json.load(open(MODEL_PATH / 'config.json'))['text_config']
_H, _I, _NH = _tc['hidden_size'], _tc['intermediate_size'], _tc['num_attention_heads']
def _shapes(i):
    full = _tc['layer_types'][i] == 'full_attention'
    hd = (_tc.get('global_head_dim') or _tc['head_dim']) if full else _tc['head_dim']
    kvh = (_tc.get('num_global_key_value_heads') or _tc['num_key_value_heads']) if full else _tc['num_key_value_heads']
    return {'self_attn.q_proj': (_NH * hd, _H), 'self_attn.k_proj': (kvh * hd, _H), 'self_attn.v_proj': (kvh * hd, _H),
            'self_attn.o_proj': (_H, _NH * hd), 'mlp.gate_proj': (_I, _H), 'mlp.up_proj': (_I, _H), 'mlp.down_proj': (_H, _I)}

def make_adapter(root, name, rank, mods):
    rng = np.random.default_rng(rank)
    t = {}
    for i in range(_tc['num_hidden_layers']):
        for mod, (o, n) in _shapes(i).items():
            if mod.split('.')[-1] not in mods:
                continue
            key = f'base_model.model.model.language_model.layers.{i}.{mod}'
            t[key + '.lora_A.weight'] = rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (rank, n)).astype('float32')
            t[key + '.lora_B.weight'] = rng.normal(0, 0.01, (o, rank)).astype('float32')
    d = root / 'adapters' / name
    d.mkdir(parents=True, exist_ok=True)
    save_file(t, str(d / 'adapter_model.safetensors'))
    json.dump({'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'base_model_name_or_path': 'gemma-4-31b-it-qat-w4a16-ct',
               'r': rank, 'lora_alpha': 2 * rank, 'lora_dropout': 0.0, 'bias': 'none', 'fan_in_fan_out': False,
               'inference_mode': True, 'target_modules': sorted(mods), 'modules_to_save': None},
              open(d / 'adapter_config.json', 'w'), indent=1)
    return d

ALL = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
CONFIGS = [('base', None, None), ('r8_attn', 8, ALL[:4]), ('r16_all', 16, ALL), ('r32_all', 32, ALL)]

def bench(base_url, model, reqs):
    rows = []
    for k, r in enumerate(reqs):
        res = {}
        for mode, mt in (('prefill', 1), ('decode', DECODE_TOKENS)):
            body = dict(model=model, messages=r['messages'], tools=r['tools'], temperature=0.0, max_tokens=mt,
                        ignore_eos=True, chat_template_kwargs={'enable_thinking': True}, thinking_token_budget=4096)
            req = urllib.request.Request(base_url + '/chat/completions', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            t = time.time()
            out = json.loads(urllib.request.urlopen(req, timeout=900).read())
            res[mode] = time.time() - t
            res[mode + '_tokens'] = out.get('usage', {}).get('completion_tokens')
            res['prompt_tokens'] = out.get('usage', {}).get('prompt_tokens')
        rows.append(res)
    return rows

RESULTS = {}
for name, rank, mods in CONFIGS:
    agent = Path(f'/tmp/g0_{name}'); shutil.rmtree(agent, ignore_errors=True); agent.mkdir(parents=True)
    manifest = None
    if rank:
        make_adapter(agent, name, rank, mods)
        manifest = discover_adapters(str(agent), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    cfg = VllmConfig(model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4',
                     reasoning_parser='gemma4', default_chat_template_kwargs={'enable_thinking': True},
                     max_model_len=32768, gpu_memory_utilization=0.80, enable_auto_tool_choice=True,
                     tensor_parallel_size=4, startup_timeout=60 * 25)   # scorer defaults: max_loras 1, rank from adapter
    t_load = time.time()
    srv = VllmServer(cfg, adapter_manifest=manifest)
    srv.start()
    load_s = time.time() - t_load
    subprocess.run(f"grep -E -- '--enable-lora|--max-lora-rank|--max-loras' {srv.log_path} | head -3; grep -c . {srv.log_path}", shell=True)
    model = name if rank else json.loads(urllib.request.urlopen(srv.base_url + '/models').read())['data'][0]['id']
    bench(srv.base_url, model, REQS[:2])        # warm-up, not timed (CUDA graphs, LoRA buffers)
    rows = bench(srv.base_url, model, REQS)
    srv.stop()
    pre = [r['prefill'] for r in rows]; dec = [r['decode'] - r['prefill'] for r in rows]
    RESULTS[name] = dict(load_s=round(load_s), n=len(rows), prefill_mean_s=round(float(np.mean(pre)), 3),
                         decode_mean_s=round(float(np.mean(dec)), 3),
                         decode_tok_per_s=round(DECODE_TOKENS / float(np.mean(dec)), 2),
                         decode_tokens_seen=sorted({r['decode_tokens'] for r in rows}),
                         prompt_tokens_mean=round(float(np.mean([r['prompt_tokens'] for r in rows]))))
    print(name, json.dumps(RESULTS[name]), f'session {time.time()-T0:.0f}s', flush=True)
    (Path('/kaggle/working') / 'g0_runtime.json').write_text(json.dumps(RESULTS, indent=1))
    if time.time() - T0 > SESSION_CAP_S:
        print('session cap reached; stopping before the next configuration')
        break
'''

SUMMARY = r'''
b = RESULTS.get('base')
if b:
    for name, r in RESULTS.items():
        print(f"{name:8s} prefill x{r['prefill_mean_s'] / b['prefill_mean_s']:.2f}  decode x{r['decode_mean_s'] / b['decode_mean_s']:.2f}"
              f"  ({r['decode_tok_per_s']} tok/s; base {b['decode_tok_per_s']})")
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-file", default="g0_requests.jsonl")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--cap-min", type=float, default=75)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true")
    a = ap.parse_args()
    cfg = (f"DATA_FILE = {a.data_file!r}\nDECODE_TOKENS = {a.decode_tokens}\nSESSION_CAP_S = {int(a.cap_min * 60)}\n")
    cells = [("markdown", "# G0 runtime gate\nPer-call cost of serving a LoRA adapter, each configuration on its own "
                          "scorer-style server."), ("code", cfg), ("code", SETUP), ("code", GATE), ("code", SUMMARY)]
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
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp), "-t", "6000"],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout or "").strip(), (r.stderr or "").strip()[-600:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
