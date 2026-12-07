"""Build (and optionally push) a private Kaggle notebook that runs the official swegemma Evaluator
on a submission folder.

Modes:
  gold  CPU, no model. A scripted fake LLM drives the real tools: it calls our `locate` skill,
        reads the top hit, applies the task's reference patch with `git apply`, then
        get_status + submit_patch. Checks our skill and patch capture inside the real sandbox,
        and tells us which tasks are gradable in this environment (gold patch resolves).
  real  4xL4, the real model served by vLLM with the scorer's settings (HARNESS_README 3.1/7.2).

Usage:
  python tools/build_eval_notebook.py submissions/v0-skillprobe --mode gold --slug g4-l1-gold --push
  python tools/build_eval_notebook.py submissions/v0-skillprobe --mode real --tasks ids.txt --slug g4-l2-v0 --push
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DOCKER = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
TEXT_EXT = {".yaml", ".yml", ".md", ".txt", ".py", ".json"}

SETUP = r'''
import glob, importlib, os, subprocess, sys, time
from pathlib import Path
T0 = time.time()
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ.setdefault('KAGGLE_SANDBOX_DIR', '/kaggle/input/competitions/gemma-4-developer-agent/sandbox')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
if not WHEELHOUSE_DIR.exists():
    WHEELHOUSE_DIR = Path(next(iter(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True))))
for pat in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth', '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pat):
        try: os.unlink(pth)
        except OSError: pass
tmp_whl = Path('/tmp/wheelhouse'); tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp_whl / name).exists():
        os.symlink(w, tmp_whl / name)
wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
print(f'{len(wheels)} wheels installed in {time.time()-T0:.0f}s')
import threading
class ThreadDict:
    """A dict per thread, so parallel workers each see their own current task."""
    def __init__(self): self._tl = threading.local()
    def _d(self):
        if not hasattr(self._tl, 'd'): self._tl.d = {}
        return self._tl.d
    def get(self, k, default=None): return self._d().get(k, default)
    def clear(self): self._d().clear()
    def update(self, *a, **k): self._d().update(*a, **k)
    def __getitem__(self, k): return self._d()[k]
    def __setitem__(self, k, v): self._d()[k] = v
    def __contains__(self, k): return k in self._d()
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv || true; nproc; free -g; python --version', shell=True)
'''

BUNDLE = r'''
import base64, json, shutil
from swegemma.models import load_tasks
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
if not DATA_DIR.exists():
    DATA_DIR = Path(next(iter(glob.glob('/kaggle/input/**/gemma-4-developer-agent', recursive=True))))
WORK = Path('/kaggle/working'); WORK.mkdir(parents=True, exist_ok=True)
AGENT_DIR = WORK / 'agent_under_test'
shutil.rmtree(AGENT_DIR, ignore_errors=True)
for rel, b64 in json.loads(BUNDLE_JSON).items():
    p = AGENT_DIR / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
print('bundle:', sorted(str(p.relative_to(AGENT_DIR)) for p in AGENT_DIR.rglob('*') if p.is_file()))
# Multi-arm runs: every bundle in its own dir; AGENT_DIR (above) is the first arm, used for model/adapter discovery.
ARM_DIRS = {}
for _name, _files in json.loads(ARMS_JSON).items():
    _d = WORK / 'arms' / _name; shutil.rmtree(_d, ignore_errors=True)
    for rel, b64 in _files.items():
        p = _d / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
    ARM_DIRS[_name] = _d
# Arms with a trained adapter (name=dir+ADAPTER_DIR): copy the adapter from an attached TPU run's output into
# arms/<name>/adapters/<name>/, point the root agent at it, and hard-link it under AGENT_DIR/adapters so one
# discover_adapters() call registers every arm's adapter with vLLM (symlinks are refused by the harness).
for _name, _adir in json.loads(ARM_ADAPTERS_JSON).items():
    _src = [Path(p).parent for p in glob.glob(f'/kaggle/input/**/{_adir}/adapter_config.json', recursive=True)]
    assert len(_src) == 1, f'{_name}: expected one {_adir} in inputs, found {_src}'
    _dst = ARM_DIRS[_name] / 'adapters' / _name
    shutil.copytree(_src[0], _dst)
    _y = ARM_DIRS[_name] / 'agent.yaml'
    _lines = _y.read_text().splitlines()
    _i = next(i for i, l in enumerate(_lines) if l.startswith('model:'))
    _y.write_text('\n'.join(_lines[:_i + 1] + [f'adapter: {_name}'] + _lines[_i + 1:]) + '\n')
    _u = AGENT_DIR / 'adapters' / _name; _u.mkdir(parents=True, exist_ok=True)
    for _f in _dst.iterdir():
        os.link(_f, _u / _f.name)
    print(f'arm {_name}: adapter {_src[0]} ->', sorted(p.name for p in _dst.iterdir()))
if not ARM_DIRS:
    ARM_DIRS = {'main': AGENT_DIR}
print('arms:', list(ARM_DIRS))
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
SNAP_DIR = DATA_DIR / 'snapshots'
FRESH_ROOT, FRESH_REPOS = None, set()
if SYNTH or FRESH:
    # Merge tasks.jsonl + snapshots from every attached generator notebook output (.../synth/), FreshSWE-Py, and any
    # competition task the task list names, so one run can mix LB-like tasks from every source.
    SD = WORK / 'synth_data'; (SD / 'snapshots').mkdir(parents=True, exist_ok=True)
    rows = []
    def _link(snap):
        link = SD / 'snapshots' / snap.name
        if not link.exists():
            os.symlink(snap, link)
    for tj in (glob.glob('/kaggle/input/**/synth/tasks.jsonl', recursive=True) if SYNTH else []):
        src = Path(tj).parent
        for l in Path(tj).read_text(encoding='utf-8').splitlines():
            if l.strip():
                row = json.loads(l); row.pop('PASS_TO_PASS', None)  # older generator outputs listed P2P
                rows.append(json.dumps(row))
        for snap in (src / 'snapshots').glob('*.tgz'):
            _link(snap)
    if FRESH:
        # FreshSWE-Py (moshegolderson, Kaggle dataset; task content under each repo's own license): post-release tasks
        # from 33 public repos in the competition layout, each with a pinned environment (locks/<base sha>.txt) that the
        # SCORER cell installs offline from the dataset's wheelhouse. Only listed tasks are loaded (the file is 56 MB).
        FRESH_ROOT = next(Path(p).parent for p in glob.glob('/kaggle/input/**/splits.json', recursive=True)
                          if (Path(p).parent / 'wheelhouse').is_dir())
        for l in (FRESH_ROOT / 'tasks.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(l) if l.strip() else None
            if row and (not TASK_IDS or row['instance_id'] in TASK_IDS):
                rows.append(json.dumps(row)); FRESH_REPOS.add(row['repo'])
                _link(FRESH_ROOT / 'snapshots' / f"{row['instance_id']}.tgz")
        print(f'FreshSWE-Py: {len(FRESH_REPOS)} repos from {FRESH_ROOT}')
    have = {json.loads(r)['instance_id'] for r in rows}
    _CS = DATA_DIR / 'snapshots'   # competition snapshots may be deduplicated (base_<repo>.tgz + patches/<id>.patch)
    for l in (DATA_DIR / 'tasks.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(l) if l.strip() else None
        if row and row['instance_id'] in TASK_IDS and row['instance_id'] not in have:
            rows.append(json.dumps(row)); _i = row['instance_id']
            for _c in [_CS / 'fallbacks' / f'{_i}.tgz', _CS / 'patches' / f'{_i}.patch', _CS / f'{_i}.patch',
                       _CS / f'{_i}.tgz', _CS / f'{_i}.tar.gz', *_CS.glob('base_*.tgz'), *_CS.glob('base_snapshots/*.tgz')]:
                _d = SD / 'snapshots' / _c.relative_to(_CS)
                if _c.exists() and not _d.exists():
                    _d.parent.mkdir(parents=True, exist_ok=True); os.symlink(_c, _d)
    (SD / 'tasks.jsonl').write_text(chr(10).join(rows) + chr(10), encoding='utf-8')
    TASKS_PATH, SNAP_DIR = SD / 'tasks.jsonl', SD / 'snapshots'
    print(f'merged: {len(rows)} tasks, {len(list(SNAP_DIR.glob("*.tgz")))} snapshots')
tasks = load_tasks(TASKS_PATH)
RAW = {json.loads(l)['instance_id']: json.loads(l) for l in TASKS_PATH.read_text(encoding='utf-8').splitlines() if l.strip()}
if COMMIT_ISSUES:
    # Frozen exam issues: a PR-mirror task without an issue gets its real commit message (human-written, identical on
    # every run, no model call), so exams on different days compare like with like.
    n_set = 0
    for r in RAW.values():
        msg = (r.get('meta') or {}).get('message')
        if not r.get('problem_statement') and msg:
            r['problem_statement'] = msg.strip(); n_set += 1
    TASKS_PATH = WORK / 'tasks_commit_issues.jsonl'
    TASKS_PATH.write_text('\n'.join(json.dumps(r) for r in RAW.values() if r.get('problem_statement')) + '\n', encoding='utf-8')
    tasks = load_tasks(TASKS_PATH)
    print(f'commit messages used as issues for {n_set} tasks')
if TASK_IDS:
    by_id = {t.instance_id: t for t in tasks}
    tasks = [by_id[i] for i in TASK_IDS if i in by_id]
    _missing = [i for i in TASK_IDS if i not in by_id]
    if _missing:
        print(f'WARNING: {len(_missing)} of {len(TASK_IDS)} requested tasks are not in the attached data: {_missing[:20]}')
    # A missing task source once ran a collection on 24 of 105 tasks without a word (25 Oct): stop here, before the
    # model loads, instead.
    assert len(_missing) <= max(2, len(TASK_IDS) // 10), f'{len(_missing)} requested tasks missing: attach every task source'
print(f'{len(tasks)} tasks; data dir {DATA_DIR}; contents: {sorted(p.name for p in DATA_DIR.iterdir())}')
'''

FAKE_MODEL = r'''
# Scripted fake LLM: drives the real tools with no GPU. Step = number of tool results so far.
import re
from typing import AsyncGenerator
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from adk_submission.registry import ModelRegistry

CURRENT = ThreadDict()
HIT_RE = re.compile(r'^\s*1\.\s+(\S+?):(\d+)-(\d+)\s', re.M)
CODEY = re.compile(r"`[^`\n]{2,80}`|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+|[A-Za-z]+_[A-Za-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|\w+(?:Error|Exception)\b")

def id_query(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    ids = []
    for m in CODEY.findall(text):
        m = m.strip('`')
        if m not in ids: ids.append(m)
    return ' '.join(lines[:1] + ids[:30])[:600]

def _fc(name, **args):
    return LlmResponse(content=types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))]))

def _results(req):
    out = []
    for c in req.contents or []:
        for p in c.parts or []:
            if p.function_response is not None:
                out.append((p.function_response.name, p.function_response.response))
    return out

class FakeLlm(BaseLlm):
    model: str = 'gemma-4-31b-it-qat-w4a16-ct'
    @classmethod
    def supported_models(cls):
        return [r'gemma-4.*']
    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        res = _results(llm_request)
        n = len(res)
        t = CURRENT['task']
        if CURRENT.get('mode') == 'replay':
            # E1: replay a recorded run's applied edits through the same tools, in order, then submit; or apply the
            # gold patch (kind 'gold') as the environment check for that task. Tool replies are kept for the row.
            if n:
                CURRENT.setdefault('replay_obs', []).append(f"{res[-1][0]}: {json.dumps(res[-1][1])[:200]}")
            edits = CURRENT.get('edits') or []
            if CURRENT.get('kind') == 'gold':
                if n == 0:
                    yield _fc('run_command', command="cat > /tmp/gold.patch <<'GOLD_EOF_7F3A'\n" + t['patch'] +
                              "\nGOLD_EOF_7F3A\ngit apply --whitespace=nowarn /tmp/gold.patch && git status --short | head")
                    return
                if n == 1:
                    yield _fc('submit_patch')
                    return
            elif n < len(edits):
                yield _fc(edits[n][0], **edits[n][1])
                return
            elif n == len(edits):
                yield _fc('submit_patch')
                return
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text='Submitted.')]))
            return
        if n == 0:
            yield _fc('run_skill_script', skill_name='locate', file_path='scripts/locate.py', args={'query': id_query(t['problem_statement'])})
        elif n == 1:
            m = HIT_RE.search(json.dumps(res[-1][1]).replace('\\n', '\n'))
            CURRENT['locate_out'] = json.dumps(res[-1][1])[:1500]
            if m:
                a, b = int(m.group(2)), int(m.group(3))
                yield _fc('read_file', filepath=m.group(1), start_line=a, end_line=min(b, a + 40))
            else:
                yield _fc('run_command', command='pwd; ls | head')
        elif n == 2:
            if CURRENT.get('mode') == 'gold':
                cmd = "cat > /tmp/gold.patch <<'GOLD_EOF_7F3A'\n" + t['patch'] + "\nGOLD_EOF_7F3A\ngit apply --whitespace=nowarn /tmp/gold.patch && git status --short | head"
            else:
                cmd = 'git status --short | head'
            yield _fc('run_command', command=cmd)
        elif n == 3:
            CURRENT['apply_out'] = json.dumps(res[-1][1])[:800]
            if (AGENT_DIR / 'skills' / 'verify').exists():
                yield _fc('run_skill_script', skill_name='verify', file_path='scripts/verify.py')
            else:
                yield _fc('get_status')
        elif n == 4:
            if res[-1][0] == 'run_skill_script':
                CURRENT['verify_out'] = json.dumps(res[-1][1])[:1500]
                yield _fc('get_status')
            else:
                yield _fc('submit_patch')
        elif n == 5 and res[-1][0] == 'get_status':
            yield _fc('submit_patch')
        else:
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text='Submitted.')]))

models = ModelRegistry()
models.register(MODEL_ID, FakeLlm(model=MODEL_ID))
adapters = None
SERVER = None
'''

REAL_MODEL = r'''
import litellm, torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
try:   # swegemma <= 0.2.10
    from swegemma.models.discovery import validate_single_declared_model
    from swegemma.models.registry import setup_gemma_model_registry
except ImportError:   # swegemma 0.2.11 (wheelhouse of 9 Oct 14:43 UTC) dropped both; same binding is built below
    validate_single_declared_model = setup_gemma_model_registry = None
litellm.drop_params = True
MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{MODEL_ID}/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(next(iter(glob.glob(f'/kaggle/input/models/**/{MODEL_ID}/*', recursive=True))))
if validate_single_declared_model is not None:
    declared_model = validate_single_declared_model(AGENT_DIR)
else:
    from adk_submission.discovery import discover_declared_models
    _decl = sorted({m.strip() for m in discover_declared_models(AGENT_DIR)})
    assert _decl == [MODEL_ID], f'declared models: {_decl}'
    declared_model = _decl[0]
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
n_gpu = torch.cuda.device_count()
assert n_gpu == 4, f'expected 4xL4, got {n_gpu}'
# Scorer settings: HARNESS_README section 3.1
vllm_cfg = VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1',
    tool_call_parser='gemma4', reasoning_parser='gemma4',
    default_chat_template_kwargs={'enable_thinking': True},
    max_model_len=32768, gpu_memory_utilization=0.92 if FAST_KV else 0.80,
    kv_cache_dtype='fp8' if FAST_KV else None,  # parallel agents only: ~2x KV room; the scorer runs bf16 KV at 0.80
    enable_auto_tool_choice=True, enable_lora=True, max_loras=8, max_lora_rank=128,
    tensor_parallel_size=4, startup_timeout=60 * 25,
    extra_args=list(MODEL_EXTRA_ARGS),   # 12B: the --hf-overrides the scorer passes (host, topic 748287)
)
t_load = time.time()
SERVER = VllmServer(vllm_cfg, adapter_manifest=adapters)
SERVER.start()
print(f'vLLM up in {time.time()-t_load:.0f}s at {SERVER.base_url}')
subprocess.run(f"grep -E -i 'KV cache|Maximum concurrency|num_gpu_blocks|model weights took' {SERVER.log_path} | tail -8", shell=True)
served = getattr(SERVER, 'effective_model_path', str(MODEL_PATH))
if setup_gemma_model_registry is not None:
    models = setup_gemma_model_registry(api_base=SERVER.base_url, api_key='EMPTY', num_retries=5,  # base_url already ends in /v1
                                        served_model=served, adapter_manifest=adapters, backend='vllm')
else:
    # The binding swegemma <= 0.2.10 made (HARNESS_README 3.1): the declared alias -> openai/<served model>,
    # every adapter -> openai/<adapter name>, all against the local vLLM server.
    from adk_submission import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    _tgt = served if served.startswith(('openai/', 'hosted_vllm/', 'custom/')) else f'openai/{served}'
    models = ModelRegistry()
    models.register(MODEL_ID, LiteLlm(model=_tgt, api_base=SERVER.base_url, api_key='EMPTY', num_retries=5))
    if getattr(adapters, 'adapters', None):
        _mk = lambda info: LiteLlm(model=f'openai/{getattr(info, "name", str(info))}', api_base=SERVER.base_url,
                                   api_key='EMPTY', num_retries=5)
        adapters.register_all(models, _mk)
        for _n, _info in adapters.adapters.items():
            models.register(_n, _mk(_info))
print('model registry built with', 'swegemma helper' if setup_gemma_model_registry else 'local binding (swegemma 0.2.11)')
CURRENT = ThreadDict()
subprocess.run("curl -s http://127.0.0.1:8000/v1/models | head -c 600; echo; curl -s http://127.0.0.1:8000/metrics | grep -E 'cache_config_info|num_gpu_blocks' | head -5", shell=True)
# Fail fast: one real request through the exact registry model before any task runs.
_m = models.get(MODEL_ID)
_t = time.time()
_r = litellm.completion(model=_m.model, api_base=SERVER.base_url, api_key='EMPTY',
                        messages=[{'role': 'user', 'content': 'Reply with the single word OK.'}], max_tokens=512)
print(f'smoke call ok in {time.time()-_t:.1f}s via {_m.model}:', repr(_r.choices[0].message.content)[:200], _r.usage)

# Record every request exactly as LiteLLM sends it to vLLM, plus latency and token usage.
# This is the scorer-format record that SFT data will be rendered from.
import gzip
from litellm.integrations.custom_logger import CustomLogger
CALLS = gzip.open(WORK / 'calls.jsonl.gz', 'at')
CALLS_LOCK = threading.Lock()
class CallRecorder(CustomLogger):
    def _rec(self, kwargs, resp, start, end, ok):
        try:
            u = getattr(resp, 'usage', None)
            msg = resp.choices[0].message if ok and getattr(resp, 'choices', None) else None
            line = (json.dumps(dict(
                task=CURRENT.get('task', {}).get('instance_id'), arm=CURRENT.get('arm'), run_id=CURRENT.get('run_id'),
                model=kwargs.get('model'), ok=ok,
                t_start=start.timestamp(), dur=(end - start).total_seconds(),
                prompt_tokens=getattr(u, 'prompt_tokens', None), completion_tokens=getattr(u, 'completion_tokens', None),
                messages=kwargs.get('messages'), tools=kwargs.get('optional_params', {}).get('tools') if not CURRENT.get('tools_saved') else None,
                params={k: v for k, v in kwargs.get('optional_params', {}).items() if k != 'tools'},
                response=msg.model_dump() if msg is not None else str(resp)[:500],
            ), default=str) + '\n')
            with CALLS_LOCK:
                CALLS.write(line)
            CURRENT['tools_saved'] = True
        except Exception as e:
            print('recorder error', e)
    # LiteLLM calls these with keyword arguments; the names must match exactly.
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._rec(kwargs, response_obj, start_time, end_time, True)
    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._rec(kwargs, response_obj, start_time, end_time, False)
litellm.callbacks = [CallRecorder()]
'''

LORA_ADAPTERS = r'''
# LoRA gate, part 1: synthetic adapters in our exact PEFT export layout (tools/train/lora_keras.export_peft),
# written into the agent dir BEFORE vLLM starts so the scorer's discovery mounts them.
#   gate_rand: every module random            -> outputs must change vs base
#   gate_zero: same A, B = 0                  -> outputs must equal base (control)
#   gate_kvv : only v_proj on K=V layers != 0 -> outputs must change (vLLM applies our duplicated v_proj)
import numpy as np
from safetensors.numpy import save_file
_mp = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
if not _mp.exists():
    _mp = Path(next(iter(glob.glob('/kaggle/input/models/**/gemma-4-31b-it-qat-w4a16-ct/*', recursive=True))))
_tc = json.load(open(_mp / 'config.json'))['text_config']
_H, _I, _NH, _R = _tc['hidden_size'], _tc['intermediate_size'], _tc['num_attention_heads'], 8
def _shapes(i):
    full = _tc['layer_types'][i] == 'full_attention'
    hd = (_tc.get('global_head_dim') or _tc['head_dim']) if full else _tc['head_dim']
    kvh = (_tc.get('num_global_key_value_heads') or _tc['num_key_value_heads']) if full else _tc['num_key_value_heads']
    return full, {'self_attn.q_proj': (_NH * hd, _H), 'self_attn.k_proj': (kvh * hd, _H), 'self_attn.v_proj': (kvh * hd, _H),
                  'self_attn.o_proj': (_H, _NH * hd), 'mlp.gate_proj': (_I, _H), 'mlp.up_proj': (_I, _H),
                  'mlp.down_proj': (_H, _I)}
_rng = np.random.default_rng(0)
_gate = {'gate_rand': {}, 'gate_zero': {}, 'gate_kvv': {}}
for i in range(_tc['num_hidden_layers']):
    full, shp = _shapes(i)
    for mod, (o, n) in shp.items():   # K=V layers keep a v_proj entry, as export_peft writes it
        key = f'base_model.model.model.language_model.layers.{i}.{mod}'
        A = _rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (_R, n)).astype('float32')
        B = _rng.normal(0, 0.02, (o, _R)).astype('float32')
        Z = np.zeros((o, _R), 'float32')
        _gate['gate_rand'][key + '.lora_A.weight'] = A; _gate['gate_rand'][key + '.lora_B.weight'] = B
        _gate['gate_zero'][key + '.lora_A.weight'] = A; _gate['gate_zero'][key + '.lora_B.weight'] = Z
        _gate['gate_kvv'][key + '.lora_A.weight'] = A
        _gate['gate_kvv'][key + '.lora_B.weight'] = B if (full and mod == 'self_attn.v_proj') else Z
for _name, _tensors in _gate.items():
    _d = AGENT_DIR / 'adapters' / _name; _d.mkdir(parents=True, exist_ok=True)
    save_file(_tensors, str(_d / 'adapter_model.safetensors'))
    json.dump({'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'base_model_name_or_path': 'gemma-4-31b-it-qat-w4a16-ct',
               'r': _R, 'lora_alpha': 2 * _R, 'lora_dropout': 0.0, 'bias': 'none', 'fan_in_fan_out': False,
               'inference_mode': True, 'target_modules': sorted({k.split('.')[-3] for k in _tensors}),
               'modules_to_save': None}, open(_d / 'adapter_config.json', 'w'), indent=1)
    print(_name, len(_tensors), 'tensors', round((_d / 'adapter_model.safetensors').stat().st_size / 2**20), 'MB')
del _gate
'''

LORA_GATE = r'''
# LoRA gate, part 2: first-token log-probs of base vs each adapter on the scorer's vLLM (temperature 0).
import requests
_names = [m['id'] for m in requests.get(SERVER.base_url + '/models', timeout=60).json()['data']]
print('served models:', _names)
_P = ('<bos><|turn>user\nWrite a short Python function that parses an ISO date string and returns a datetime. '
      'Explain any edge case.<turn|>\n<|turn>model\n')
def _first(model):
    r = requests.post(SERVER.base_url + '/completions', timeout=300,
                      json=dict(model=model, prompt=_P, max_tokens=12, temperature=0, logprobs=5)).json()
    ch = r['choices'][0]
    return ch['text'], ch['logprobs']['top_logprobs'][0]
_base_name = next(n for n in _names if not n.startswith('gate_'))
_bt, _bl = _first(_base_name)
GATE = {'base_text': _bt}
for _a in ('gate_zero', 'gate_rand', 'gate_kvv'):
    if _a not in _names:
        GATE[_a] = 'NOT SERVED'; continue
    _t, _l = _first(_a)
    _common = set(_l) & set(_bl)
    _diff = max((abs(_l[k] - _bl[k]) for k in _common), default=float('inf'))
    GATE[_a] = dict(text=_t, same_text=_t == _bt, max_logprob_diff=round(_diff, 5), top_overlap=len(_common))
GATE['verdict'] = dict(
    loads=all(isinstance(GATE.get(a), dict) for a in ('gate_zero', 'gate_rand', 'gate_kvv')),
    zero_equals_base=isinstance(GATE.get('gate_zero'), dict) and GATE['gate_zero']['same_text'] and GATE['gate_zero']['max_logprob_diff'] < 0.02,
    rand_changes=isinstance(GATE.get('gate_rand'), dict) and (not GATE['gate_rand']['same_text'] or GATE['gate_rand']['max_logprob_diff'] > 0.05),
    kv_v_proj_applied=isinstance(GATE.get('gate_kvv'), dict) and (not GATE['gate_kvv']['same_text'] or GATE['gate_kvv']['max_logprob_diff'] > 0.02))
print(json.dumps(GATE, indent=1))
(WORK / 'lora_gate.json').write_text(json.dumps(GATE, indent=1))
'''

ISSUES = r'''
# Rollout mode: Gemma writes the GitHub issue for each synthetic task (no tests named, no fix given).
# About 40% are short, to match the real task mix (55/129 public issues are under 300 chars).
import hashlib, re
from concurrent.futures import ThreadPoolExecutor
TEST_DEF = re.compile(r'^\+\s*(?:async\s+)?def\s+(test\w*)', re.M)

def issue_prompt(t, short):
    lib = t['repo'].split('/')[-1]
    added_tests = '\n'.join(l[1:] for l in t['test_patch'].splitlines() if l.startswith('+') and not l.startswith('+++'))[:2500]
    meta = t.get('meta') or {}
    if meta.get('kind') == 'feature':   # PR-mirror task: a real past commit, undone
        style = ('Keep it very short: a title line and at most two sentences, no code block, like a quick request.' if short else
                 'Say what the user wants to do, why the current behaviour falls short, and what they expect; a short snippet is fine.')
        return (f'This change was made to the Python library `{lib}`. Commit message:\n{meta.get("message", "")[:1200]}\n'
                f'The change:\n```diff\n{t["patch"][:3000]}\n```\nTests added with it:\n```python\n{added_tests}\n```\n'
                f'Write the GitHub issue a user of `{lib}` would have filed BEFORE this change existed, asking for it. '
                f'Describe the need in user terms. Do not mention tests, test names, file paths, line numbers, the diff, '
                f'commit or PR numbers, or how to implement it. {style} Output only the issue: the first line is the title, then the body.')
    fail = meta.get('failing_output', '')[-1200:]
    style = ('Keep it very short: a title line and at most two sentences, no code block.' if short else
             'Include a short reproduction snippet using the public API and the actual vs expected result.')
    return (f'A bug was introduced into the Python library `{lib}`. The change that introduced it (the fix is its reverse):\n'
            f'```diff\n{t["patch"][:2500]}\n```\nTests that now fail:\n```python\n{added_tests}\n```\nFailure output:\n```\n{fail}\n```\n'
            f'Write the GitHub issue a user of `{lib}` would file after hitting this bug. Describe what they called, what happened '
            f'and what they expected. Do not mention tests, test names, file paths, line numbers, the diff, or how to fix it. '
            f'{style} Output only the issue: the first line is the title, then the body.')

def write_issue(t):
    names = set(TEST_DEF.findall(t['test_patch']))
    feature = (t.get('meta') or {}).get('kind') == 'feature'
    bucket = int(hashlib.md5(t['instance_id'].encode()).hexdigest(), 16) % 10
    if feature and bucket < 4:
        # 50/129 public issues are a bare PR title (often with a dead link) and those are where we fail (29% solved):
        # 40% of commit tasks keep just the real commit title, as the hard public tasks do.
        title = (t['meta'].get('message') or '').splitlines()[0].strip()
        if title and not any(n in title for n in names):
            return title, 'title'
    short = bucket < (7 if feature else 4)
    for attempt in range(2):
        r = litellm.completion(model=_m.model, api_base=SERVER.base_url, api_key='EMPTY', max_tokens=700,
                               temperature=0.7 + 0.3 * attempt,
                               messages=[{'role': 'user', 'content': issue_prompt(t, short)}],
                               extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        text = (r.choices[0].message.content or '').strip()
        leak = [n for n in names if n in text] or [w for w in ('test_', 'assert ', '@@', '.py:') if w in text]
        if text and not leak:
            return text, short
    return None, short

t_iss = time.time()
todo = [RAW[t.instance_id] for t in tasks if not RAW[t.instance_id].get('problem_statement')]
with ThreadPoolExecutor(16) as pool:
    results = list(pool.map(write_issue, todo))
KEYWORDS = set('and or not for in is if else elif def class return None True False self assert import from with as '
               'lambda pass raise try except while yield async await'.split())

def practice_hint(t):
    """Hint-then-hide (STaR rationalization): extra information for the rollout only. render_sft strips it."""
    files = sorted(set(re.findall(r'^\+\+\+ b/(\S+)', t['patch'], re.M)))
    hint = f'the change belongs in {", ".join(files)}.'
    if HINT_MODE in ('names', 'tests'):
        plus = ' '.join(l[1:] for l in t['patch'].splitlines() if l.startswith('+') and not l.startswith('+++'))
        minus = ' '.join(l[1:] for l in t['patch'].splitlines() if l.startswith('-') and not l.startswith('---'))
        tests = ' '.join(l[1:] for l in t['test_patch'].splitlines() if l.startswith('+') and not l.startswith('+++'))
        tok = lambda s: set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]{2,}\b', s))
        new = sorted((tok(plus) - tok(minus)) & tok(tests) - KEYWORDS - set(TEST_DEF.findall(t['test_patch'])))[:25]
        if new:
            hint += f' The finished change must provide or use these names: {", ".join(new)}.'
    if HINT_MODE == 'tests':
        code = '\n'.join(l[1:] for l in t['test_patch'].splitlines() if l.startswith('+') and not l.startswith('+++'))[:2500]
        hint += f' The maintainers check it with code like this (do not add it to the repository):\n```python\n{code}\n```'
    return f'\n\nPractice hint: {hint}'

kept = 0
with (WORK / 'issues.jsonl').open('w') as fh:
    for t, (text, short) in zip(todo, results):
        hint = ''
        if text:
            if HINT_MODE != 'none' and (t.get('meta') or {}).get('kind') == 'feature':
                hint = practice_hint(t)
            t['problem_statement'] = text + hint; kept += 1
        fh.write(json.dumps(dict(instance_id=t['instance_id'], short=short, issue=text, hint=hint)) + '\n')
# Rewrite the task file with the issues and drop tasks whose issue leaked or failed.
ok_ids = {i for i, r in RAW.items() if r.get('problem_statement')}
TASKS_PATH = WORK / 'tasks_with_issues.jsonl'
TASKS_PATH.write_text('\n'.join(json.dumps(r) for i, r in RAW.items() if i in ok_ids) + '\n', encoding='utf-8')
tasks = [t for t in load_tasks(TASKS_PATH) if not TASK_IDS or t.instance_id in TASK_IDS]
print(f'issues: {kept}/{len(todo)} written in {time.time()-t_iss:.0f}s; {len(tasks)} tasks to roll out')
'''

SCORER = r'''
# Scorer-like sandbox for the 4 public repos. Method: zbigniewkirchner (forum 751487, notebook "Gemma 4 Agent: Do Gold
# Patches Pass Locally?", and his local-eval wheels/pythons datasets). In a notebook, swegemma's subprocess sandbox sees
# every Kaggle package and install_test_dependencies does nothing, so gold patches pass on 52/129 public tasks; the
# scorer's Docker image (Python 3.13, the newest competition wheel per package, pytest 8.4.2, the docker/ shims) passes
# 127/129. So each sandbox gets a clean venv on the scorer's Python with a per-repo "image" folder on its path. Other repos
# (the synthetic exam tasks) keep the stock behaviour. The calibration pins only make OLD public tasks gradable: the hidden
# test repos are not these four (host, forum 747248), so none of it reaches the agent's behaviour.
import collections, re as _re, shutil, tarfile, tomllib, zipfile
PUBLIC_REPOS ={'fastapi/fastapi': 'fastapi', 'Textualize/rich': 'rich', 'psf/requests': 'requests', 'encode/httpx': 'httpx'}

def scorer_like_manager(timeout_s):
    from swegemma.sandbox.subprocess import SubprocessManager
    return SubprocessManager(timeout_seconds=timeout_s, system_site_packages=False)

if SCORER_LIKE:
    from packaging.requirements import Requirement
    from packaging.version import Version
    _XWHL = Path(glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)[0]).parent
    _PYDS = Path(glob.glob('/kaggle/input/**/cpython-3.13-linux.tgz.bin', recursive=True)[0]).parent
    _norm = lambda n: _re.sub(r'[-_.]+', '_', n).lower()

    def _fits(w, tag):
        py, abi, plat = w.name[:-4].split('-')[-3:]
        if plat != 'any' and 'linux' not in plat:
            return False
        if abi == 'abi3':
            return int(py.split('.')[0][2:]) <= int(tag[2:])
        return any(t.startswith('py3') for t in py.split('.')) or tag in py.split('.')

    _WHEELS = {}   # package -> [(version, wheel)]: competition wheels + test-only packages + cp312 builds
    for _w in [*(DATA_DIR / 'wheels').glob('*.whl'), *_XWHL.glob('*.whl'), *_PYDS.glob('*.whl')]:
        try:
            _WHEELS.setdefault(_norm(_w.name.split('-')[0]), []).append((Version(_w.name.split('-')[1]), _w))
        except Exception:
            pass
    # test-only packages that change other repos' behaviour (brotlicffi makes httpx send 'br', breaking fastapi header tests)
    _ONLY_FOR = {'pytest_httpbin': {'psf/requests'}, 'httpbin': {'psf/requests'}, 'flasgger': {'psf/requests'},
                 'brotlicffi': {'psf/requests', 'encode/httpx'}, 'brotli': {'encode/httpx'}, 'zstandard': {'encode/httpx'}}
    # public-task calibration found by reading failing gold-patch output (same source): versions of the task's own time
    _PINS = {'rich_3064': {'pygments': '2.15.1'}, 'rich_3130': {'pygments': '2.15.1'}, 'rich_3296': {'pygments': '2.16.1'},
             'rich_3469': {'pygments': '2.18.0'}, 'rich_3782': {'pygments': '2.19.2'}, 'rich_4070': {'pygments': '2.19.2'},
             'rich_4079': {'pygments': '2.20.0'}, 'requests_6589': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
             'requests_6592': {'werkzeug': '2.3.8', 'flask': '2.3.3'}, 'requests_6629': {'werkzeug': '2.3.8', 'flask': '2.3.3'}}
    _TASK_PY = {'requests_6757': 'cp312', 'rich_3472': 'cp312'}   # tests that depend on pre-3.13 behaviour
    _ASYNC = {'fastapi_15745', 'fastapi_15763', 'fastapi_15785'}  # async tests, while the harness passes -p no:anyio
    _NO_CERT_TIME = {'requests_6757'}                              # its test certificates have expired
    _SHIMS = Path('/tmp/sl_shims'); (_SHIMS / 'swe_async_shim-0.1.dist-info').mkdir(parents=True, exist_ok=True)
    (_SHIMS / 'swe_async_shim-0.1.dist-info' / 'METADATA').write_text('Metadata-Version: 2.1\nName: swe-async-shim\nVersion: 0.1\n')
    (_SHIMS / 'swe_async_shim-0.1.dist-info' / 'entry_points.txt').write_text('[pytest11]\nswe_async_shim = swe_async_shim\n')
    (_SHIMS / 'swe_async_shim.py').write_text(
        'import asyncio, inspect\nimport pytest\n\n@pytest.hookimpl(tryfirst=True)\ndef pytest_pyfunc_call(pyfuncitem):\n'
        '    if inspect.iscoroutinefunction(pyfuncitem.obj):\n'
        '        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))\n'
        '        return True\n')
    (_SHIMS / 'swe_no_cert_time.py').write_text(
        'import ssl\n_new = ssl.SSLContext.__new__\n\ndef _no_time(cls, *a, **k):\n    ctx = _new(cls, *a, **k)\n'
        '    ctx.verify_flags |= 0x200000   # X509_V_FLAG_NO_CHECK_TIME\n    return ctx\n\nssl.SSLContext.__new__ = staticmethod(_no_time)\n')
    _PY = {}
    _SL_LOCK = threading.RLock()   # parallel workers must not build one interpreter or image folder twice at once

    def _python_for(tag):   # the notebook's own Python when it matches, else a standalone build from the dataset
        ver = f'{tag[2]}.{tag[3:]}'
        with _SL_LOCK:
            return _python_for_locked(tag, ver)

    def _python_for_locked(tag, ver):
        if tag not in _PY:
            if f'{sys.version_info.major}.{sys.version_info.minor}' == ver:
                _PY[tag] = Path(sys.executable)
            else:
                dest = Path(f'/tmp/py{tag}')   # not in /kaggle/working: it would bloat the notebook output
                if not (dest / 'python' / 'bin' / f'python{ver}').exists():
                    with tarfile.open(_PYDS / f'cpython-{ver}-linux.tgz.bin', 'r:gz') as t:
                        t.extractall(dest)
                _PY[tag] = dest / 'python' / 'bin' / f'python{ver}'
        return _PY[tag]

    _BASE = {}

    def _base_for(repo, tag):   # the "image": newest competition wheel per package, pytest 8.4.2, shims; minus the repo itself
        with _SL_LOCK:
            return _base_for_locked(repo, tag)

    def _base_for_locked(repo, tag):
        if (repo, tag) not in _BASE:
            sel = {}
            for name, opts in _WHEELS.items():
                opts = [(v, w) for v, w in opts if _fits(w, tag)]
                if not opts or name == PUBLIC_REPOS[repo] or (name in _ONLY_FOR and repo not in _ONLY_FOR[name]):
                    continue
                comp = [(v, w) for v, w in opts if w.parent == DATA_DIR / 'wheels']
                if name in ('pytest', 'pytest_timeout'):   # what Dockerfile.sandbox installs
                    sel[name] = next(w for v, w in opts if str(v) in ('8.4.2', '2.1.0'))
                elif comp:
                    sel[name] = max(comp)[1]
                elif name != 'pygments':   # old Pygments wheels are only for per-task pins
                    sel[name] = max(opts)[1]
            d = Path(f'/tmp/scorer_site_{PUBLIC_REPOS[repo]}_{tag}')
            shutil.rmtree(d, ignore_errors=True)
            subprocess.run([str(_python_for(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                            '--ignore-requires-python', '--target', str(d), *map(str, sel.values())], check=True)
            for shim in ('imp.py', 'telnetlib.py'):
                shutil.copy(DATA_DIR / 'docker' / shim, d / shim)
            _BASE[(repo, tag)] = (d, sel)
        return _BASE[(repo, tag)]

    def _poetry(spec):
        spec = spec if isinstance(spec, str) else spec.get('version', '')
        m = _re.fullmatch(r'\^(\d+)(\.\d+)?(\.\d+)?', spec.strip())
        return f'>={spec.strip()[1:]},<{int(m.group(1)) + 1}' if m else ('' if spec.strip() == '*' else spec)

    SL_PICKS = {}
    _FRESH_ENV, _FRESH_LOCKS = {}, collections.defaultdict(threading.Lock)

    def _fresh_env_for(sha):   # a FreshSWE task's pinned lock, installed offline once per base commit
        with _SL_LOCK:
            sha_lock = _FRESH_LOCKS[sha]   # one install per commit; different commits install in parallel
        with sha_lock:
            if sha not in _FRESH_ENV:
                d = Path(f'/tmp/fresh_env_{sha[:12]}'); shutil.rmtree(d, ignore_errors=True)
                lock = FRESH_ROOT / 'locks' / f'{sha}.txt'
                pip = [str(_python_for('cp313')), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                       f'--find-links={FRESH_ROOT / "wheelhouse"}', '--target', str(d)]
                if subprocess.run(pip + ['-r', str(lock)], capture_output=True).returncode != 0:
                    for req in lock.read_text().splitlines():   # as FreshSWE's setup.py: one missing pin must not block the rest
                        if req.strip():
                            subprocess.run(pip + [req.strip()], capture_output=True)
                _FRESH_ENV[sha] = d
            return _FRESH_ENV[sha]

    def fresh_setup(docker, sandbox_id, tid):
        # FreshSWE's sandbox/setup.py, in our clean-venv sandbox: CPython 3.13, the task's lock (pytest and the build
        # backends included), the workspace on the path, then an editable install for version metadata and entry points.
        env_dir = _fresh_env_for(RAW[tid]['base_commit'])
        site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
        if 'python3.13' not in str(site):
            venv_dir = site.parents[2]
            subprocess.run([str(_python_for('cp313')), '-m', 'venv', '--clear', '--without-pip', str(venv_dir)], check=True)
            site = next(venv_dir.glob('lib/python3*/site-packages'))
        ws = docker.exec(sandbox_id, 'pwd').stdout.strip()
        (site / '00_src.pth').write_text(f'{ws}/src\n')
        (site / '01_fresh_env.pth').write_text(f'{env_dir}\n')
        (site / 'zz_workspace_paths.pth').write_text(
            '\n'.join([ws] + [str(p) for p in sorted(Path(ws).iterdir()) if p.is_dir() and not p.name.startswith('.')]) + '\n')
        for iso in ('', '--no-build-isolation '):   # as FreshSWE's setup.py: isolated build from the wheelhouse first
            # (build hooks such as black's hatch-vcs version file need their own backend deps), then the in-env build
            r = docker.exec(sandbox_id, f'SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0 PIP_NO_INDEX=1 PIP_FIND_LINKS={FRESH_ROOT}/wheelhouse '
                                        f'python -m pip install -q --no-deps {iso}-e {ws}', timeout=300)
            if r.exit_code == 0:
                break
        SL_PICKS[tid] = ['fresh', RAW[tid]['base_commit'][:12], 'editable' if r.exit_code == 0 else 'editable FAILED: ' + (r.stderr or r.stdout)[-200:]]

    def _stock_site(docker, sandbox_id):
        # Synthetic tasks keep the stock sandbox: a venv that sees the notebook's packages (system_site_packages=True),
        # as in every GPU collection that measured their difficulty. The scorer-like manager makes clean venvs for the
        # public repos, so this one is switched back (28 Oct: 21 known medium tasks went 0/63 in clean venvs).
        site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
        cfg = site.parents[2] / 'pyvenv.cfg'
        if cfg.exists():
            cfg.write_text(_re.sub(r'include-system-site-packages\s*=\s*false', 'include-system-site-packages = true',
                                   cfg.read_text()))

    def scorer_like_setup(docker, sandbox_id, repo='', **kwargs):
        tid = getattr(docker, '_cur_tid', None)
        if repo in FRESH_REPOS and tid in RAW:
            return fresh_setup(docker, sandbox_id, tid)
        if repo not in PUBLIC_REPOS:
            _stock_site(docker, sandbox_id)
            if tid:
                SL_PICKS[tid] = ['stock site-packages']
            return _SL_ORIG(docker, sandbox_id, repo=repo, **kwargs)
        tid = getattr(docker, '_cur_tid', None)   # set by the worker before each task (one task per manager at a time)
        tag = _TASK_PY.get(tid, 'cp313')
        site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
        if f'python{tag[2]}.{tag[3:]}' not in str(site):   # rebuild the venv on the scorer's Python
            venv_dir = site.parents[2]
            subprocess.run([str(_python_for(tag)), '-m', 'venv', '--clear', '--without-pip', str(venv_dir)], check=True)
            site = next(venv_dir.glob('lib/python3*/site-packages'))
        ws = docker.exec(sandbox_id, 'pwd').stdout.strip()
        base, sel = _base_for(repo, tag)
        (site / '00_src.pth').write_text(f'{ws}/src\n')
        (site / '01_scorer_base.pth').write_text(f'{base}\n')
        (site / 'zz_workspace_paths.pth').write_text(
            '\n'.join(str(p) for p in Path(ws).iterdir() if p.is_dir() and not p.name.startswith('.')) + '\n')
        if tid in _ASYNC:
            (site / '02_async_shim.pth').write_text(f'{_SHIMS}\n')
        if tid in _NO_CERT_TIME:
            (site / '03_no_cert_time.pth').write_text(f'import sys; sys.path.insert(0, {str(_SHIMS)!r}); import swe_no_cert_time\n')
        try:   # the newest versions the snapshot's own pyproject allows, and what those wheels require
            data = tomllib.loads(Path(ws, 'pyproject.toml').read_text())
        except Exception:
            data = {}
        queue = list(data.get('project', {}).get('dependencies', []))
        queue += [n + _poetry(s) for n, s in data.get('tool', {}).get('poetry', {}).get('dependencies', {}).items() if n != 'python']
        picks, seen = {}, set()
        while queue:
            try:
                req = Requirement(queue.pop(0))
            except Exception:
                continue
            key = _norm(req.name)
            if key in seen or key == PUBLIC_REPOS[repo] or (req.marker and not req.marker.evaluate({'extra': ''})):
                continue
            seen.add(key)
            opts = [(v, w) for v, w in _WHEELS.get(key, []) if _fits(w, tag) and req.specifier.contains(v, prereleases=True)
                    and not (key in _ONLY_FOR and repo not in _ONLY_FOR[key])]
            if opts:
                best = max(opts)[1]
                if best != sel.get(key):
                    picks[key] = best
                with zipfile.ZipFile(best) as z:
                    meta = next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
                    queue += [l.split(':', 1)[1].strip() for l in z.read(meta).decode().splitlines() if l.startswith('Requires-Dist:')]
        for name, ver in _PINS.get(tid, {}).items():
            picks[name] = next(w for v, w in _WHEELS[name] if str(v) == ver and _fits(w, tag))
        if picks:
            subprocess.run([str(_python_for(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--upgrade',
                            '--ignore-requires-python', '--target', str(site), *map(str, picks.values())], check=True)
        SL_PICKS[tid] = [tag] + sorted(p.name.split('-')[0] + '==' + p.name.split('-')[1] for p in picks.values())

    import swegemma.harness.container_setup as _cs
    _SL_ORIG = _cs.install_test_dependencies
    for _mod in ('swegemma.harness.container_setup', 'swegemma.harness.verification', 'swegemma.harness.agent_runner',
                 'swegemma.harness.sample_verification', 'swegemma.evaluate'):
        try:
            _m = importlib.import_module(_mod)
        except Exception:
            continue
        if hasattr(_m, 'install_test_dependencies'):
            _m.install_test_dependencies = scorer_like_setup
            print('scorer-like hook:', _mod)
'''

RUN = r'''
import asyncio, concurrent.futures, collections, re, traceback, uuid, yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator

def run_sync(fn, *a, **k):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        snap = dict(CURRENT._d())   # CURRENT is per thread: carry the worker's task into the pool thread (N_PAR == 1)
        def _go():
            CURRENT.update(snap)
            return asyncio.run(fn(*a, **k))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_go).result()
    return asyncio.run(fn(*a, **k))

limits, gen_constraints = build_submission_limits()
def make_cfg(agent_dir):
    ev = yaml.safe_load((agent_dir / 'eval_config.yaml').read_text())
    ev = ev.get('evaluation', ev)
    return EvalConfig(
        tasks_path=TASKS_PATH, snapshots_dir=SNAP_DIR, results_dir=WORK / 'results',
        submission_dir=agent_dir, models=models, sandbox='subprocess',
        timeout_seconds=int(ev.get('timeout_seconds', 300)), max_time_minutes=float(ev.get('max_time_minutes', 60)),
        max_tool_calls=int(ev.get('max_tool_calls', 100)),
        max_turns=int(ev['max_turns']) if ev.get('max_turns') is not None else None,
        limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels', verbose=False,
    )
ARM_CFG = {name: make_cfg(d) for name, d in ARM_DIRS.items()}
cfg = ARM_CFG[next(iter(ARM_CFG))]
def make_evaluator(k, arm):
    """One Evaluator per (worker, arm), each with its own results dir (one arm with N_PAR=1 keeps the old layout)."""
    import dataclasses
    name = 'results' if (N_PAR == 1 and len(ARM_CFG) == 1) else f'results_{arm}_w{k}'
    rd = WORK / name
    ev = Evaluator(dataclasses.replace(ARM_CFG[arm], results_dir=rd))
    if SCORER_LIKE:   # its own clean-venv manager, so the worker can tell the hook which task each sandbox belongs to
        ev.sandbox = ev.docker = scorer_like_manager(ARM_CFG[arm].timeout_seconds)
    return ev, rd

def trace_stats(iid, rd):
    out = dict(max_repeat=0, n_cmd=0, n_edit=0, n_skill=0, n_pytest=0, first_edit_at=None)
    p = rd / 'traces' / f'trace_{iid}.json'
    try:
        tr = json.loads(p.read_text()); cmds = []; k = 0
        for s in tr.get('steps', []):
            for c in (s.get('tool_calls') or []):
                k += 1   # 1-based index of the call; first_edit_at = the call that first tried to change a file
                n = c.get('function_name') or c.get('name'); a = c.get('arguments') or {}
                if n == 'run_command' and isinstance(a, dict): cmds.append(re.sub(r'\s+', ' ', a.get('command', ''))[:200])
                if n in ('edit_file', 'write_file'): out['n_edit'] += 1
                if n == 'run_skill_script': out['n_skill'] += 1
                if out['first_edit_at'] is None and (n in ('edit_file', 'write_file') or   # skill name follows the text
                        (n == 'run_skill_script' and re.search(r'edit[-_]lines', str(a)))):
                    out['first_edit_at'] = k
        out['n_cmd'] = len(cmds); out['n_pytest'] = sum('pytest' in c for c in cmds)
        out['max_repeat'] = max(collections.Counter(cmds).values()) if cmds else 0
    except Exception as e:
        out['trace_err'] = str(e)[:80]
    return out

rows_path = WORK / 'rows.jsonl'
ROWS_LOCK = threading.Lock()
t_run = time.time()

FAILED_TEST = re.compile(r'^(FAILED|ERROR) (\S+)', re.M)

def worker(k, items):
    evs = {arm: make_evaluator(k, arm) for arm in ARM_CFG}
    for item in items:
        arm, i, task = item[:3]
        rep = item[3] if len(item) > 3 else None   # replay mode: the recorded run (or gold reference) to evaluate
        evaluator, rd = evs[arm]
        if time.time() - T0 > WALL_BUDGET_S:
            print(f'[w{k}] wall budget reached; stopping'); break
        run_id = uuid.uuid4().hex[:12]   # joins this run's row to its recorded model calls (calls.jsonl.gz), for later DPO/RFT
        CURRENT.clear(); CURRENT.update(task=RAW[task.instance_id], mode=MODE, arm=arm, run_id=run_id)
        if rep is not None:
            CURRENT.update(kind=rep['kind'], edits=rep.get('edits') or [])
        if SCORER_LIKE:
            evaluator.sandbox._cur_tid = task.instance_id
        t1 = time.time()
        row = dict(id=task.instance_id, repo=task.repo, worker=k, arm=arm, run_id=run_id)
        try:
            r = run_sync(evaluator.evaluate_task, task=task, task_index=i, total_tasks=len(tasks))
            row.update(resolved=bool(r.resolved), patch_chars=len(r.agent_patch or ''), tool_calls=r.tool_calls,
                       agent_s=round(r.duration_seconds, 1), exit=r.test_exit_code,
                       end=str(getattr(r, 'end_status', None)), err=str(getattr(r, 'error', None))[:300])
            if not r.resolved and MODE in ('gold', 'null'):   # why a reference patch failed: the grader's test output
                row['test_tail'] = (r.test_output or '')[-2000:]
            if rep is not None:   # E1 record: the replayed patch, the grader's failing tests and its output tail
                row.update({key: v for key, v in rep.items() if key != 'edits'}, n_edits=len(rep.get('edits') or []),
                           patch=r.agent_patch or '', replay_obs=CURRENT.get('replay_obs', [])[:40])
                if not r.resolved:
                    row['failed_tests'] = [f'{m.group(1)} {m.group(2)}' for m in FAILED_TEST.finditer(r.test_output or '')][:60]
                    row['test_tail'] = (r.test_output or '')[-3000:]
            if SCORER_LIKE:
                row['setup'] = SL_PICKS.get(task.instance_id)
        except Exception as e:
            row.update(resolved=False, crash=f'{type(e).__name__}: {e}'[:300], tb=traceback.format_exc()[-1500:])
        row['wall_s'] = round(time.time() - t1, 1)
        row.update(trace_stats(task.instance_id, rd))
        for key in ('locate_out', 'apply_out', 'verify_out'):
            if key in CURRENT: row[key] = CURRENT[key]
        with ROWS_LOCK:
            with rows_path.open('a') as f: f.write(json.dumps(row) + '\n')
        print(f"[w{k} {arm} {i}/{len(tasks)}] {task.instance_id} resolved={row.get('resolved')} calls={row.get('tool_calls')} wall={row['wall_s']}s {row.get('crash','')}", flush=True)

# Arms interleaved per task, so every arm meets the same server load and a wall-budget stop cuts all arms evenly.
indexed = [(arm, i, t) for i, t in enumerate(tasks, 1) for arm in ARM_CFG]
if MODE == 'replay':   # one item per recorded run / gold reference, gold first (the file lists them first)
    import gzip as _gzip
    REPLAYS = json.loads(_gzip.decompress(base64.b64decode(REPLAYS_B64)).decode('utf-8'))
    _by_id = {t.instance_id: t for t in tasks}
    indexed = [(next(iter(ARM_CFG)), i, _by_id[r['task']], r) for i, r in enumerate(REPLAYS, 1) if r['task'] in _by_id]
    print(f'replay: {len(indexed)} of {len(REPLAYS)} items have their task attached')
if N_PAR == 1:
    worker(0, indexed)
else:
    threads = [threading.Thread(target=worker, args=(k, indexed[k::N_PAR])) for k in range(N_PAR)]
    for th in threads: th.start()
    for th in threads: th.join()
print(f'run took {time.time()-t_run:.0f}s')
'''

SUMMARY = r'''
import pandas as pd, shutil
df = pd.read_json(rows_path, lines=True, convert_dates=False)   # pandas turns *_at columns (first_edit_at) into dates
cols = [c for c in ('id', 'resolved', 'tool_calls', 'agent_s', 'wall_s', 'exit', 'n_skill', 'n_edit', 'max_repeat', 'crash') if c in df]
print(df[cols].to_string())
print(f"\nresolved {int(df.resolved.sum())}/{len(df)} | crashes {int(df['crash'].notna().sum()) if 'crash' in df else 0} | mean wall {df.wall_s.mean():.0f}s | total {time.time()-T0:.0f}s")
print(df.groupby('repo').resolved.agg(['sum', 'count']))
if 'arm' in df and df.arm.nunique() > 1:
    # Paired view: only tasks every arm finished, then each arm's total and its wins/losses against the first arm.
    piv = df.pivot_table(index='id', columns='arm', values='resolved', aggfunc='max').dropna()
    arms = list(ARM_CFG)
    print(f'\npaired over {len(piv)} tasks:', {a: int(piv[a].sum()) for a in arms if a in piv})
    base = arms[0]
    for a in arms[1:]:
        if a in piv:
            print(f'  {a} vs {base}: +{int(((piv[a] == 1) & (piv[base] == 0)).sum())} / -{int(((piv[a] == 0) & (piv[base] == 1)).sum())}')
    print(df.groupby('arm')[['tool_calls', 'wall_s', 'agent_s']].mean().round(1))
for rd in sorted(WORK.glob('results*')):
    if rd.is_dir():
        shutil.make_archive(str(WORK / f'{rd.name}_bundle'), 'zip', rd)
if SERVER is not None:
    shutil.copy(SERVER.log_path, WORK / 'vllm_server.log')
if 'CALLS' in globals():   # lint: defines CALLS (only the real-model cell creates it)
    CALLS.close()
if SERVER is not None:
    try: SERVER.stop()
    except Exception: pass
'''

PLOTS = r'''
# Figures for the paper and for reading the run at a glance (tools/viz_eval.py, embedded): solved per arm, paired
# wins/losses vs the first arm, calls, time, patch rate and when the first edit lands. Never fails the run.
try:
    from IPython.display import Image, display
    _viz = {'__name__': 'viz_eval'}
    exec(compile(VIZ_EVAL_SOURCE, 'viz_eval.py', 'exec'), _viz)   # lint: defines plot_eval
    for _p in _viz['plot_eval'](df, WORK / 'figs'):
        print(_p.name); display(Image(filename=str(_p)))
except (Exception, SystemExit) as _e:
    print('plots skipped:', type(_e).__name__, str(_e)[:300])
'''


# --model: the served variant. Every agent in a bundle must declare the same one (host, topic 748287), so bundles
# written for the 31B are re-declared in their YAML files. The 12B also needs the --hf-overrides the scorer passes.
MODELS = {
    "31b": ("gemma-4-31b-it-qat-w4a16-ct", []),
    "12b": ("gemma-4-12b-it-qat-w4a16-ct",
            ["--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}']),
}
BASE_MODEL_ID = MODELS["31b"][0]


def bundle_json(bundle: Path, model_id: str = BASE_MODEL_ID) -> str:
    files = {}
    for p in sorted(bundle.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            if p.suffix not in TEXT_EXT:
                raise SystemExit(f"binary file in bundle not supported yet: {p}")
            data = p.read_bytes()
            if model_id != BASE_MODEL_ID and p.suffix in (".yaml", ".yml"):
                data = data.decode("utf-8").replace(BASE_MODEL_ID, model_id).encode("utf-8")
            files[p.relative_to(bundle).as_posix()] = base64.b64encode(data).decode()
    return json.dumps(files)


def build(bundle: Path, mode: str, task_ids: list[str], wall_budget_s: int, synth: bool = False, n_par: int = 1,
          arms: dict[str, Path] | None = None, fast_kv: bool = False, lora_gate: bool = False,
          arm_adapters: dict[str, str] | None = None, hint_mode: str = "none", commit_issues: bool = False,
          model: str = "31b", scorer_like: bool = False, fresh: bool = False, replays_b64: str = "") -> dict:
    model_id, model_extra = MODELS[model]
    arms_json = json.dumps({name: json.loads(bundle_json(p, model_id)) for name, p in (arms or {}).items()})
    cfg = (f"MODE = {mode!r}\nTASK_IDS = {task_ids!r}\nWALL_BUDGET_S = {wall_budget_s}\nSYNTH = {synth!r}\nN_PAR = {n_par}\n"
           f"MODEL_ID = {model_id!r}\nMODEL_EXTRA_ARGS = {model_extra!r}\n"
           f"BUNDLE_JSON = {bundle_json(bundle, model_id)!r}\nARMS_JSON = {arms_json!r}\nFAST_KV = {fast_kv!r}\n"
           f"ARM_ADAPTERS_JSON = {json.dumps(arm_adapters or {})!r}\nHINT_MODE = {hint_mode!r}\n"
           f"COMMIT_ISSUES = {commit_issues!r}\nSCORER_LIKE = {scorer_like or fresh!r}\nFRESH = {fresh!r}\n"
           f"VIZ_EVAL_SOURCE = {(Path(__file__).resolve().parent / 'viz_eval.py').read_text(encoding='utf-8')!r}\n"
           f"REPLAYS_B64 = {replays_b64!r}\n")
    label = ", ".join(f"{n}={p.name}" for n, p in arms.items()) if arms else bundle.name
    cells = [("markdown", f"# Gemma 4 agent eval ({mode})\nOfficial swegemma Evaluator, subprocess sandbox. Bundle(s): `{label}`."),
             ("code", cfg), ("code", SETUP), ("code", BUNDLE),
             ("code", FAKE_MODEL if mode in ("gold", "null", "replay") else REAL_MODEL)]
    if lora_gate:
        cells.insert(len(cells) - 1, ("code", LORA_ADAPTERS))
        cells.append(("code", LORA_GATE))
    if mode == "rollout":
        cells.append(("code", ISSUES))
    cells += [("code", SCORER), ("code", RUN), ("code", SUMMARY), ("code", PLOTS)]
    return {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4,
            "cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n"),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", nargs="?", help="submission folder (omit when --arms is given)")
    ap.add_argument("--arms", default="", help="paired multi-bundle run in one session: name=dir,name=dir,... "
                    "(name=dir+ADAPTER_DIR adds a trained adapter found under an --adapter-sources output)")
    ap.add_argument("--adapter-sources", default="", help="comma list of notebooks (owner/slug) whose outputs hold adapter dirs")
    ap.add_argument("--hint", choices=["none", "loc", "names", "tests"], default="none",
                    help="rollout only: append a practice hint to feature tasks (render_sft --strip-hints removes it)")
    ap.add_argument("--mode", choices=["gold", "null", "real", "rollout", "replay"], required=True)
    ap.add_argument("--replays", default="", help="replay mode: JSONL from tools/research_loop/e1_prepare.py (recorded "
                    "edits per run + gold references); the tasks are taken from it")
    ap.add_argument("--fast-kv", action="store_true", help="0.92 GPU memory + fp8 KV for parallel agents (default for rollout)")
    ap.add_argument("--lora-gate", action="store_true", help="mount synthetic adapters and check vLLM applies them")
    ap.add_argument("--par", type=int, default=1, help="parallel agents (rollout/gold); evaluation runs keep 1")
    ap.add_argument("--tasks", help="file with one instance_id per line (default: all)")
    ap.add_argument("--synth-sources", default="", help="comma list of generator notebooks (owner/slug) to use instead of the competition tasks")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--wall-hours", type=float, default=None)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true", help="push with GPU off (for a teammate to run on their quota)")
    ap.add_argument("--commit-issues", action="store_true",
                    help="synthetic PR-mirror tasks: use the real commit message as the issue (frozen exam issues)")
    ap.add_argument("--timeout-hours", type=float, default=None)
    ap.add_argument("--model", choices=sorted(MODELS), default="31b", help="served Gemma 4 variant (bundles are re-declared)")
    ap.add_argument("--scorer-like", action="store_true",
                    help="public-repo tasks run in a scorer-like sandbox (clean venv, the scorer image's wheels; forum 751487)")
    ap.add_argument("--fresh", action="store_true",
                    help="add the FreshSWE-Py tasks named in --tasks (dataset moshegolderson/freshswe-py, pinned per-task "
                         "environments); implies --scorer-like")
    a = ap.parse_args()
    a.scorer_like = a.scorer_like or a.fresh
    if a.lora_gate and a.model != "31b":
        ap.error("--lora-gate builds 31B-shaped adapters")
    ids = [l.strip() for l in Path(a.tasks).read_text().splitlines() if l.strip()] if a.tasks else []
    replays_b64 = ""
    if a.mode == "replay":
        import gzip
        reps = [json.loads(l) for l in Path(a.replays).read_text(encoding="utf-8").splitlines() if l.strip()]
        replays_b64 = base64.b64encode(gzip.compress(json.dumps(reps).encode("utf-8"))).decode()
        ids = ids or sorted({r["task"] for r in reps})
    wall = a.wall_hours or (10.5 if a.mode in ("gold", "null", "replay") else 7.0)
    synth = [x.strip() for x in a.synth_sources.split(",") if x.strip()]
    arms, arm_adapters = {}, {}
    for kv in (x for x in a.arms.split(",") if x.strip()):
        name, spec = kv.split("=", 1)
        d, _, adir = spec.partition("+")
        arms[name] = Path(d)
        if adir:
            arm_adapters[name] = adir
    adapter_sources = [x.strip() for x in a.adapter_sources.split(",") if x.strip()]
    if arm_adapters and not adapter_sources:
        ap.error("arms with +ADAPTER_DIR need --adapter-sources")
    if not a.bundle and not arms:
        ap.error("give a bundle or --arms")
    nb = build(Path(a.bundle) if a.bundle else next(iter(arms.values())), a.mode, ids, int(wall * 3600), bool(synth),
               a.par, arms, a.fast_kv or a.mode == "rollout", a.lora_gate, arm_adapters, a.hint, a.commit_issues,
               a.model, a.scorer_like, a.fresh, replays_b64)
    out = HERE.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {len(ids) or 'all'} tasks)")
    if not a.push:
        return 0
    # Gate: every name a cell uses must be defined by it or an earlier cell (two GPU pilots died on `np`, `re`).
    import subprocess as _sp
    lint = _sp.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE / "lint_notebook.py"), str(out)],
                   capture_output=True, text=True)
    print(lint.stdout.strip())
    if lint.returncode != 0:
        print("NOT PUSHED: notebook lint failed")
        return 1
    # Push with the Kaggle CLI (>=2.x, separate venv) authenticated by the access token:
    # the MCP save_notebook call silently drops data sources, and the legacy kaggle.json key returns 401.
    import os, shutil, subprocess, tempfile
    meta = {"id": f"munalsingh/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            # --park: push with the GPU off so the push itself only does a short CPU run (it stops at the 4xL4 check)
            # and costs none of our GPU quota; a teammate then switches on GPU L4 x4 and runs it on their own quota.
            "enable_gpu": a.mode in ("real", "rollout") and not a.park, "enable_tpu": False, "enable_internet": False,
            "docker_image": DOCKER,
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"]
                               + (["zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                                   "zbigniewkirchner/gemma-4-agent-local-eval-pythons"] if a.scorer_like else [])
                               + (["moshegolderson/freshswe-py"] if a.fresh else []),
            "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": synth + adapter_sources,
            "model_sources": [f"google/gemma-4/Other/{MODELS[a.model][0]}/2"] if a.mode in ("real", "rollout") else []}
    if a.mode in ("real", "rollout") and not a.park:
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
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-800:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
