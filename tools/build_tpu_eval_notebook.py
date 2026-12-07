"""Build (and optionally push) the TPU examiner: our agent evaluation on a Kaggle TPU v5e-8 instead of 4xL4.

Same harness, tasks, sandbox and recording as build_eval_notebook.py (its BUNDLE / ISSUES / SCORER / RUN / SUMMARY /
PLOTS cells are reused unchanged); only serving differs:
  * the model is the scorer's served int4 checkpoint dequantized exactly to bf16 (TPU vLLM has no int4 w4a16 kernels),
    with one candidate's LoRA adapter MERGED into the weights (W + alpha/r * B @ A), so a notebook examines ONE model;
  * it is served by vLLM-TPU (pip package vllm-tpu, own venv so its JAX/libtpu pins cannot touch the harness) with the
    scorer's flags (adk_submission.server.VllmServer.build_cmd): gemma4 tool-call + reasoning parsers, thinking on,
    32768 context, tensor parallel over the 8 chips.
Each try of the candidate is an arm (<name>a, <name>b, ...), so one notebook gives e.g. 3 tries per task.

Usage (pilot: base model on 16 medium tasks, 3 tries; compare with the GPU history of the same tasks):
  python tools/build_tpu_eval_notebook.py --name v11 --tries 3 --tasks research/splits/tpu_pilot.txt \
      --synth-sources munalsingh/g4-synth-rebench,munalsingh/g4-synth-pr --scorer-like --commit-issues --slug g4-tpu-exam-pilot --push --park
  a candidate: add --adapter g4-tpu-rft2/adapter --adapter-sources munalsingh/g4-tpu-rft2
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
sys.path.insert(0, str(HERE))
import build_eval_notebook as E  # noqa: E402

TPU_SETUP = r'''
import glob, importlib, os, re, subprocess, sys, time
from pathlib import Path
T0 = time.time()
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ.setdefault('KAGGLE_SANDBOX_DIR', '/kaggle/input/competitions/gemma-4-developer-agent/sandbox')
WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
if not WHEELHOUSE_DIR.exists():
    WHEELHOUSE_DIR = Path(next(iter(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True))))
# The harness side only: the competition's harness wheels, with what they need from PyPI (the TPU image lacks the GPU
# image's litellm and friends). The CUDA serving stack in the wheelhouse (vllm and its deps) stays out: vLLM-TPU serves
# from its own venv.
HARNESS = re.compile(r'^(adk_eval_core|adk_submission|swegemma|google_adk|google_genai|transformers|tokenizers|safetensors|'
                     r'opentelemetry|anthropic)', re.I)
wheels = sorted(str(w) for w in WHEELHOUSE_DIR.glob('*.whl') if HARNESS.match(w.name))
PIP = [sys.executable, '-m', 'pip', 'install', '-q']
# The wheels exactly as the scorer pins them, without resolving them together: pip refuses that set as a whole
# (google-adk 1.36.1 vs the opentelemetry pins, pilot of 27 Oct), and the GPU image never resolves it either.
r = subprocess.run(PIP + ['--no-deps', *wheels], capture_output=True, text=True)
print('harness wheels:', [Path(w).name.split('-')[0] for w in wheels], 'rc', r.returncode, r.stderr[-800:])
subprocess.run(PIP + ['litellm', 'pyyaml', 'pandas', 'matplotlib', 'requests'], capture_output=True, text=True)
# then whatever they declare that the TPU image lacks, one package at a time (unpinned), until pip check finds none
for _round in range(5):
    chk = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True).stdout
    need = sorted(set(re.findall(r'requires ([A-Za-z0-9_.\-]+), which is not installed', chk)))
    if not need:
        break
    for req in need:
        subprocess.run(PIP + [req], capture_output=True, text=True)
    print(f'round {_round}: installed {need}')
_imp = subprocess.run([sys.executable, '-c', 'import swegemma, adk_submission, google.adk, litellm, yaml; '
                       'from swegemma.evaluate import Evaluator; print("harness imports ok")'], capture_output=True, text=True)
print(_imp.stdout.strip(), _imp.stderr[-1500:])
assert _imp.returncode == 0, 'harness does not import on this image'
importlib.invalidate_caches()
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
subprocess.run('python --version; nproc; free -g; df -h / /tmp /kaggle/working /dev/shm 2>/dev/null; ls /dev/accel* /dev/vfio 2>/dev/null | head', shell=True)
print(f'setup {time.time() - T0:.0f}s')
'''

TPU_SERVE = r'''
# 1. vLLM-TPU in its own venv (uv), so its JAX / libtpu / torch pins never meet the harness packages.
t = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
UV = str(Path(sys.executable).parent / 'uv') if (Path(sys.executable).parent / 'uv').exists() else 'uv'
VENV = Path('/tmp/vtpu')
subprocess.run([UV, 'venv', '-q', '--python', '3.12', str(VENV)], check=True)
VPY = str(VENV / 'bin' / 'python')
r = subprocess.run([UV, 'pip', 'install', '-q', '--python', VPY, VLLM_TPU_SPEC], capture_output=True, text=True)
print('vllm-tpu install rc', r.returncode, r.stderr[-2000:])
print(subprocess.run([VPY, '-c', 'import vllm, jax, importlib.metadata as m; print("vllm", vllm.__version__, "| jax", jax.__version__, '
                      '"| tpu_inference", m.version("tpu_inference")); print(jax.devices())'], capture_output=True, text=True).stdout)
print(f'vllm-tpu ready in {time.time() - t:.0f}s')

# 2. bf16 checkpoint: the served int4 weights dequantized exactly (int4 stored +8, 8 nibbles per int32, low nibble first,
#    group-32 bf16 scales along the input dim: the same math as the TPU trainer's INT4 cell), plus the arm's LoRA merged.
MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{MODEL_ID}/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(next(iter(glob.glob(f'/kaggle/input/models/**/{MODEL_ID}/*', recursive=True))))
CKPT = Path('/dev/shm/g4bf16') if Path('/dev/shm').exists() and shutil.disk_usage('/dev/shm').free > 90e9 else Path('/tmp/g4bf16')
CONVERT = r"""
import json, os, sys, glob, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, adapter = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.mkdir(parents=True, exist_ok=True)
lora, scale = {}, 0.0
if adapter:
    cfg = json.load(open(Path(adapter) / 'adapter_config.json')); scale = cfg['lora_alpha'] / cfg['r']
    with safe_open(str(Path(adapter) / 'adapter_model.safetensors'), 'pt') as f:
        for k in f.keys():
            base = k.replace('base_model.model.', '', 1).replace('.lora_A.weight', '').replace('.lora_B.weight', '')
            lora.setdefault(base, {})['A' if '.lora_A.' in k else 'B'] = f.get_tensor(k).float()
def dequant(packed, sc, shape):
    out, inp = int(shape[0]), int(shape[1])
    u = packed.to(torch.int32)
    q = torch.stack([(u >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(out, -1)[:, :inp].to(torch.int8) - 8
    return (q.float().reshape(out, sc.shape[1], -1) * sc.float()[:, :, None]).reshape(out, inp)
files = sorted(glob.glob(str(src / '*.safetensors')))
shard, size, n_shard, wmap, merged, deq = {}, 0, 0, {}, 0, 0
ret_num = ret_den = err_num = 0.0; n_ret = 0
def flush():
    global shard, size, n_shard
    if shard:
        name = f'model-{n_shard:05d}.safetensors'; save_file(shard, str(dst / name), metadata={'format': 'pt'})
        for k in shard: wmap[k] = name
        shard, size, n_shard = {}, 0, n_shard + 1
for fn in files:
    with safe_open(fn, 'pt') as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith(('.weight_scale', '.weight_shape', '.weight_zero_point', '.weight_g_idx')):
                continue
            if k.endswith('.weight_packed'):
                b = k[:-len('.weight_packed')]
                w = dequant(f.get_tensor(k), f.get_tensor(b + '.weight_scale'), f.get_tensor(b + '.weight_shape')); deq += 1
                name = b + '.weight'
            else:
                w = f.get_tensor(k); name = k; b = k[:-len('.weight')] if k.endswith('.weight') else None
            if b is not None and b in lora:
                d = lora.pop(b); delta = scale * (d['B'] @ d['A']); w0 = w.float(); w = w0 + delta; merged += 1
                # how much of the adapter survives rounding the merged weight to bf16 (the scorer adds B@A x unmerged)
                kept = w.to(torch.bfloat16).float() - w0.to(torch.bfloat16).float()
                dn = float(delta.norm()) or 1.0
                ret_num += float((kept * delta).sum()) / dn; ret_den += dn; err_num += float((kept - delta).norm()); n_ret += 1
            shard[name] = w.to(torch.bfloat16).contiguous(); size += shard[name].numel() * 2
            if size > 4e9:
                flush()
flush()
json.dump({'metadata': {}, 'weight_map': wmap}, open(dst / 'model.safetensors.index.json', 'w'))
# LoRA left over: only the duplicated v_proj of K=V layers (vLLM copies k_proj, which now carries the merged delta)
left = sorted(k for k in lora if not k.endswith('v_proj'))
print(json.dumps(dict(dequantized=deq, merged=merged, lora_left_unmerged=len(lora), lora_left_not_v=left[:5], shards=n_shard,
                      # share of the LoRA delta kept along its own direction, and the rounding error relative to it
                      delta_retained=round(ret_num / ret_den, 4) if ret_den else None,
                      delta_rel_error=round(err_num / ret_den, 4) if ret_den else None)))
assert not left, left
"""
def build_ckpt(adir):
    # one candidate's checkpoint at CKPT (rebuilt when the candidate changes: the LoRA targets cover nearly every weight)
    t = time.time()
    tag = adir or 'base'
    if (CKPT / '.candidate').exists() and (CKPT / '.candidate').read_text() == tag:
        return
    shutil.rmtree(CKPT, ignore_errors=True)
    apath = ''
    if adir:
        _s = [str(Path(p).parent) for p in glob.glob(f'/kaggle/input/**/{adir}/adapter_config.json', recursive=True)]
        assert len(_s) == 1, f'expected one {adir} in inputs, found {_s}'
        apath = _s[0]
    r = subprocess.run([VPY, '-c', CONVERT, str(MODEL_PATH), str(CKPT), apath], capture_output=True, text=True)
    print('convert rc', r.returncode, r.stdout[-1500:], r.stderr[-2500:])
    assert r.returncode == 0, 'checkpoint conversion failed'
    cfg_src = json.load(open(MODEL_PATH / 'config.json'))
    cfg_src.pop('quantization_config', None); cfg_src.get('text_config', {}).pop('quantization_config', None)
    cfg_src['torch_dtype'] = 'bfloat16'
    json.dump(cfg_src, open(CKPT / 'config.json', 'w'), indent=1)
    for p in MODEL_PATH.iterdir():
        if not p.name.endswith('.safetensors') and p.name not in ('config.json', 'model.safetensors.index.json') and not (CKPT / p.name).exists():
            os.symlink(p, CKPT / p.name)
    (CKPT / '.candidate').write_text(tag)
    print(f'bf16 checkpoint {CKPT} ({tag}) in {time.time() - t:.0f}s;', subprocess.run(['du', '-sh', str(CKPT)], capture_output=True, text=True).stdout)

# 3. Serve with the scorer's flags (adk_submission VllmServer.build_cmd + HARNESS_README 3.1), tensor parallel over 8 chips.
LOG = WORK / 'vllm_tpu_server.log'
FLAGS = ['--host', '127.0.0.1', '--port', '8000', '--served-model-name', MODEL_ID, '--max-model-len', '32768',
         '--tensor-parallel-size', '8', '--max-num-seqs', str(max(8, 2 * N_PAR)), '--enable-auto-tool-choice',
         '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4',
         '--reasoning-config', json.dumps({'reasoning_start_str': '<|channel>', 'reasoning_end_str': '<channel|>'}),
         '--default-chat-template-kwargs', json.dumps({'enable_thinking': True}), '--limit-mm-per-prompt', json.dumps({'image': 0})]
import requests

class TpuServer:
    base_url = 'http://127.0.0.1:8000/v1'
    log_path = LOG
    def __init__(self, flags):
        # persistent XLA cache: the second and later candidates of a session reuse the first one's compiled programs
        self.proc = subprocess.Popen([str(VENV / 'bin' / 'vllm'), 'serve', str(CKPT), *flags], stdout=open(LOG, 'a'),
                                     stderr=subprocess.STDOUT, env=dict(os.environ, VLLM_NO_USAGE_STATS='1',
                                     VLLM_XLA_CACHE_PATH='/tmp/xla_cache', JAX_COMPILATION_CACHE_DIR='/tmp/xla_cache'))
    def wait(self, timeout_s):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                return False
            try:
                if requests.get('http://127.0.0.1:8000/health', timeout=5).status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(15)
        return False
    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()

# 4. The same model binding as the GPU notebook (swegemma 0.2.11): the declared alias -> openai/<served name>. The URL is
#    fixed, so the binding outlives server restarts between candidates.
import litellm
from adk_submission import ModelRegistry
from google.adk.models.lite_llm import LiteLlm
litellm.drop_params = True
models = ModelRegistry()
models.register(MODEL_ID, LiteLlm(model=f'openai/{MODEL_ID}', api_base=TpuServer.base_url, api_key='EMPTY', num_retries=5))
adapters = None
CURRENT = ThreadDict()
_m = models.get(MODEL_ID)
SERVER = None
SERVE_LOG = []

def serve(adir):
    # (re)start vLLM-TPU on one candidate: build its checkpoint, start with the scorer's flags (dropping the optional
    # ones once if this vLLM lacks them), then one tool-call smoke request through the harness's own model binding
    global SERVER, FLAGS, ADAPTER
    ADAPTER = adir
    if SERVER is not None:
        SERVER.stop(); time.sleep(10)
    build_ckpt(adir)
    t = time.time()
    SERVER = TpuServer(FLAGS)
    ok = SERVER.wait(75 * 60)
    if not ok:
        print(open(LOG).read()[-4000:])
        SERVER.stop(); time.sleep(10)
        drop = {'--reasoning-config', '--default-chat-template-kwargs', '--limit-mm-per-prompt'}
        FLAGS = [x for i, x in enumerate(FLAGS) if x not in drop and (i == 0 or FLAGS[i - 1] not in drop)]
        SERVER = TpuServer(FLAGS)
        ok = SERVER.wait(75 * 60)
    assert ok, open(LOG).read()[-4000:]
    up = time.time() - t
    _t = time.time()
    # the binding by name: the SCORER cell reuses `_m` as a loop variable over modules (pilot v2 died on it)
    _r = litellm.completion(model=models.get(MODEL_ID).model, api_base=SERVER.base_url, api_key='EMPTY', max_tokens=512,
                            messages=[{'role': 'user', 'content': 'What is 17 * 23? Use the tool.'}],
                            tools=[{'type': 'function', 'function': {'name': 'calc', 'description': 'evaluate arithmetic',
                                    'parameters': {'type': 'object', 'properties': {'expr': {'type': 'string'}}, 'required': ['expr']}}}])
    _msg = _r.choices[0].message
    SERVE_LOG.append(dict(candidate=adir or 'base', up_s=round(up), flags=FLAGS))
    print(f'vLLM-TPU ({adir or "base"}) up in {up:.0f}s | smoke {time.time() - _t:.1f}s | tool_calls {_msg.tool_calls} | '
          f'reasoning {len(getattr(_msg, "reasoning_content", None) or "")} chars | {_r.usage}', flush=True)

# Record every request exactly as LiteLLM sends it (same recorder as the GPU notebook, for DPO/RFT data).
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
                model=kwargs.get('model'), ok=ok, platform='tpu', candidate=ADAPTER or 'base',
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
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._rec(kwargs, response_obj, start_time, end_time, True)
    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._rec(kwargs, response_obj, start_time, end_time, False)
litellm.callbacks = [CallRecorder()]
if not CANDIDATES:   # one candidate: serve it now (the rollout ISSUES cell after this one needs the model)
    serve(ADAPTER)
'''

LOOP = r'''
# Several candidates in one TPU session (a session waits ~24 h in the queue, so each one fills the 9 h cap): for each
# candidate, serve it and run all its tries over every task with the GPU notebook's RUN cell, its share of the time left,
# then the next. A hard stop well before the cap leaves time for the summary and the output upload.
assert all(RAW[t.instance_id].get('problem_statement') for t in tasks), 'multi-candidate runs need tasks with issues'
ALL_ARM_DIRS = dict(ARM_DIRS)
HARD_STOP_S = SESSION_HOURS * 3600 - 35 * 60
for _k, (_cname, _cadir) in enumerate(CANDIDATES):
    _left = HARD_STOP_S - (time.time() - T0)
    if _left < 40 * 60:
        print(f'not enough time left for {_cname}: skipped', flush=True); continue
    _share = _left / (len(CANDIDATES) - _k)
    _t_c = time.time()
    serve(_cadir)
    ARM_DIRS = {a: d for a, d in ALL_ARM_DIRS.items() if re.sub(r'(?<=\d)[b-z]$', '', a) == _cname}
    WALL_BUDGET_S = (time.time() - T0) + _share - (time.time() - _t_c)
    print(f'=== {_cname} ({_cadir or "base"}): arms {list(ARM_DIRS)}, {(WALL_BUDGET_S - (time.time() - T0)) / 3600:.2f} h for runs', flush=True)
    exec(RUN_SOURCE, globals())   # lint: defines make_cfg, rows_path
ARM_DIRS = ALL_ARM_DIRS
ARM_CFG = {name: make_cfg(d) for name, d in ARM_DIRS.items()}   # the summary cell pairs every arm of every candidate
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="one candidate: its name (ending in a digit); arms are <name>, <name>b, ...")
    ap.add_argument("--candidates", default="",
                    help="several candidates in one session, served one after another: name=adapter_dir,... (empty dir = "
                         "base), e.g. v11=,rft1=g4-tpu-rft1/adapter; names end in a digit")
    ap.add_argument("--session-hours", type=float, default=8.8, help="multi-candidate: the session's hard cap (Kaggle TPU: 9 h)")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--bundle", default="submissions/v11-prompt", help="the agent files (the adapter is merged into the model)")
    ap.add_argument("--adapter", default="", help="adapter dir in an --adapter-sources output, e.g. g4-tpu-rft2/adapter")
    ap.add_argument("--adapter-sources", default="")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--synth-sources", default="")
    ap.add_argument("--scorer-like", action="store_true")
    ap.add_argument("--commit-issues", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--par", type=int, default=6)
    ap.add_argument("--wall-hours", type=float, default=7.5)
    ap.add_argument("--vllm-tpu", default="vllm-tpu", help="pip spec for the vLLM TPU build")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true", help="push with the TPU off, for a teammate to run on their quota")
    a = ap.parse_args()
    cands = [tuple(x.strip().split("=", 1)) for x in a.candidates.split(",") if x.strip()]
    if bool(cands) == bool(a.name):
        ap.error("give --name (one candidate) or --candidates (several), not both")
    names = [n for n, _ in cands] or [a.name]
    if not all(n[-1].isdigit() for n in names):
        ap.error("candidate names must end in a digit (replicate arms <name>b, <name>c group by it)")
    if (a.adapter or any(d for _, d in cands)) and not a.adapter_sources:
        ap.error("adapter dirs need --adapter-sources")
    ids = [l.strip() for l in Path(a.tasks).read_text().splitlines() if l.strip()]
    synth = [x.strip() for x in a.synth_sources.split(",") if x.strip()]
    arms = {n + ("" if i == 0 else chr(97 + i)): Path(a.bundle) for n in names for i in range(a.tries)}
    nb = E.build(Path(a.bundle), "rollout", ids, int(a.wall_hours * 3600), bool(synth), a.par, arms, True, False, {},
                 "none", a.commit_issues, "31b", a.scorer_like, a.fresh)
    cells = nb["cells"]
    i_setup = next(i for i, c in enumerate(cells) if c["source"] == E.SETUP.strip("\n"))
    i_model = next(i for i, c in enumerate(cells) if c["source"] == E.REAL_MODEL.strip("\n"))
    cells[i_setup]["source"] = TPU_SETUP.strip("\n")
    cells[i_model]["source"] = TPU_SERVE.strip("\n")
    cells[1]["source"] += (f"\nADAPTER = {a.adapter!r}\nCANDIDATES = {cands!r}\nSESSION_HOURS = {a.session_hours}\n"
                           f"VLLM_TPU_SPEC = {a.vllm_tpu!r}\nRUN_SOURCE = {E.RUN.strip(chr(10))!r}\nimport json, shutil\n")
    if cands:   # tasks must already carry issues (no rollout issue writing), and the RUN cell runs once per candidate
        cells = [c for c in cells if c["source"] != E.ISSUES.strip("\n")]
        i_run = next(i for i, c in enumerate(cells) if c["source"] == E.RUN.strip("\n"))
        cells[i_run]["source"] = LOOP.strip("\n")
        nb["cells"] = cells
    label = ", ".join(f"{n} ({d or 'base'})" for n, d in cands) if cands else f"{a.name} ({a.adapter or 'base model'})"
    cells[0]["source"] = (f"# TPU examiner: {label}, {a.tries} tries per task\n"
                          "vLLM-TPU serving the scorer's int4 weights dequantized to bf16 (adapter merged); harness unchanged.")
    out = HERE.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(ids)} tasks x {a.tries} tries)")
    if not a.push:
        return 0
    lint = subprocess.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE / "lint_notebook.py"), str(out)],
                          capture_output=True, text=True)
    print(lint.stdout.strip())
    if lint.returncode != 0:
        print("NOT PUSHED: notebook lint failed")
        return 1
    adapter_sources = [x.strip() for x in a.adapter_sources.split(",") if x.strip()]
    meta = {"id": f"munalsingh/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": not a.park,
            "enable_internet": True,
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"]
                               + (["zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                                   "zbigniewkirchner/gemma-4-agent-local-eval-pythons"] if (a.scorer_like or a.fresh) else [])
                               + (["moshegolderson/freshswe-py"] if a.fresh else []),
            "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": synth + adapter_sources,
            "model_sources": ["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"],
            **({} if a.park else {"machine_shape": "TpuV5E8"})}
    tmp = Path(tempfile.mkdtemp(prefix="kpush_"))
    shutil.copy(out, tmp / f"{a.slug}.ipynb")
    (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp),
                        "-t", str(int(min(9.0, a.session_hours if cands else a.wall_hours + 1.5) * 3600))], env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-800:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
