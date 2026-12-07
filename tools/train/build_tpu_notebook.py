"""Build + push the Kaggle TPU v5e-8 LoRA notebook (proof run or real training). Trains on the served int4 weights.

Proof run: load the 31B QAT-unquantized weights text-only and sharded over 8 cores, check NLL on the model's
own recorded outputs (low NLL = loading + template + masks are right), measure memory and step time per
sequence bucket, train a few steps, export a PEFT adapter.
--mode dpo trains on preference pairs from tools/train/build_dpo.py instead (DPO + NLL on the chosen side), optionally
starting from an RFT adapter (--init-adapter, from an --adapter-sources notebook output) that is then the reference.
Usage: python tools/train/build_tpu_notebook.py --slug g4-tpu-proof --data munalsingh/g4-sft-proof --steps 12 --push
       python tools/train/build_tpu_notebook.py --slug g4-tpu-dpo1 --mode dpo --data munalsingh/g4-dpo1 \
           --data-file train.jsonl --val-file val.jsonl --epochs 3 --lr 2e-5 [--init-adapter g4-tpu-rft2/adapter \
           --adapter-sources munalsingh/g4-tpu-rft2] --push --park
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Base weights to train on: (Kaggle model instance, model source for the kernel metadata).
BASES = {"served": ("gemma-4-31b-it-qat-w4a16-ct", "google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"),
         "latent": ("gemma-4-31b-it-qat-q4_0-unquantized",
                    "google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2")}

SETUP = r'''
import os, sys, time, glob, json, subprocess
os.environ['KERAS_BACKEND'] = 'jax'
T0 = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'keras-hub==0.32.0', 'keras>=3.10', 'safetensors'], check=True)
import numpy as np, jax, jax.numpy as jnp, keras, keras_hub
from keras import ops
from pathlib import Path
print('jax', jax.__version__, '| keras', keras.__version__, '| keras_hub', keras_hub.__version__)
print(jax.devices())
# a parked push runs once on CPU: stop here instead of loading 31B weights into host RAM
assert jax.devices()[0].platform == 'tpu', 'run this notebook with the TPU v5e-8 accelerator'
OUT = Path('/kaggle/working'); OUT.mkdir(exist_ok=True)
METRICS = {}
def mem():
    out = []
    for d in jax.devices():
        try:
            s = d.memory_stats(); out.append((round(s['bytes_in_use'] / 2**30, 2), round(s.get('peak_bytes_in_use', 0) / 2**30, 2)))
        except Exception:
            out.append(None)
    return out
def host():
    try:
        import psutil
        vm = psutil.virtual_memory(); rss = psutil.Process().memory_info().rss
        return f'host RAM: process {rss / 2**30:.1f} GiB, available {vm.available / 2**30:.1f} of {vm.total / 2**30:.1f} GiB'
    except Exception as e:
        return f'host RAM: n/a ({e})'
# Run 3's kernel died with no message; log host RAM every 2 minutes so the next failure shows its cause.
import threading
def _host_watch():
    while True:
        time.sleep(120); print(f'[{time.time() - T0:.0f}s] {host()}', flush=True)
threading.Thread(target=_host_watch, daemon=True).start()
print(host())
'''

PATHS = r'''
cands = glob.glob(f'/kaggle/input/**/{BASE_INSTANCE}/**/config.json', recursive=True)
MODEL_DIR = Path(cands[0]).parent
DATA = glob.glob('/kaggle/input/**/' + DATA_FILE, recursive=True)[0]
print('model dir', MODEL_DIR, sorted(p.name for p in MODEL_DIR.iterdir())[:12])
# Text-only preset: the text_config with model_type gemma4_text, everything else symlinked (vision tower skipped).
TXT = Path('/tmp/g4text'); TXT.mkdir(exist_ok=True)
cfg = json.load(open(MODEL_DIR / 'config.json'))
json.dump(dict(cfg['text_config'], model_type='gemma4_text'), open(TXT / 'config.json', 'w'))
for f in MODEL_DIR.iterdir():
    if f.name != 'config.json' and not (TXT / f.name).exists():
        os.symlink(f, TXT / f.name)
EXAMPLES = [json.loads(l) for l in open(DATA)]
VAL = [json.loads(l) for l in open(glob.glob('/kaggle/input/**/' + VAL_FILE, recursive=True)[0])] if VAL_FILE else []
_ntok = lambda e: len(e['input_ids']) if 'input_ids' in e else max(len(e['chosen']['input_ids']), len(e['rejected']['input_ids']))
print(len(EXAMPLES), 'examples,', len(VAL), 'validation; token lengths', sorted(_ntok(e) for e in EXAMPLES)[::6])
'''

LAYOUT = r'''
devices = keras.distribution.list_devices()
mesh = keras.distribution.DeviceMesh((1, len(devices)), axis_names=('batch', 'model'), devices=devices)
lm = keras.distribution.LayoutMap(mesh)
lm['token_embedding/embeddings'] = ('model', None)                            # [vocab, d]
lm['decoder_block.*attention.*query.*kernel'] = ('model', None, None)        # [heads, d, head_dim]: 32 heads / 8
lm['decoder_block.*attention.*(key|value).*kernel'] = (None, 'model', None)  # [kv_heads, d, head_dim]: 4 K=V heads can't split 8 ways
lm['decoder_block.*attention_output.*kernel'] = ('model', None, None)         # [heads, head_dim, d]
lm['decoder_block.*ffw_gating.*kernel'] = (None, 'model')                     # [d, f] (gate and up)
lm['decoder_block.*ffw_linear.*kernel'] = ('model', None)                     # [f, d]
keras.distribution.set_distribution(keras.distribution.ModelParallel(layout_map=lm, batch_dim_name='batch'))
'''

ATTN = r'''
# Training attention. KerasHub's TPU splash path needs a concrete mask, so under jit it falls back to XLA attention
# that holds full fp32 [heads, T, T] scores on every chip (4 GB at T=4096: proof run 1 OOM). Same math here:
# causal, plus 0 <= i-j < W on sliding layers, computed per query chunk under jax.checkpoint with heads split
# over 'model'. Right padding only (padded keys follow every real query). Decoder-block outputs (the remat
# residuals) are sharded on d_model so they scale as T*d/8 per chip.
import functools
from jax.sharding import NamedSharding, PartitionSpec as PS
from keras_hub.src.models.gemma4 import gemma4_attention as _ga, gemma4_decoder_block as _gd
JMESH = mesh.backend_mesh if 'mesh' in globals() else None
ATT_CHUNK = 512
USE_CHUNKED_ATTN = True

def _shard(x, *spec):
    return jax.lax.with_sharding_constraint(x, NamedSharding(JMESH, PS(*spec))) if JMESH is not None else x

def chunked_attention(q, k, v, window):
    B, T, N, H = q.shape                                    # q [B,T,N,H]; k, v [B,T,Kh,H]; head n uses kv head n // (N/Kh)
    if k.shape[2] != N:
        k = jnp.repeat(k, N // k.shape[2], axis=2); v = jnp.repeat(v, N // v.shape[2], axis=2)
    q, k, v = (_shard(t, None, None, 'model', None) for t in (q, k, v))
    C = min(ATT_CHUNK, T)
    assert T % C == 0, (T, C)
    local = window is not None and window < T
    Wp = -(-(window - 1) // C) * C if local else 0          # left pad so every chunk sees a fixed-size key slab
    if local:
        k = jnp.pad(k, ((0, 0), (Wp, 0), (0, 0), (0, 0))); v = jnp.pad(v, ((0, 0), (Wp, 0), (0, 0), (0, 0)))
    L = Wp + C if local else T

    @jax.checkpoint
    def one(i):
        s = i * C
        qc = jax.lax.dynamic_slice_in_dim(q, s, C, axis=1)
        kc = jax.lax.dynamic_slice_in_dim(k, s, L, axis=1) if local else k
        vc = jax.lax.dynamic_slice_in_dim(v, s, L, axis=1) if local else v
        qp = s + jnp.arange(C)[:, None]; kp = (s - Wp if local else 0) + jnp.arange(L)[None, :]
        ok = (kp <= qp) & (kp >= 0)
        if window is not None:
            ok = ok & (qp - kp < window)
        lg = jnp.einsum('btnh,bsnh->bnts', qc, kc, preferred_element_type=jnp.float32)   # Gemma4 scale is 1.0
        p = jax.nn.softmax(jnp.where(ok[None, None], lg, -1e30), axis=-1).astype(vc.dtype)
        return jnp.einsum('bnts,bsnh->btnh', p, vc)

    out = jax.lax.map(one, jnp.arange(T // C))              # [T/C, B, C, N, H]
    return _shard(jnp.moveaxis(out, 0, 1).reshape(B, T, N, H), None, None, 'model', None)

_orig_attn = _ga.Gemma4TextAttention._compute_attention
def _attn(self, q, k, v, attention_mask, training=False, cache_update_index=0):
    if not USE_CHUNKED_ATTN or self.logit_soft_cap is not None or (self.dropout and training):
        return _orig_attn(self, q, k, v, attention_mask, training=training, cache_update_index=cache_update_index)
    return chunked_attention(q, k, v, self.sliding_window_size if self.use_sliding_window_attention else None)
_ga.Gemma4TextAttention._compute_attention = _attn

_orig_block_call = _gd.Gemma4TextDecoderBlock.call
@functools.wraps(_orig_block_call)                         # keep the signature Keras inspects
def _block_call(self, *a, **kw):
    x, c = _orig_block_call(self, *a, **kw)
    return (_shard(x, None, None, 'model') if USE_CHUNKED_ATTN else x), c
_gd.Gemma4TextDecoderBlock.call = _block_call
'''

INT4 = r'''
# Train on the weights the scorer serves. The served w4a16 checkpoint differs from the QAT-unquantized bf16 by
# 6.7% (relative norm, k_proj layer 0). Its scales are absmax/7.5 in bf16, so it was min-max quantized from the
# QAT weights. Requests for '<name>.weight' that exist only as weight_packed/weight_scale return the exact
# dequantized matrix: int4 stored +8 in 8 nibbles per int32 (low nibble first), group 32 along the input dim.
from keras_hub.src.utils.transformers import safetensor_utils as _su
_orig_get_tensor = _su.SafetensorLoader.get_tensor
INT4_STATS = {'dequantized': 0, 'plain': 0}

def dequant_int4(packed, scale, shape):
    out, inp = (int(s) for s in shape)
    u = np.ascontiguousarray(packed).view(np.uint32)
    q = np.empty((u.shape[0], u.shape[1] * 8), np.int8)
    for i in range(8):
        q[:, i::8] = ((u >> (4 * i)) & 0xF).astype(np.int8) - 8
    q = q[:, :inp]
    s = np.asarray(scale, dtype=np.float32)
    return (q.reshape(out, -1, inp // s.shape[1]).astype(np.float32) * s[:, :, None]).reshape(out, inp)

def _get_tensor(self, key):
    if key.endswith('.weight'):
        base = key[:-len('.weight')]
        try:
            packed = _orig_get_tensor(self, base + '.weight_packed')
        except Exception:
            packed = None
        if packed is not None:
            INT4_STATS['dequantized'] += 1
            return dequant_int4(packed, _orig_get_tensor(self, base + '.weight_scale'),
                                _orig_get_tensor(self, base + '.weight_shape'))
    INT4_STATS['plain'] += 1
    return _orig_get_tensor(self, key)
_su.SafetensorLoader.get_tensor = _get_tensor
'''

LOAD = r'''
import keras_hub.src.utils.transformers.convert_gemma4 as cg
cg._resolve_prefix = lambda loader, cands: 'model.language_model'  # multimodal checkpoint, text-only load
n_layers = cfg['text_config']['num_hidden_layers']
t = time.time()
with keras.RematScope(mode='list_of_layers', layer_names=[f'decoder_block_{i}' for i in range(n_layers)]):
    backbone = keras_hub.models.Gemma4Backbone.from_preset(str(TXT), dtype='bfloat16')
METRICS['load_s'] = round(time.time() - t)
METRICS['base'] = BASE_INSTANCE
if 'INT4_STATS' in globals():
    METRICS['int4'] = dict(INT4_STATS)
    want = 7 * n_layers - sum(lt == 'full_attention' for lt in cfg['text_config']['layer_types'])   # K=V layers: no v_proj
    if INT4_STATS['dequantized'] != want:
        print(f'WARNING: dequantized {INT4_STATS["dequantized"]} Linear weights, expected {want}')
print(f"loaded {BASE_INSTANCE} in {METRICS['load_s']}s; int4: {METRICS.get('int4')}; HBM (in use, peak) GiB per core:", mem())
'''

LORA = r'''
exec(compile(LORA_SOURCE, 'lora_keras.py', 'exec'))   # lint: defines add_lora, export_peft, load_peft, hf_to_keras, TARGETS
patched = add_lora(backbone, rank=RANK, alpha=ALPHA)
tvars = backbone.trainable_variables
ntvars = backbone.non_trainable_variables
emb_idx = next(i for i, v in enumerate(ntvars) if v.path.endswith('token_embedding/embeddings'))
CAP = float(backbone.final_logit_soft_cap or 0.0)
print(len(patched), 'LoRA layers;', len(tvars), 'trainable vars; soft cap', CAP, '| HBM:', mem())
METRICS['lora_layers'] = len(patched)

CHUNK = 512
def make_batch(ex, T):
    ids = np.array(ex['input_ids'][:T], 'int32'); m = np.array(ex['loss_mask'][:T], 'int32')
    tgt_idx = np.nonzero(m)[0]; tgt_idx = tgt_idx[tgt_idx > 0]
    P = T                                                  # fixed per bucket: one compile per bucket (run 1 recompiled per example, ~12 min each)
    pos = np.zeros(P, 'int32'); tgt = np.zeros(P, 'int32'); valid = np.zeros(P, 'float32')
    pos[:len(tgt_idx)] = tgt_idx - 1; tgt[:len(tgt_idx)] = ids[tgt_idx]; valid[:len(tgt_idx)] = 1
    pad = np.zeros(T, 'int32'); pad[:len(ids)] = ids
    pm = np.zeros(T, 'int32'); pm[:len(ids)] = 1
    return pad[None], pm[None], pos, tgt, valid

def loss_fn(tv, ntv, ids, pm, pos, tgt, valid):
    T = ids.shape[1]
    x = {'token_ids': ids, 'padding_mask': pm, 'position_ids': jnp.arange(T, dtype='int32')[None]}
    h, _ = backbone.stateless_call(tv, ntv, x)
    hs = jnp.take(h[0], pos, axis=0)                       # [P, d]
    emb = ntv[emb_idx]
    @jax.checkpoint
    def chunk_nll(hc, tc):                                 # logits only at supervised positions, in chunks
        lg = jnp.dot(hc, emb.T).astype('float32')
        if CAP: lg = CAP * jnp.tanh(lg / CAP)
        return -jnp.take_along_axis(jax.nn.log_softmax(lg), tc[:, None], 1)[:, 0]
    C = min(CHUNK, hs.shape[0])
    nll = jax.lax.map(lambda a: chunk_nll(*a), (hs.reshape(-1, C, hs.shape[-1]), tgt.reshape(-1, C)))
    nll = nll.reshape(-1)
    return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

if EPOCHS:   # real training: linear warmup over 5% of steps, then cosine decay to 10% of LR
    _total = EPOCHS * len(EXAMPLES); _warm = max(1, _total // 20)
    _lr = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=max(1, _total - _warm), alpha=0.1,
                                                 warmup_target=LR, warmup_steps=_warm)
else:
    _lr = LR
opt = keras.optimizers.AdamW(learning_rate=_lr, weight_decay=0.0, clipnorm=1.0)
opt.build(tvars)

@jax.jit
def eval_loss(tv, ntv, *b):
    return loss_fn(tv, ntv, *b)

@jax.jit
def train_step(tv, ntv, ov, *b):
    loss, grads = jax.value_and_grad(loss_fn)(tv, ntv, *b)
    tv2, ov2 = opt.stateless_apply(ov, grads, tv)
    return loss, tv2, ov2
'''

LAYERWISE = r'''
# Layer-wise forward/backward. Run 3 jitted all 60 decoder blocks as one program: the eval compile took 27 min and
# the train-step compile killed the host. Here one sliding block and one full block are compiled (forward, and
# backward via jax.vjp with recompute) and reused for all 60 layers in a Python loop, with each layer's own
# weights passed in. Same math as loss_fn: test_layerwise.py checks loss and LoRA grads against it.
import functools
assert getattr(backbone, 'per_layer_token_embedding', None) is None, 'per-layer inputs not supported here'
_blocks = [backbone.get_layer(f'decoder_block_{i}') for i in range(len(backbone.transformer_layers))]
_kinds = ['full' if t == 'full_attention' else 'sliding' for t in backbone.layer_types]
_TEMPLATE = {k: _blocks[_kinds.index(k)] for k in sorted(set(_kinds))}
_tpos = {id(v): i for i, v in enumerate(tvars)}
_npos = {id(v): i for i, v in enumerate(ntvars)}

def _plan(b):
    # add_lora freezes the block itself, so Keras lists LoRA vars under the block's non_trainable_variables.
    # Map each slot of the block's own (trainable, non_trainable) lists to a LoRA value ('L') or a frozen one ('F').
    slots, lidx, fidx = ([], []), [], []
    for lst, s in zip((b.trainable_variables, b.non_trainable_variables), slots):
        for v in lst:
            if id(v) in _tpos:
                s.append(('L', len(lidx))); lidx.append(_tpos[id(v)])
            else:
                s.append(('F', len(fidx))); fidx.append(_npos[id(v)])
    return slots, lidx, fidx

_plans = [_plan(b) for b in _blocks]
_SLOTS = {k: _plans[_kinds.index(k)][0] for k in _TEMPLATE}
_tidx = [p[1] for p in _plans]
_nidx = [p[2] for p in _plans]
strip = lambda p: p.split('/', 1)[1]
for b, k, p in zip(_blocks, _kinds, _plans):   # same-kind blocks must line up slot by slot with their template
    t = _TEMPLATE[k]
    assert p[0] == _SLOTS[k], b.name
    assert [strip(v.path) for v in b.variables] == [strip(v.path) for v in t.variables], b.name
    assert [tuple(v.shape) for v in b.variables] == [tuple(v.shape) for v in t.variables], b.name
assert sorted(i for p in _plans for i in p[1]) == list(range(len(tvars))), 'every LoRA variable sits in exactly one block'
_fn_layer = backbone.get_layer('final_normalization')
_fn_nidx = [_npos[id(v)] for v in _fn_layer.non_trainable_variables]
_emb_layer = backbone.get_layer('token_embedding')
_emb_nidx = [_npos[id(v)] for v in _emb_layer.non_trainable_variables]
_HIDDEN = backbone.hidden_dim

def _apply_block(kind, btv, bntv, x, pm, pos):
    # btv: this layer's LoRA values, bntv: its frozen values (both in template slot order).
    pick = lambda s: btv[s[1]] if s[0] == 'L' else bntv[s[1]]
    st, sn = _SLOTS[kind]
    out, _ = _TEMPLATE[kind].stateless_call([pick(s) for s in st], [pick(s) for s in sn], x,
                                            padding_mask=pm, positions=pos)
    return out[0]

@functools.partial(jax.jit, static_argnums=0)
def _block_fwd(kind, btv, bntv, x, pm, pos):
    return _apply_block(kind, btv, bntv, x, pm, pos)

@functools.partial(jax.jit, static_argnums=0)
def _block_bwd(kind, btv, bntv, x, pm, pos, gy):
    _, vjp = jax.vjp(lambda a, b: _apply_block(kind, a, bntv, b, pm, pos), btv, x)
    return vjp(gy)

@jax.jit
def _embed(emb_ntv, ids):
    x, _ = _emb_layer.stateless_call([], emb_ntv, ids)
    x = x * ops.cast(ops.sqrt(_HIDDEN), x.dtype)
    return _shard(x, None, None, 'model') if USE_CHUNKED_ATTN else x   # same layout as block outputs: one compile

def _head(fn_ntv, emb, xL, pos, tgt, valid):
    h, _ = _fn_layer.stateless_call([], fn_ntv, xL)
    hs = jnp.take(h[0], pos, axis=0)
    @jax.checkpoint
    def chunk_nll(hc, tc):
        lg = jnp.dot(hc, emb.T).astype('float32')
        if CAP: lg = CAP * jnp.tanh(lg / CAP)
        return -jnp.take_along_axis(jax.nn.log_softmax(lg), tc[:, None], 1)[:, 0]
    C = min(CHUNK, hs.shape[0])
    nll = jax.lax.map(lambda a: chunk_nll(*a), (hs.reshape(-1, C, hs.shape[-1]), tgt.reshape(-1, C))).reshape(-1)
    return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

_head_loss = jax.jit(_head)
_head_vg = jax.jit(jax.value_and_grad(_head, argnums=2))

@jax.jit
def _opt_apply(ov, grads, tv):
    return opt.stateless_apply(ov, grads, tv)

def _forward(tv, ntv, ids, pm):
    pos = jnp.arange(ids.shape[1], dtype='int32')[None]
    x = _embed([ntv[i] for i in _emb_nidx], ids)
    xs = []
    for l, k in enumerate(_kinds):
        xs.append(x)
        x = _block_fwd(k, [tv[i] for i in _tidx[l]], [ntv[i] for i in _nidx[l]], x, pm, pos)
    return x, xs, pos

def eval_loss(tv, ntv, ids, pm, pos_idx, tgt, valid):
    xL, _, _ = _forward(tv, ntv, ids, pm)
    return _head_loss([ntv[i] for i in _fn_nidx], ntv[emb_idx], xL, pos_idx, tgt, valid)

def loss_and_grads(tv, ntv, ids, pm, pos_idx, tgt, valid):
    xL, xs, pos = _forward(tv, ntv, ids, pm)
    loss, g = _head_vg([ntv[i] for i in _fn_nidx], ntv[emb_idx], xL, pos_idx, tgt, valid)
    grads = [None] * len(tv)
    for l in reversed(range(len(_kinds))):
        gtv, g = _block_bwd(_kinds[l], [tv[i] for i in _tidx[l]], [ntv[i] for i in _nidx[l]], xs[l], pm, pos, g)
        xs[l] = None
        for i, gi in zip(_tidx[l], gtv):
            grads[i] = gi
    assert all(gr is not None for gr in grads), 'a trainable variable got no gradient'
    return loss, grads

def train_step(tv, ntv, ov, *b):
    loss, grads = loss_and_grads(tv, ntv, *b)
    tv2, ov2 = _opt_apply(ov, grads, tv)
    # Keep LoRA values on their original shardings so the block programs are not recompiled after a step.
    tv2 = [jax.device_put(a, ref.sharding) for a, ref in zip(tv2, tv)]
    return loss, tv2, ov2
print('layer-wise step: kinds', {k: _kinds.count(k) for k in _TEMPLATE}, '|', host())
'''

PROBE = r'''
tv = [v.value for v in tvars]; ntv = [v.value for v in ntvars]; ov = [v.value for v in opt.variables]
# 1. Correctness: NLL of the model on its own recorded outputs (B=0, so this is the base model).
nlls = []
TE = BUCKETS[0]
for ex in [e for e in EXAMPLES if sum(e['loss_mask'][:TE]) > 0][:4]:
    t = time.time(); b = make_batch(ex, TE)
    nlls.append(float(eval_loss(tv, ntv, *b))); print(f'eval NLL@{TE} {nlls[-1]:.3f} ({time.time()-t:.0f}s)', flush=True)
METRICS['base_nll'] = dict(T=TE, nll=nlls)
print('mean base NLL on own outputs:', np.mean(nlls), '(expect well under 1.5 if loading/template/masks are right)')
# 2. Memory + step time per sequence bucket (proof runs; a probe step also trains, so real runs skip it).
METRICS['buckets'] = {}
for T in (BUCKETS if PROBE_BUCKETS else []):
    ex = max(EXAMPLES, key=lambda e: len(e['input_ids']))
    try:
        b = make_batch(ex, T)
        t = time.time(); loss, tv, ov = train_step(tv, ntv, ov, *b); loss.block_until_ready(); c = time.time() - t
        t = time.time(); loss, tv, ov = train_step(tv, ntv, ov, *b); loss.block_until_ready(); s = time.time() - t
        METRICS['buckets'][T] = dict(compile_plus_step_s=round(c), step_s=round(s, 1), loss=float(loss), hbm=mem())
        print(f'T={T}: first {c:.0f}s, step {s:.1f}s, loss {float(loss):.3f}, HBM {mem()}', flush=True)
    except Exception as e:
        METRICS['buckets'][T] = dict(error=f'{type(e).__name__}: {str(e)[:300]}')
        print(f'T={T} FAILED: {type(e).__name__}: {str(e)[:300]}', flush=True)
        break
json.dump(METRICS, open(OUT / 'tpu_metrics.json', 'w'), indent=1, default=str)
'''

TRAIN = r'''
ok = [T for T, r in METRICS['buckets'].items() if 'error' not in r] if PROBE_BUCKETS else list(BUCKETS)
TMAX = max(ok) if ok else None
losses = []
if TMAX is None:
    print('no bucket fits; skipping training')
if EPOCHS:   # every example once per epoch, shuffled; examples longer than the largest bucket are left out
    _fit = [i for i, e in enumerate(EXAMPLES) if TMAX and len(e['input_ids']) <= TMAX]
    _rng = np.random.default_rng(0)
    order = [int(i) for _ in range(EPOCHS) for i in _rng.permutation(_fit)]
    METRICS['train_examples'] = dict(fit=len(_fit), total=len(EXAMPLES), steps=len(order))
else:
    order = [s % len(EXAMPLES) for s in range(STEPS)]
for step, k in enumerate(order if TMAX else []):
    if time.time() - T0 > DEADLINE_S:   # the kernel timeout kills the run with nothing saved: stop and export instead
        print(f'time guard: stopping before step {step} of {len(order)} at {time.time() - T0:.0f}s', flush=True)
        METRICS['stopped_at_step'] = step
        break
    ex = EXAMPLES[k]
    T = next((B for B in sorted(ok) if B >= len(ex['input_ids'])), TMAX)
    t = time.time(); loss, tv, ov = train_step(tv, ntv, ov, *make_batch(ex, T)); losses.append(float(loss))
    METRICS.setdefault('step_T', []).append(int(T)); METRICS.setdefault('step_s', []).append(round(time.time() - t, 2))
    print(f'step {step}: T={T} loss {losses[-1]:.3f} ({time.time()-t:.1f}s)', flush=True)
    if EPOCHS and (step + 1) % len(_fit) == 0 and step + 1 < len(order):   # mid-run checkpoint per epoch
        for v, val in zip(tvars, tv):
            v.assign(val)
        _e = (step + 1) // len(_fit)
        export_peft(patched, str(OUT / f'adapter_e{_e}'), RANK, ALPHA)
        METRICS.setdefault('export_steps', []).append(step + 1)
        print(f'exported adapter_e{_e} after {step + 1} steps', flush=True)
METRICS['train_losses'] = losses
for v, val in zip(tvars, tv):
    v.assign(val)
n = export_peft(patched, str(OUT / 'adapter'), RANK, ALPHA)
METRICS['adapter_tensors'] = n
METRICS['total_s'] = round(time.time() - T0)
json.dump(METRICS, open(OUT / 'tpu_metrics.json', 'w'), indent=1, default=str)
print(json.dumps(METRICS, indent=1, default=str))
'''

PLOTS = r'''
# Training figures for the paper (tools/viz_train.py, embedded): loss per step with a rolling mean against the base
# model's loss, and step time per sequence bucket. Written to /kaggle/working/figs; never fails the run.
try:
    from IPython.display import Image, display
    _viz = {'__name__': 'viz_train'}
    exec(compile(VIZ_TRAIN_SOURCE, 'viz_train.py', 'exec'), _viz)   # lint: defines plot_train, from_metrics
    _b = METRICS.get('base_nll') or {}
    _base = float(np.mean(_b['nll'])) if _b.get('nll') else None
    for _p in _viz['plot_train']({DATA_FILE.rsplit('.', 1)[0]: _viz['from_metrics'](METRICS)}, OUT / 'figs', base_nll=_base):
        print(_p.name); display(Image(filename=str(_p)))
except (Exception, SystemExit) as _e:
    print('plots skipped:', type(_e).__name__, str(_e)[:300])
'''


DPO_DEFS = r'''
# DPO (Rafailov et al. 2023) on same-task pairs from tools/train/build_dpo.py: chosen = a solved run, rejected = a failed
# run of the same task, identical prompt. One pair per step, layer-wise like SFT. A side's summed log-prob over its
# supervised tokens is lp = -n * (mean NLL), so loss_and_grads gives value and gradient per side; the two backward passes
# run one after the other and their LoRA gradients are combined by the chain rule (test_dpo.py checks this against
# jax.grad of the joint loss):
#   z = BETA * ((lp_c - ref_c) - (lp_r - ref_r));   loss = softplus(-z) + SFT_ALPHA * nll_c
#   grad = (BETA * sigmoid(-z) * n_c + SFT_ALPHA) * g_c - BETA * sigmoid(-z) * n_r * g_r     (g = grad of mean NLL)
# The NLL term on the chosen side (RPO, Pang et al. 2024) keeps the chosen likelihood from falling as the margin grows.
# The reference is the starting policy: the base model, or INIT_ADAPTER (e.g. an RFT adapter) when one is given.
import math
if INIT_ADAPTER:
    _src = [Path(p).parent for p in glob.glob(f'/kaggle/input/**/{INIT_ADAPTER}/adapter_config.json', recursive=True)]
    assert len(_src) == 1, f'expected one {INIT_ADAPTER} in inputs, found {_src}'
    print('init adapter', _src[0], load_peft(patched, str(_src[0]), RANK, ALPHA), 'tensors')
    METRICS['init_adapter'] = str(_src[0])
tv = [v.value for v in tvars]; ntv = [v.value for v in ntvars]; ov = [v.value for v in opt.variables]
_fits = lambda e: max(len(e['chosen']['input_ids']), len(e['rejected']['input_ids'])) <= max(BUCKETS)
_bucket = lambda side: next(B for B in sorted(BUCKETS) if B >= len(side['input_ids']))

def side_logp(tv, side):
    # forward only: (summed log-prob of the side's supervised tokens, their count)
    b = make_batch(side, _bucket(side)); n = float(b[4].sum())
    return -float(eval_loss(tv, ntv, *b)) * n, n

def pair_ref(tv, ex):
    return side_logp(tv, ex['chosen'])[0], side_logp(tv, ex['rejected'])[0]

@jax.jit
def _combine(gc, gr, wc, wr):
    return [wc * a - wr * b for a, b in zip(gc, gr)]

def softplus(x):
    return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))

def dpo_grads(tv, ex, ref):
    out = []
    for name in ('chosen', 'rejected'):
        b = make_batch(ex[name], _bucket(ex[name])); n = float(b[4].sum())
        nll, g = loss_and_grads(tv, ntv, *b)
        out.append((-float(nll) * n, n, float(nll), g))
    (lp_c, n_c, nll_c, g_c), (lp_r, n_r, _, g_r) = out
    z = BETA * ((lp_c - ref[0]) - (lp_r - ref[1]))
    sg = 1.0 / (1.0 + math.exp(min(z, 50.0)))       # sigmoid(-z)
    grads = _combine(g_c, g_r, BETA * sg * n_c + SFT_ALPHA, BETA * sg * n_r)
    m = dict(dpo=softplus(-z), z=z, r_c=BETA * (lp_c - ref[0]), r_r=BETA * (lp_r - ref[1]), nll_c=nll_c)
    m['loss'] = m['dpo'] + SFT_ALPHA * nll_c
    return m, grads

def dpo_step(tv, ov, ex, ref):
    m, grads = dpo_grads(tv, ex, ref)
    tv2, ov2 = _opt_apply(ov, grads, tv)
    return m, [jax.device_put(a, r.sharding) for a, r in zip(tv2, tv)], ov2   # keep shardings: no recompiles

VAL_FIT, VAL_REF = [], []

def val_eval(tv, tag):
    # preference on pairs from held-out repos: z > 0 = the policy moved toward the solved run, relative to the reference
    if not VAL_FIT:
        return
    zs, rc, rr = [], [], []
    for ex, ref in zip(VAL_FIT, VAL_REF):
        lc, lr = side_logp(tv, ex['chosen'])[0], side_logp(tv, ex['rejected'])[0]
        rc.append(BETA * (lc - ref[0])); rr.append(BETA * (lr - ref[1])); zs.append(rc[-1] - rr[-1])
    v = dict(tag=tag, acc=float(np.mean(np.array(zs) > 0)), margin=float(np.mean(zs)), r_c=float(np.mean(rc)),
             r_r=float(np.mean(rr)), n=len(zs), step=len(METRICS.get('dpo_z', [])), z=[round(x, 4) for x in zs],
             tasks=[e.get('task') for e in VAL_FIT])
    METRICS.setdefault('val', []).append(v)
    print(f"validation ({tag}, {len(zs)} held-out-repo pairs): accuracy {v['acc']:.2f}, margin {v['margin']:+.3f}, "
          f"chosen reward {v['r_c']:+.3f}, rejected reward {v['r_r']:+.3f}", flush=True)
'''

DPO_TRAIN = r'''
_fit = [i for i, e in enumerate(EXAMPLES) if _fits(e)]
VAL_FIT = [e for e in VAL if _fits(e)]
t = time.time()
REF = {i: pair_ref(tv, EXAMPLES[i]) for i in _fit}
VAL_REF = [pair_ref(tv, e) for e in VAL_FIT]
METRICS['ref_pass_s'] = round(time.time() - t)
_nll = lambda e, r: (-r[0] / sum(e['chosen']['loss_mask']), -r[1] / sum(e['rejected']['loss_mask']))
_ref_nll = np.array([_nll(EXAMPLES[i], REF[i]) for i in _fit])
METRICS['ref_nll'] = dict(chosen=float(_ref_nll[:, 0].mean()), rejected=float(_ref_nll[:, 1].mean()))
print(f"reference pass: {len(_fit)} pairs + {len(VAL_FIT)} validation in {METRICS['ref_pass_s']}s; mean NLL chosen "
      f"{METRICS['ref_nll']['chosen']:.3f}, rejected {METRICS['ref_nll']['rejected']:.3f} (expect well under 1.5)", flush=True)
_rng = np.random.default_rng(0)
order = [int(i) for _ in range(EPOCHS) for i in _rng.permutation(_fit)]
METRICS['train_examples'] = dict(fit=len(_fit), total=len(EXAMPLES), steps=len(order), val=len(VAL_FIT))
losses = []
for step, k in enumerate(order):
    if time.time() - T0 > DEADLINE_S:   # the kernel timeout kills the run with nothing saved: stop and export instead
        print(f'time guard: stopping before step {step} of {len(order)} at {time.time() - T0:.0f}s', flush=True)
        METRICS['stopped_at_step'] = step
        break
    t = time.time()
    m, tv, ov = dpo_step(tv, ov, EXAMPLES[k], REF[k])
    losses.append(m['loss'])
    for key in ('dpo', 'z', 'r_c', 'r_r', 'nll_c'):
        METRICS.setdefault('dpo_' + key, []).append(round(m[key], 5))
    T = _bucket(EXAMPLES[k]['chosen'])
    METRICS.setdefault('step_T', []).append(int(T)); METRICS.setdefault('step_s', []).append(round(time.time() - t, 2))
    print(f"step {step}: T={T} loss {m['loss']:.3f} ({time.time() - t:.1f}s) dpo {m['dpo']:.3f} z {m['z']:+.3f} "
          f"r_c {m['r_c']:+.3f} r_r {m['r_r']:+.3f} nll_c {m['nll_c']:.3f}", flush=True)
    if (step + 1) % len(_fit) == 0:      # epoch end: held-out-repo preference, and a checkpoint unless it is the last step
        _e = (step + 1) // len(_fit)
        val_eval(tv, f'epoch {_e}')
        if step + 1 < len(order):
            for v, val in zip(tvars, tv):
                v.assign(val)
            export_peft(patched, str(OUT / f'adapter_e{_e}'), RANK, ALPHA)
            METRICS.setdefault('export_steps', []).append(step + 1)
            print(f'exported adapter_e{_e} after {step + 1} steps', flush=True)
if _fit and len(losses) % len(_fit):
    val_eval(tv, f'stopped at step {len(losses)}')
METRICS['train_losses'] = losses
for v, val in zip(tvars, tv):
    v.assign(val)
METRICS['adapter_tensors'] = export_peft(patched, str(OUT / 'adapter'), RANK, ALPHA)
METRICS['total_s'] = round(time.time() - T0)
json.dump(METRICS, open(OUT / 'tpu_metrics.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in METRICS.items() if not k.startswith(('dpo_', 'step_'))}, indent=1, default=str))
'''

DPO_EVAL = r'''
# Generalization check (no training): on solved-vs-failed pairs from medium tasks the adapters never trained on, does each
# adapter prefer the solved run more than the reference does? z > 0 on a pair = yes. The reference is the base model, or
# REF_ADAPTER (e.g. the RFT adapter a DPO run started from). Every listed adapter is scored on the same pairs.
if REF_ADAPTER:
    _r = [Path(p).parent for p in glob.glob(f'/kaggle/input/**/{REF_ADAPTER}/adapter_config.json', recursive=True)]
    assert len(_r) == 1, f'expected one {REF_ADAPTER} in inputs, found {_r}'
    load_peft(patched, str(_r[0]), RANK, ALPHA)
    tv = [v.value for v in tvars]
VAL_FIT = [e for e in EXAMPLES if _fits(e)]
t = time.time()
VAL_REF = [pair_ref(tv, e) for e in VAL_FIT]
print(f'reference ({REF_ADAPTER or "base"}) on {len(VAL_FIT)} pairs in {time.time() - t:.0f}s', flush=True)
for _name in EVAL_ADAPTERS:
    _s = [Path(p).parent for p in glob.glob(f'/kaggle/input/**/{_name}/adapter_config.json', recursive=True)]
    if len(_s) != 1:
        print(f'{_name}: expected one adapter dir, found {_s}; skipped'); continue
    load_peft(patched, str(_s[0]), RANK, ALPHA)
    val_eval([v.value for v in tvars], _name)
METRICS['total_s'] = round(time.time() - T0)
json.dump(METRICS, open(OUT / 'tpu_metrics.json', 'w'), indent=1, default=str)
try:
    from IPython.display import Image, display
    _viz = {'__name__': 'viz_train'}
    exec(compile(VIZ_TRAIN_SOURCE, 'viz_train.py', 'exec'), _viz)   # lint: defines plot_dpo_eval
    for _p in _viz['plot_dpo_eval'](METRICS, OUT / 'figs'):
        print(_p.name); display(Image(filename=str(_p)))
except (Exception, SystemExit) as _e:
    print('plots skipped:', type(_e).__name__, str(_e)[:300])
'''

DPO_PLOTS = r'''
# DPO figures (tools/viz_train.plot_dpo): loss, implicit rewards of chosen vs rejected, preference accuracy (train
# rolling, held-out repos per epoch). Written to /kaggle/working/figs; never fails the run.
try:
    for _p in _viz['plot_dpo'](METRICS, OUT / 'figs'):
        print(_p.name); display(Image(filename=str(_p)))
except (Exception, SystemExit) as _e:
    print('dpo plots skipped:', type(_e).__name__, str(_e)[:300])
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--data", required=True, help="Kaggle dataset owner/slug with the SFT jsonl")
    ap.add_argument("--data-file", default="proof_v2.jsonl")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=0, help="real training: passes over the data (0 = proof run with --steps)")
    ap.add_argument("--no-probe", action="store_true", help="skip the bucket probe (it trains extra steps on one example)")
    ap.add_argument("--buckets", default="8192,16384")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--base", choices=sorted(BASES), default="served",
                    help="served = the scorer's int4 checkpoint, dequantized exactly; latent = QAT-unquantized bf16")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--park", action="store_true", help="push with the TPU off, for a teammate to run on their quota")
    ap.add_argument("--mode", choices=["sft", "dpo", "dpo-eval"], default="sft",
                    help="dpo-eval: no training; score --eval-adapters on the pairs in --data-file (unseen tasks)")
    ap.add_argument("--val-file", default="", help="dpo: validation pairs (held-out repos) in the same dataset")
    ap.add_argument("--beta", type=float, default=0.1, help="dpo: KL strength")
    ap.add_argument("--sft-alpha", type=float, default=1.0, help="dpo: weight of the chosen side's mean NLL")
    ap.add_argument("--init-adapter", default="",
                    help="dpo: start from (and use as the reference) this adapter dir, e.g. g4-tpu-rft2/adapter")
    ap.add_argument("--adapter-sources", default="", help="comma list of notebooks (owner/slug) whose outputs hold the adapters")
    ap.add_argument("--eval-adapters", default="", help="dpo-eval: comma list of adapter dirs, e.g. g4-tpu-dpo1/adapter,g4-tpu-dpo1/adapter_e1")
    ap.add_argument("--ref-adapter", default="", help="dpo-eval: the reference (default base), e.g. the RFT adapter DPO started from")
    a = ap.parse_args()
    if a.mode == "dpo" and not a.epochs:
        ap.error("--mode dpo needs --epochs")
    if (a.init_adapter or a.eval_adapters or a.ref_adapter) and not a.adapter_sources:
        ap.error("adapter dirs need --adapter-sources")
    if a.mode == "dpo-eval" and (a.init_adapter or not a.eval_adapters):
        ap.error("--mode dpo-eval takes --eval-adapters (and --ref-adapter), not --init-adapter")
    cfg = (f"BASE_INSTANCE = {BASES[a.base][0]!r}\nDATA_FILE = {a.data_file!r}\nRANK = {a.rank}\nALPHA = {a.alpha}\nLR = {a.lr}\nSTEPS = {a.steps}\n"
           f"BUCKETS = {[int(x) for x in a.buckets.split(',')]}\nEPOCHS = {a.epochs}\nPROBE_BUCKETS = {not a.no_probe}\n"
           f"VAL_FILE = {a.val_file!r}\nBETA = {a.beta}\nSFT_ALPHA = {a.sft_alpha}\nINIT_ADAPTER = {a.init_adapter!r}\n"
           f"EVAL_ADAPTERS = {[x.strip() for x in a.eval_adapters.split(',') if x.strip()]!r}\nREF_ADAPTER = {a.ref_adapter!r}\n"
           f"DEADLINE_S = {int(a.hours * 3600) - 1800}   # training stops here; 30 min left to export\n"
           f"LORA_SOURCE ={(HERE / 'lora_keras.py').read_text(encoding='utf-8')!r}\n"
           f"VIZ_TRAIN_SOURCE = {(HERE.parent / 'viz_train.py').read_text(encoding='utf-8')!r}\n")
    tail = {"sft": [PROBE, TRAIN, PLOTS], "dpo": [DPO_DEFS, DPO_TRAIN, PLOTS, DPO_PLOTS],
            "dpo-eval": [DPO_DEFS, DPO_EVAL]}[a.mode]
    cells = [cfg, SETUP, PATHS, LAYOUT, ATTN] + ([INT4] if a.base == "served" else []) + [LOAD, LORA, LAYERWISE] + tail
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": c.strip("\n")}
                    for c in cells]}
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)
    if not a.push:
        return 0
    lint = subprocess.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE.parent / "lint_notebook.py"), str(out)],
                          capture_output=True, text=True)
    print(lint.stdout.strip())
    if lint.returncode != 0:
        print("NOT PUSHED: notebook lint failed")
        return 1
    meta = {"id": f"munalsingh/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": not a.park,
            "enable_internet": True, "dataset_sources": [a.data],
            # the editor saves TPU v5e-8 as TpuV5E8; an API push with the old TpuV38 sat "QUEUED" for 36 h on 18-19 Oct
            # without ever appearing in the account's active sessions
            **({} if a.park else {"machine_shape": "TpuV5E8"}),
            "competition_sources": ["gemma-4-developer-agent"],
            "kernel_sources": [x.strip() for x in a.adapter_sources.split(",") if x.strip()],
            "model_sources": [BASES[a.base][1]]}
    tmp = Path(tempfile.mkdtemp(prefix="kpush_"))
    shutil.copy(out, tmp / f"{a.slug}.ipynb")
    (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp),
                        "-t", str(int(a.hours * 3600))], env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
