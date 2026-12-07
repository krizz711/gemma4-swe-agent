"""DPO mode of the TPU notebook == the joint DPO loss, under the notebook's 8-way mesh (8 virtual CPU devices).

Runs the notebook's SETUP/LAYOUT/ATTN/LORA/LAYERWISE cells on a tiny Gemma4, then the DPO_DEFS cell, and checks:
  1. dpo_grads (two layer-wise backward passes combined by the chain rule) == jax.grad of the joint loss
     softplus(-beta * ((lp_c - ref_c) - (lp_r - ref_r))) + alpha * nll_c computed with the monolithic loss_fn;
  2. load_peft(export_peft(...)) restores every LoRA value, and INIT_ADAPTER loads it from an input dir;
  3. the DPO_TRAIN cell runs end to end (reference pass, epochs, held-out validation, checkpoints, export): z = 0 at the
     first step (policy == reference) and the training pairs end up preferred (mean z > 0 in the last epoch);
  4. viz_train.plot_dpo writes its figure.
Run: OPENBLAS_NUM_THREADS=1 C:/dev/kh-venv/Scripts/python tools/train/test_dpo.py
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_tpu_notebook as B  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone  # noqa: E402
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = Path(tempfile.mkdtemp(prefix="test_dpo_"))
g = {}
exec(B.SETUP.replace("subprocess.run([sys.executable", "(lambda *a, **k: None)([sys.executable")
     .replace("Path('/kaggle/working')", f"Path({str(WORK / 'out')!r})")
     .replace("assert jax.devices()[0].platform == 'tpu'", "assert True or jax.devices()[0].platform == 'tpu'"), g)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
assert len(jax.devices()) == 8
exec(B.LAYOUT, g)
exec(B.ATTN, g)
g["ATT_CHUNK"] = 16

cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))["text_config"]
n_layers = 12
cfg = dict(cfg, model_type="gemma4_text", hidden_size=64, intermediate_size=96, num_hidden_layers=n_layers,
           num_attention_heads=8, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
           global_head_dim=32, vocab_size=512, layer_types=cfg["layer_types"][:n_layers], sliding_window=8,
           max_position_embeddings=1024)
with keras.RematScope(mode="list_of_layers", layer_names=[f"decoder_block_{i}" for i in range(n_layers)]):
    backbone = Gemma4Backbone(**convert_backbone_config(cfg), dtype="float32")
rng = np.random.default_rng(1)


def side(n, n_prompt):
    return {"input_ids": rng.integers(0, 512, n).tolist(), "loss_mask": [0] * n_prompt + [1] * (n - n_prompt)}


def pair():
    prompt = rng.integers(0, 512, 12).tolist()
    c, r = side(rng.integers(40, 64), 12), side(rng.integers(30, 64), 12)
    c["input_ids"][:12] = prompt; r["input_ids"][:12] = prompt
    return {"chosen": c, "rejected": r}


EXAMPLES, VAL = [pair() for _ in range(3)], [pair() for _ in range(2)]
g.update(backbone=backbone, cfg={"text_config": cfg}, RANK=4, ALPHA=8, LR=1e-3, EPOCHS=0, EXAMPLES=EXAMPLES,
         LORA_SOURCE=open(os.path.join(HERE, "lora_keras.py"), encoding="utf-8").read())
exec(B.LORA, g)
for _, layer in g["patched"]:
    layer.lora_B.assign(rng.normal(0, 0.05, tuple(layer.lora_B.shape)).astype("float32"))
exec(B.LAYERWISE, g)
g.update(BUCKETS=[64], BETA=0.1, SFT_ALPHA=1.0, INIT_ADAPTER="", EPOCHS=2, VAL=VAL, DEADLINE_S=10 ** 9)
exec(B.DPO_DEFS, g)
ok = True

# 1. chain-rule gradients == jax.grad of the joint loss (refs offset so sigmoid(-z) is not 0.5)
tv, ntv, ex = g["tv"], g["ntv"], EXAMPLES[0]
lp_c0, lp_r0 = g["pair_ref"](tv, ex)
ref = (lp_c0 + 3.0, lp_r0 - 2.0)
m, grads = g["dpo_grads"](tv, ex, ref)
bc, br = g["make_batch"](ex["chosen"], 64), g["make_batch"](ex["rejected"], 64)
n_c, n_r = float(bc[4].sum()), float(br[4].sum())


def joint(tv):
    nll_c, nll_r = g["loss_fn"](tv, ntv, *bc), g["loss_fn"](tv, ntv, *br)
    z = 0.1 * ((-n_c * nll_c - ref[0]) - (-n_r * nll_r - ref[1]))
    return jax.nn.softplus(-z) + 1.0 * nll_c


jl, jg = jax.jit(jax.value_and_grad(joint))(tv)
rel = max(float(jnp.abs(a - c).max() / (jnp.abs(c).max() + 1e-12)) for a, c in zip(grads, jg))
print(f"1. loss chain-rule {m['loss']:.6f} | joint {float(jl):.6f}; z {m['z']:+.4f}; LoRA grads max relative diff {rel:.2e}")
ok &= abs(m["loss"] - float(jl)) < 1e-4 and rel < 1e-3 and abs(m["z"]) > 0.05

# 2. export -> load round trip, and INIT_ADAPTER from an input dir
for v, val in zip(g["tvars"], tv):
    v.assign(val)
adir = WORK / "input" / "rft-run" / "adapter"
g["export_peft"](g["patched"], str(adir), 4, 8)
saved = [np.array(v.value) for v in g["tvars"]]
for v in g["tvars"]:
    v.assign(np.zeros(v.shape, "float32"))
g["INIT_ADAPTER"] = "rft-run/adapter"
exec(B.DPO_DEFS.replace("/kaggle/input", str(WORK / "input").replace("\\", "/")), g)
same = all(np.array_equal(np.array(v.value), s) for v, s in zip(g["tvars"], saved))
print(f"2. load_peft round trip via INIT_ADAPTER: {'identical' if same else 'MISMATCH'} ({len(saved)} LoRA variables)")
ok &= same

# 3. the training cell end to end
exec(B.DPO_TRAIN, g)
M = g["METRICS"]
z = M["dpo_z"]
last = float(np.mean(z[-len(EXAMPLES):]))
files = sorted(p.name for p in (WORK / "out").iterdir())
print(f"3. steps {len(z)}; z first {z[0]:+.5f}, last-epoch mean {last:+.4f}; val {[(v['tag'], round(v['acc'], 2)) for v in M['val']]}; "
      f"ref NLL {M['ref_nll']}; outputs {files}")
ok &= len(z) == 6 and abs(z[0]) < 1e-3 and last > 0 and len(M["val"]) == 2 and "adapter_e1" in files and "adapter" in files
ok &= math.isclose(M["dpo_dpo"][0], math.log(2), abs_tol=1e-3)

# 3b. dpo-eval: score the trained adapter and the round-trip one on the validation pairs against the base reference
g["export_peft"](g["patched"], str(WORK / "input" / "dpo-run" / "adapter"), 4, 8)   # the adapter DPO_TRAIN just trained
for v in g["tvars"]:
    v.assign(np.zeros(v.shape, "float32"))                                            # base model as the reference
g.update(EXAMPLES=VAL, REF_ADAPTER="", EVAL_ADAPTERS=["dpo-run/adapter", "rft-run/adapter", "missing/adapter"], METRICS={})
g["INIT_ADAPTER"] = ""
exec(B.DPO_DEFS, g)
exec(B.DPO_EVAL.replace("/kaggle/input", str(WORK / "input").replace("\\", "/")), g)
ev = g["METRICS"].get("val", [])
print(f"3b. dpo-eval scored {[(v['tag'], round(v['acc'], 2), round(v['margin'], 3)) for v in ev]}")
ok &= [v["tag"] for v in ev] == ["dpo-run/adapter", "rft-run/adapter"] and all(len(v["z"]) == len(VAL) for v in ev)

# 4. figure (the training venv may lack matplotlib: then plot the saved metrics with viz_train --dpo elsewhere)
try:
    import viz_train  # noqa: E402
    paths = viz_train.plot_dpo(M, WORK / "figs")
    print("4. figure", [p.name for p in paths])
    ok &= len(paths) == 1 and paths[0].exists()
except ImportError as e:
    print(f"4. figure skipped ({e}): python tools/viz_train.py --dpo {WORK / 'out' / 'tpu_metrics.json'} --out {WORK / 'figs'}")
print("DPO OK" if ok else "DPO MISMATCH")
print("work dir", WORK)
