"""Layer-wise training step == monolithic jit, under the notebook's 8-way mesh (8 virtual CPU devices).

Runs the notebook's SETUP/LAYOUT/ATTN/LORA cells on a tiny Gemma4 (sliding window 8 < T, plus K=V full layers),
keeps the monolithic eval_loss/loss_fn, then runs the LAYERWISE cell and compares the loss and every LoRA gradient.
Also checks that only one block program per kind is compiled. The real model gets exactly this code path.
Run: OPENBLAS_NUM_THREADS=1 C:/dev/kh-venv/Scripts/python tools/train/test_layerwise.py
"""
import json
import os
import sys
import tempfile

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
sys.path.insert(0, os.path.dirname(__file__))
import build_tpu_notebook as B  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone  # noqa: E402
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
g = {}
exec(B.SETUP.replace("subprocess.run([sys.executable", "(lambda *a, **k: None)([sys.executable")
     .replace("Path('/kaggle/working')", "Path(__import__('tempfile').mkdtemp())"), g)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
assert len(jax.devices()) == 8
exec(B.LAYOUT, g)
exec(B.ATTN, g)
g["ATT_CHUNK"] = 16

cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))["text_config"]
n_layers = 12                                                  # 2 groups of [5 sliding + 1 full]
cfg = dict(cfg, model_type="gemma4_text", hidden_size=64, intermediate_size=96, num_hidden_layers=n_layers,
           num_attention_heads=8, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
           global_head_dim=32, vocab_size=512, layer_types=cfg["layer_types"][:n_layers], sliding_window=8,
           max_position_embeddings=1024)
with keras.RematScope(mode="list_of_layers", layer_names=[f"decoder_block_{i}" for i in range(n_layers)]):
    backbone = Gemma4Backbone(**convert_backbone_config(cfg), dtype="float32")
g.update(backbone=backbone, cfg={"text_config": cfg}, RANK=4, ALPHA=8, LR=1e-3,
         LORA_SOURCE=open(os.path.join(HERE, "lora_keras.py"), encoding="utf-8").read())
exec(B.LORA, g)
rng = np.random.default_rng(1)
for _, layer in g["patched"]:
    layer.lora_B.assign(rng.normal(0, 0.05, tuple(layer.lora_B.shape)).astype("float32"))
tv = [v.value for v in g["tvars"]]
ntv = [v.value for v in g["ntvars"]]
T = 64
ex = {"input_ids": rng.integers(0, 512, 60).tolist(), "loss_mask": [0] * 10 + [1] * 50}
b = g["make_batch"](ex, T)

mono_eval = g["eval_loss"]
mono_loss, mono_grads = jax.jit(jax.value_and_grad(g["loss_fn"]))(tv, ntv, *b)
mono_eval_v = float(mono_eval(tv, ntv, *b))

exec(B.LAYERWISE, g)
lw_eval_v = float(g["eval_loss"](tv, ntv, *b))
lw_loss, lw_grads = g["loss_and_grads"](tv, ntv, *b)
dl = abs(float(lw_loss) - float(mono_loss))
rel = max(float(jnp.abs(a - c).max() / (jnp.abs(c).max() + 1e-12)) for a, c in zip(lw_grads, mono_grads))
nz = sum(float(jnp.abs(c).max()) > 0 for c in mono_grads)
print(f"loss mono {float(mono_loss):.6f} | layer-wise {float(lw_loss):.6f} | diff {dl:.2e}")
print(f"eval mono {mono_eval_v:.6f} | layer-wise {lw_eval_v:.6f}")
print(f"LoRA grads: {len(lw_grads)} tensors ({nz} nonzero in mono); max relative diff {rel:.2e}")

# One optimizer step through the notebook's train_step, then a second step: loss must go down on this example.
ov = [v.value for v in g["opt"].variables]
l0, tv1, ov1 = g["train_step"](tv, ntv, ov, *b)
l1, tv2, ov2 = g["train_step"](tv1, ntv, ov1, *b)
fwd_n, bwd_n = g["_block_fwd"]._cache_size(), g["_block_bwd"]._cache_size()
print(f"train_step losses {float(l0):.4f} -> {float(l1):.4f}; compiled block programs: fwd {fwd_n}, bwd {bwd_n} "
      f"(for {n_layers} layers)")
ok = dl < 1e-5 and abs(lw_eval_v - mono_eval_v) < 1e-5 and rel < 1e-4 and nz == len(lw_grads) \
    and float(l1) < float(l0) and fwd_n == 2 and bwd_n == 2
print("LAYERWISE OK" if ok else "LAYERWISE MISMATCH")
