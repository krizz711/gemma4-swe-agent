"""Chunked training attention == KerasHub attention, under the notebook's 8-way mesh (8 virtual CPU devices).

Runs the notebook's LAYOUT + ATTN cells on a tiny Gemma4 (sliding window 8 < T, plus a K=V full-attention layer)
and compares the backbone output and the LoRA gradients with USE_CHUNKED_ATTN off (KerasHub path) vs on.
Run: OPENBLAS_NUM_THREADS=1 C:/dev/kh-venv/Scripts/python tools/train/test_chunked_attn.py
"""
import json
import os
import sys

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
sys.path.insert(0, os.path.dirname(__file__))
import build_tpu_notebook as B  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone  # noqa: E402
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
assert len(jax.devices()) == 8, jax.devices()
g = {"keras": keras, "jax": jax, "jnp": jnp, "np": np}
exec(B.LAYOUT, g)
exec(B.ATTN, g)
g["ATT_CHUNK"] = 16

cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))["text_config"]
cfg = dict(cfg, model_type="gemma4_text", hidden_size=64, intermediate_size=96, num_hidden_layers=6,
           num_attention_heads=8, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
           global_head_dim=32, vocab_size=512, layer_types=cfg["layer_types"][:6], sliding_window=8,
           max_position_embeddings=1024)
with keras.RematScope(mode="list_of_layers", layer_names=[f"decoder_block_{i}" for i in range(6)]):
    backbone = Gemma4Backbone(**convert_backbone_config(cfg), dtype="float32")
att = [backbone.get_layer(f"decoder_block_{i}").attention for i in range(6)]
print("sliding:", [a.use_sliding_window_attention for a in att], "| window", att[0].sliding_window_size,
      "| K=V:", [a.attention_k_eq_v for a in att])
print("query kernel sharding:", att[0].query_dense._kernel.value.sharding.spec if hasattr(att[0], "query_dense") else
      next(v for v in backbone.weights if v.path.endswith("decoder_block_0/attention/query/kernel")).value.sharding.spec)

exec(compile(open(os.path.join(HERE, "lora_keras.py"), encoding="utf-8").read(), "lora_keras.py", "exec"), g)
patched = g["add_lora"](backbone, rank=4, alpha=8)
rng = np.random.default_rng(1)
for _, layer in patched:
    layer.lora_B.assign(rng.normal(0, 0.05, tuple(layer.lora_B.shape)).astype("float32"))
tv = [v.value for v in backbone.trainable_variables]
ntv = [v.value for v in backbone.non_trainable_variables]
T = 64
x = {"token_ids": rng.integers(0, 512, (1, T)).astype("int32"), "padding_mask": np.ones((1, T), "int32"),
     "position_ids": np.arange(T, dtype="int32")[None]}


def run(chunked):
    g["USE_CHUNKED_ATTN"] = chunked

    def f(tv):
        h, _ = backbone.stateless_call(tv, ntv, x)
        return jnp.mean(jnp.sin(h) ** 2), h
    (loss, h), grads = jax.jit(jax.value_and_grad(f, has_aux=True))(tv)
    return np.asarray(h), [np.asarray(gr) for gr in grads]


h0, g0 = run(False)
h1, g1 = run(True)
dh = float(np.abs(h1 - h0).max())
dg = max(float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12)) for a, b in zip(g0, g1))
print(f"output max|diff| {dh:.2e} (scale {np.abs(h0).max():.2f}) | LoRA grad max rel diff {dg:.2e}")
# Negative control: an off-by-one window (one extra key per query) must be detected at this tolerance.
good = g["chunked_attention"]
g["chunked_attention"] = lambda q, k, v, w: good(q, k, v, None if w is None else w + 1)
h2, _ = run(True)
g["chunked_attention"] = good
ctrl = float(np.abs(h2 - h0).max())
print(f"negative control (window+1) max|diff| {ctrl:.2e} -> {'detected' if ctrl > 1e-3 else 'NOT DETECTED'}")
g["USE_CHUNKED_ATTN"] = True
print("CHUNKED ATTN OK" if dh < 1e-4 and dg < 1e-4 and ctrl > 1e-3 else "CHUNKED ATTN MISMATCH")
