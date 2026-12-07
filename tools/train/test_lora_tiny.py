"""CPU test of lora_keras.py on a tiny Gemma4 text backbone shaped like the 31B (sliding + full/K=V layers).

Checks:
  1. LoRA attaches to q/k/v/o + gate/up/down in every block (no v on full-attention K=V layers).
  2. B=0 -> output identical to the base model; B!=0 -> output changes.
  3. Gradients reach every LoRA variable, including the FFN ones used via the direct-matmul "HOTFIX" path.
  4. Export matches KerasHub's independent HF exporter: HF(kernel with LoRA) - HF(base kernel) == scale * B @ A.
Run: C:/dev/kh-venv/Scripts/python tools/train/test_lora_tiny.py
"""
import json
import os
import sys
import tempfile

os.environ["KERAS_BACKEND"] = "jax"
import jax
import jax.numpy as jnp
import keras
import numpy as np
from keras import ops
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config
from keras_hub.src.utils.transformers.export import gemma4 as hf_export

sys.path.insert(0, os.path.dirname(__file__))
import lora_keras  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))["text_config"]
cfg = dict(cfg, model_type="gemma4_text", hidden_size=64, intermediate_size=96, num_hidden_layers=6,
           num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
           global_head_dim=32, vocab_size=512, layer_types=cfg["layer_types"][:6], max_position_embeddings=1024)
kwargs = convert_backbone_config(cfg)
backbone = Gemma4Backbone(**kwargs, dtype="float32")
T = 12
x = {"token_ids": np.random.default_rng(0).integers(0, 512, (1, T)).astype("int32"),
     "padding_mask": np.ones((1, T), "int32"), "position_ids": np.arange(T, dtype="int32")[None]}
base_out = np.asarray(backbone(x))
base_hf = {k: np.asarray(v) for k, v in hf_export.get_gemma4_weights(backbone).items()} \
    if hasattr(hf_export, "get_gemma4_weights") else None

R, ALPHA = 4, 8
patched = lora_keras.add_lora(backbone, rank=R, alpha=ALPHA)
names = [n for n, _ in patched]
print(f"1. {len(patched)} LoRA layers;", sorted({n.split('.', 4)[-1] for n in names}))
full = [i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"]
assert all(f"model.language_model.layers.{i}.self_attn.v_proj" not in names for i in full), "v_proj on K=V layer"
assert len(patched) == 7 * 6 - len(full), len(patched)

out0 = np.asarray(backbone(x))
print("2a. B=0 output identical:", np.allclose(out0, base_out, atol=1e-6))
rng = np.random.default_rng(1)
for _, layer in patched:
    layer.lora_B.assign(rng.normal(0, 0.05, tuple(layer.lora_B.shape)).astype("float32"))
out1 = np.asarray(backbone(x))
print("2b. B!=0 output changed:", not np.allclose(out1, base_out, atol=1e-4))

tv = backbone.trainable_variables
ntv = backbone.non_trainable_variables
print(f"3a. trainable variables: {len(tv)} (expect {2 * len(patched)}), all LoRA:",
      all(v.name in ("lora_A", "lora_B") for v in tv))


def loss(tvals):
    out, _ = backbone.stateless_call(tvals, [v.value for v in ntv], x)
    return jnp.mean(out ** 2)


grads = jax.grad(loss)([v.value for v in tv])
gnorm = {v.path: float(jnp.linalg.norm(g)) for v, g in zip(tv, grads)}
ffn_A = [p for p in gnorm if ("ffw" in p) and p.endswith("lora_A")]
print("3b. nonzero grads on all LoRA vars:", all(g > 0 for g in gnorm.values()),
      f"| FFN lora_A grads nonzero: {sum(gnorm[p] > 0 for p in ffn_A)}/{len(ffn_A)}")

# 4. Independent check against KerasHub's own Keras->HF exporter.
with tempfile.TemporaryDirectory() as td:
    lora_keras.export_peft(patched, td, R, ALPHA)
    from safetensors.numpy import load_file
    ad = load_file(os.path.join(td, "adapter_model.safetensors"))
    print("4a. adapter tensors:", len(ad), "| config:", json.load(open(os.path.join(td, "adapter_config.json")))["target_modules"])

worst = 0.0
for name, layer in patched:
    i = int(name.split(".")[3])
    block = backbone.get_layer(f"decoder_block_{i}")
    hf_eff, hf_base = {}, {}
    hf_export._add_text_decoder_block(hf_eff, block, i, "model.language_model.")      # uses layer.kernel (with LoRA)
    saved = layer.__class__
    layer.__class__ = saved.__mro__[1]                                                 # temporarily un-patch
    hf_export._add_text_decoder_block(hf_base, block, i, "model.language_model.")
    layer.__class__ = saved
    key = name + ".weight"
    got = np.asarray(hf_eff[key]) - np.asarray(hf_base[key])
    want = (ALPHA / R) * ad[f"base_model.model.{name}.lora_B.weight"] @ ad[f"base_model.model.{name}.lora_A.weight"]
    worst = max(worst, float(np.abs(got - want).max()))
print(f"4b. max |HF exporter delta - scale*B@A| over {len(patched)} layers: {worst:.2e}  ->", "OK" if worst < 1e-5 else "MISMATCH")

# 5. vLLM 0.19.1 (scorer wheel) view of the adapter. On K=V layers vLLM copies base k_proj into the V slot
#    of qkv_proj and applies a v_proj LoRA only if one exists, while Keras computes V = key_dense(x) (LoRA'd).
P = "base_model.model.model.language_model.layers.{}.self_attn.{}_proj.lora_{}.weight"
kv_ok = all(np.array_equal(ad[P.format(i, "v", ab)], ad[P.format(i, "k", ab)]) for i in full for ab in "AB")
sliding_own_v = all(not np.array_equal(ad[P.format(i, "v", "A")], ad[P.format(i, "k", "A")])
                    for i in range(6) if i not in full)
# parse_fine_tuned_lora_name: strip base_model.model., map "model.language_model." -> "language_model.model.".
mods = {k[len("base_model.model."):].replace("model.language_model.", "language_model.model.", 1).rsplit(".lora_", 1)[0]
        for k in ad}
expected = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
print(f"5. K=V layers export v_proj == k_proj: {kv_ok} | sliding layers keep own v_proj: {sliding_own_v} |",
      f"{len(mods)} vLLM modules, all under language_model.model.layers with expected suffixes:",
      all(m.startswith("language_model.model.layers.") and m.rsplit(".", 1)[-1] in expected for m in mods),
      "| tensors", len(ad), "== 2*(layers+K=V):", len(ad) == 2 * (len(patched) + len(full)))
