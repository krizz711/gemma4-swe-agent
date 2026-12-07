"""The notebook's INT4 cell loads a served-format (w4a16 pack-quantized) checkpoint exactly.

Builds a tiny Gemma4, writes its text weights as a single model.safetensors in the served layout (Linear weights as
weight_packed int32 + weight_scale bf16 + weight_shape; norms/embeddings plain bf16), loads it with
Gemma4Backbone.from_preset through the patched loader, and compares every ported weight with the dequantized values.
Run: OPENBLAS_NUM_THREADS=1 C:/dev/kh-venv/Scripts/python tools/train/test_int4_load.py
"""
import json
import os
import re
import sys
import tempfile

os.environ["KERAS_BACKEND"] = "jax"
sys.path.insert(0, os.path.dirname(__file__))
import build_tpu_notebook as B  # noqa: E402
import keras  # noqa: E402
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone  # noqa: E402
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config  # noqa: E402
from keras_hub.src.utils.transformers.export import gemma4 as hf_export  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))["text_config"]
cfg = dict(cfg, model_type="gemma4_text", hidden_size=64, intermediate_size=128, num_hidden_layers=6,
           num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=32,
           global_head_dim=64, vocab_size=512, layer_types=cfg["layer_types"][:6], max_position_embeddings=1024)
src = Gemma4Backbone(**convert_backbone_config(cfg), dtype="float32")
hf = {k: np.asarray(v, dtype=np.float32) for k, v in hf_export.get_gemma4_weights_map(src).items()}
print("exported keys:", len(hf), "| e.g.", sorted(hf)[:2])
pfx = "model.language_model."
hf = {(k if k.startswith(pfx) else pfx + k[len("model."):] if k.startswith("model.") else pfx + k): v for k, v in hf.items()}

LINEAR = re.compile(r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight$")
rng = np.random.default_rng(0)
served, expect = {}, {}
for k, w in hf.items():
    if not LINEAR.search(k):
        bw = w.astype(ml_dtypes.bfloat16)
        served[k] = bw
        expect[k] = bw.astype(np.float32)
        continue
    out, inp = w.shape
    w = w * (1 + 0.5 * rng.standard_normal(w.shape)).astype(np.float32)   # break any structure
    g = w.reshape(out, -1, 32)
    scale = (np.abs(g).max(-1) / 7.5).astype(ml_dtypes.bfloat16)
    q = np.clip(np.round(g / scale.astype(np.float32)[:, :, None]), -8, 7).astype(np.int32).reshape(out, inp)
    nib = (q + 8).astype(np.uint32).reshape(out, -1, 8)
    packed = np.zeros(nib.shape[:2], np.uint32)
    for i in range(8):
        packed |= nib[:, :, i] << (4 * i)
    base = k[: -len(".weight")]
    served[base + ".weight_packed"] = packed.view(np.int32)
    served[base + ".weight_scale"] = scale
    served[base + ".weight_shape"] = np.array([out, inp], np.int64)
    expect[k] = (q.reshape(out, -1, 32) * scale.astype(np.float32)[:, :, None]).reshape(out, inp)

d = tempfile.mkdtemp()
save_file(served, os.path.join(d, "model.safetensors"))
json.dump(cfg, open(os.path.join(d, "config.json"), "w"))

g = {"np": np}
exec(B.INT4, g)
import keras_hub.src.utils.transformers.convert_gemma4 as cg  # noqa: E402
cg._resolve_prefix = lambda loader, cands: "model.language_model"
dst = Gemma4Backbone.from_preset(d, dtype="float32")
print("loader calls:", g["INT4_STATS"])
got = {k: np.asarray(v, dtype=np.float32) for k, v in hf_export.get_gemma4_weights_map(dst).items()}
got = {(k if k.startswith(pfx) else pfx + k[len("model."):] if k.startswith("model.") else pfx + k): v for k, v in got.items()}
n_lin = sum(bool(LINEAR.search(k)) for k in expect)
worst = max(float(np.abs(got[k] - expect[k]).max()) for k in expect)
missing = sorted(set(expect) - set(got))
print(f"{len(expect)} weights compared ({n_lin} int4 Linear); max |loaded - expected| = {worst:.2e}; missing {missing[:3]}")
ok = worst == 0.0 and not missing and g["INT4_STATS"]["dequantized"] == n_lin
print("INT4 LOAD OK" if ok else "INT4 LOAD MISMATCH")
