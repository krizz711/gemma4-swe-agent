"""Run the TPU notebook's LORA/PROBE/TRAIN cells on a tiny CPU Gemma4 backbone (catches API/shape bugs).
Run: OPENBLAS_NUM_THREADS=1 C:/dev/kh-venv/Scripts/python tools/train/smoke_tpu_cells.py
"""
import json
import os
import sys
import tempfile

os.environ["KERAS_BACKEND"] = "jax"
sys.path.insert(0, os.path.dirname(__file__))
import build_tpu_notebook as B  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone  # noqa: E402
from keras_hub.src.utils.transformers.convert_gemma4 import convert_backbone_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
g = {}
exec(B.SETUP.replace("subprocess.run([sys.executable", "(lambda *a, **k: None)([sys.executable").replace("Path('/kaggle/working')", "Path(__import__('tempfile').mkdtemp())").replace("assert jax.devices()[0].platform == 'tpu'", "assert True or jax.devices()[0].platform == 'tpu'"), g)   # CPU smoke: skip the TPU check
exec(B.ATTN, g)                                   # no mesh here: chunked attention without sharding constraints
g["ATT_CHUNK"] = 32
cfg = json.load(open(os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))
tcfg = dict(cfg["text_config"], model_type="gemma4_text", hidden_size=64, intermediate_size=96, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
            global_head_dim=32, vocab_size=1024, layer_types=cfg["text_config"]["layer_types"][:6])
with keras.RematScope(mode="list_of_layers", layer_names=[f"decoder_block_{i}" for i in range(6)]):
    backbone = Gemma4Backbone(**convert_backbone_config(tcfg), dtype="float32")
rng = np.random.default_rng(0)
examples = []
for n in (90, 120, 60):
    ids = rng.integers(0, 1024, n).tolist()
    m = [0] * 20 + [1] * (n - 20)
    examples.append({"input_ids": ids, "loss_mask": m})
g.update(backbone=backbone, cfg={"text_config": tcfg}, EXAMPLES=examples, RANK=4, ALPHA=8, LR=1e-2, STEPS=6,
         EPOCHS=int(os.environ.get("SMOKE_EPOCHS", "0")), PROBE_BUCKETS=os.environ.get("SMOKE_EPOCHS", "0") == "0",
         BUCKETS=[64, 128], LORA_SOURCE=open(os.path.join(HERE, "lora_keras.py"), encoding="utf-8").read(),
         OUT=__import__("pathlib").Path(tempfile.mkdtemp()),
         DEADLINE_S=float(os.environ.get("SMOKE_DEADLINE", "1e9")))   # SMOKE_DEADLINE=0: the time guard stops at step 0
exec(B.LORA, g)
exec(B.LAYERWISE, g)                              # the notebook trains through the layer-wise step
exec(B.PROBE, g)
exec(B.TRAIN, g)
g.update(VIZ_TRAIN_SOURCE=open(os.path.join(HERE, '..', 'viz_train.py'), encoding='utf-8').read(), DATA_FILE='smoke.jsonl')
exec(B.PLOTS, g)                                 # figures; prints 'plots skipped' where matplotlib is missing
print('SMOKE step records:', len(g['METRICS'].get('step_T', [])), 'step_T,', len(g['METRICS'].get('step_s', [])), 'step_s')
L = g["METRICS"]["train_losses"]
print("SMOKE: base NLL", [round(x, 2) for x in g["METRICS"]["base_nll"]["nll"]], "| buckets", list(g["METRICS"]["buckets"]),
      "| train losses", [round(x, 2) for x in L], "| adapter tensors", g["METRICS"]["adapter_tensors"])
n_kv = sum(getattr(layer, "lora_k_eq_v", False) for _, layer in g["patched"])   # K=V layers also export v_proj
print("SMOKE OK" if L and min(L[-3:]) < L[0] and g["METRICS"]["adapter_tensors"] == 2 * (41 + n_kv) and n_kv == 1
      else "SMOKE CHECK FAILED")
