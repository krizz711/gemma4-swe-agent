"""Add v_proj LoRA = k_proj LoRA on Gemma4 K=V full-attention layers of an adapter exported before 8 Oct.

Keras computes V from key_dense on those layers, so the trained k_proj delta moves V too; vLLM 0.19.1 copies
base k_proj into the V slot of qkv_proj and adds a delta there only if the adapter has v_proj.
Run: python tools/train/fix_kv_adapter.py <adapter_dir> [research/model_files/config.json]
"""
import json
import os
import sys

from safetensors.numpy import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
adir = sys.argv[1]
cfg = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "research", "model_files", "config.json")))
tc = cfg.get("text_config", cfg)
full = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"] if tc.get("attention_k_eq_v") else []
path = os.path.join(adir, "adapter_model.safetensors")
ad = load_file(path)
P = "base_model.model.model.language_model.layers.{}.self_attn.{}_proj.lora_{}.weight"
added = 0
for i in full:
    for ab in "AB":
        k, v = P.format(i, "k", ab), P.format(i, "v", ab)
        if k in ad and v not in ad:
            ad[v] = ad[k].copy()
            added += 1
if added:
    save_file(ad, path)
    cpath = os.path.join(adir, "adapter_config.json")
    acfg = json.load(open(cpath))
    acfg["target_modules"] = sorted(set(acfg["target_modules"]) | {"v_proj"})
    json.dump(acfg, open(cpath, "w"), indent=2)
print(f"K=V layers {len(full)}; added {added} tensors; total {len(ad)}")
