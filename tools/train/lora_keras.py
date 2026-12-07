"""Standard (PEFT-layout) LoRA for KerasHub Gemma4 decoder layers, exportable exactly to vLLM.

Why custom:
  * KerasHub's built-in EinsumDense LoRA factorises per head (kernel [n, d, h] -> a [n, d, r] @ b [r, h]),
    which is not a rank-r PEFT adapter on the HF [n*h, d] matrix. Converting it would need rank n*r.
  * Gemma4's dense FFN computes `ops.matmul(x, layer.kernel)` directly (a "HOTFIX" in
    gemma4_decoder_block.py), so patching `call` would silently skip the MLP.

So each target layer gets PEFT-native variables lora_A [r, in] and lora_B [out, r] (HF orientation), and its
`kernel` property returns base + (alpha/r) * hf_to_keras(B @ A). The hf_to_keras maps are the inverses of
KerasHub's own HF->Keras converter hooks (keras_hub/src/utils/transformers/convert_gemma4.py), so export is
a plain copy: base_model.model.model.language_model.layers.{i}.{self_attn|mlp}.{proj}.lora_{A|B}.weight.
"""
from __future__ import annotations

import json
import math
import os

import keras
import numpy as np
from keras import ops

# Keras sub-layer -> (HF module path suffix, kind). `kind` selects the layout transform.
TARGETS = {
    "query": ("self_attn.q_proj", "qkv"),
    "key": ("self_attn.k_proj", "qkv"),
    "value": ("self_attn.v_proj", "qkv"),
    "attention_output": ("self_attn.o_proj", "out"),
    "ffw_gating": ("mlp.gate_proj", "ffn"),
    "ffw_gating_2": ("mlp.up_proj", "ffn"),
    "ffw_linear": ("mlp.down_proj", "ffn"),
}


def hf_shape(kernel_shape, kind):
    """(out, in) of the HF Linear weight for a Keras kernel shape."""
    if kind == "qkv":            # Keras [n, d, h]  <- HF [n*h, d]
        n, d, h = kernel_shape
        return n * h, d
    if kind == "out":            # Keras [n, h, d]  <- HF [d, n*h]
        n, h, d = kernel_shape
        return d, n * h
    i, o = kernel_shape          # Keras [in, out]  <- HF [out, in]
    return o, i


def hf_to_keras(delta, kernel_shape, kind):
    """Map an HF-layout [out, in] matrix into the Keras kernel layout (same maps as convert_gemma4.py)."""
    if kind == "qkv":
        n, d, h = kernel_shape
        return ops.transpose(ops.reshape(delta, (n, h, d)), (0, 2, 1))
    if kind == "out":
        n, h, d = kernel_shape
        return ops.transpose(ops.reshape(delta, (d, n, h)), (1, 2, 0))
    return ops.transpose(delta)


def _lora_kernel(self):
    base = self._kernel
    delta = ops.matmul(self.lora_B, self.lora_A) * self.lora_scale        # HF layout [out, in], float32
    return base + ops.cast(hf_to_keras(delta, tuple(base.shape), self.lora_kind), base.dtype)


def add_lora(backbone, rank=16, alpha=32, targets=tuple(TARGETS), seed=0):
    """Freeze the backbone and attach LoRA to the target layers of every text decoder block.

    Returns a list of (hf_module_name, layer) for export.
    """
    rng = np.random.default_rng(seed)
    backbone.trainable = True
    for layer in backbone._flatten_layers(include_self=False):
        layer.trainable = False
    patched = []
    for i in range(10_000):
        try:
            block = backbone.get_layer(f"decoder_block_{i}")
        except ValueError:
            break
        k_eq_v = bool(getattr(block.attention, "attention_k_eq_v", False))
        for sub in block._flatten_layers(include_self=False):
            if sub.name not in targets or not hasattr(sub, "_kernel"):
                continue
            hf_suffix, kind = TARGETS[sub.name]
            kshape = tuple(sub._kernel.shape)
            out_dim, in_dim = hf_shape(kshape, kind)
            sub._tracker.unlock()
            # PEFT default init: A ~ kaiming-uniform(a=sqrt(5)) => U(-1/sqrt(in), 1/sqrt(in)); B = 0.
            bound = 1.0 / math.sqrt(in_dim)
            sub.lora_A = sub.add_weight(name="lora_A", shape=(rank, in_dim), dtype="float32",
                                        initializer=keras.initializers.Constant(
                                            rng.uniform(-bound, bound, (rank, in_dim)).astype("float32")))
            sub.lora_B = sub.add_weight(name="lora_B", shape=(out_dim, rank), dtype="float32",
                                        initializer="zeros")
            sub._tracker.lock()
            sub.lora_scale = alpha / rank
            sub.lora_kind = kind
            # K=V full-attention layers: Keras computes V from key_dense, so this LoRA moves V too.
            # vLLM copies base k_proj into the V slot of qkv_proj, so export must duplicate it as v_proj.
            sub.lora_k_eq_v = k_eq_v and sub.name == "key"
            # Order matters: `layer.trainable = True` re-enables all its variables, so freeze the base after it.
            sub.trainable = True
            sub._kernel.trainable = False
            # Instance-level override of the `kernel` property (covers both layer calls and the FFN matmul).
            sub.__class__ = type(f"LoRA{type(sub).__name__}", (type(sub),), {"kernel": property(_lora_kernel)})
            patched.append((f"model.language_model.layers.{i}.{hf_suffix}", sub))
    return patched


def export_peft(patched, out_dir, rank, alpha, base_model="gemma-4-31b-it-qat-w4a16-ct"):
    """Write adapter_model.safetensors + adapter_config.json (PEFT LoRA, fan_in_fan_out=False)."""
    from safetensors.numpy import save_file
    os.makedirs(out_dir, exist_ok=True)
    tensors, modules = {}, set()
    for name, layer in patched:
        names = [name] + ([name.replace("self_attn.k_proj", "self_attn.v_proj")] if getattr(layer, "lora_k_eq_v", False) else [])
        for n in names:
            tensors[f"base_model.model.{n}.lora_A.weight"] = np.asarray(ops.convert_to_numpy(layer.lora_A), dtype=np.float32)
            tensors[f"base_model.model.{n}.lora_B.weight"] = np.asarray(ops.convert_to_numpy(layer.lora_B), dtype=np.float32)
            modules.add(n.rsplit(".", 1)[-1])
    save_file(tensors, os.path.join(out_dir, "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model, "r": rank,
           "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
           "inference_mode": True, "target_modules": sorted(modules), "modules_to_save": None}
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    return len(tensors)


def load_peft(patched, adapter_dir, rank, alpha):
    """Inverse of export_peft: copy an adapter it wrote back into the LoRA variables (e.g. start DPO from an RFT adapter).
    The duplicated v_proj of K=V layers is skipped: Keras keeps that LoRA on key only."""
    from safetensors.numpy import load_file
    with open(os.path.join(adapter_dir, "adapter_config.json")) as fh:
        cfg = json.load(fh)
    assert (cfg["r"], cfg["lora_alpha"]) == (rank, alpha), f"adapter r/alpha {cfg['r']}/{cfg['lora_alpha']} != {rank}/{alpha}"
    tensors = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    n = 0
    for name, layer in patched:
        for var, part in ((layer.lora_A, "lora_A"), (layer.lora_B, "lora_B")):
            t = tensors[f"base_model.model.{name}.{part}.weight"]
            assert tuple(t.shape) == tuple(var.shape), (name, part, t.shape, var.shape)
            var.assign(t.astype("float32"))
            n += 1
    return n
