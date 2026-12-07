"""The TPU examiner's checkpoint conversion (build_tpu_eval_notebook.TPU_SERVE's CONVERT script) on a tiny fake checkpoint.

Checks: (1) int4 dequantization equals the TPU trainer's INT4-cell numpy reference (build_tpu_notebook.INT4.dequant_int4)
exactly; (2) a LoRA adapter in our export_peft layout is merged as W + alpha/r * B @ A; (3) the duplicated v_proj LoRA of a
K=V layer (no v_proj weight in the checkpoint) is left unmerged without error, any other leftover fails; (4) quantization
side tensors are dropped and plain tensors are copied.
Run: python tools/test_tpu_convert.py   (needs torch + safetensors)
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "train"))
import build_tpu_eval_notebook as T  # noqa: E402
import build_tpu_notebook as B  # noqa: E402

ref = {"np": np}
exec(B.INT4.split("from keras_hub")[0] + "\n" + B.INT4[B.INT4.index("def dequant_int4"):B.INT4.index("def _get_tensor")], ref)
CONVERT = re.search(r'CONVERT = r"""(.*?)"""', T.TPU_SERVE, re.S).group(1)

rng = np.random.default_rng(0)
work = Path(tempfile.mkdtemp(prefix="tpu_convert_"))
src, dst, adp = work / "src", work / "dst", work / "adapter"
for d in (src, adp):
    d.mkdir()
out, inp, r = 16, 64, 4
tensors, plain = {}, {}
for name in ("model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.self_attn.k_proj",
             "model.language_model.layers.0.mlp.down_proj"):
    q = rng.integers(0, 16, (out, inp), dtype=np.uint32)                 # stored +8
    packed = np.zeros((out, inp // 8), np.uint32)
    for i in range(8):
        packed |= q[:, i::8] << (4 * i)
    tensors[name + ".weight_packed"] = torch.from_numpy(packed.view(np.int32).copy())
    tensors[name + ".weight_scale"] = torch.from_numpy(rng.uniform(0.01, 0.1, (out, inp // 32)).astype(np.float32)).to(torch.bfloat16)
    tensors[name + ".weight_shape"] = torch.tensor([out, inp], dtype=torch.int32)
plain["model.language_model.layers.0.input_layernorm.weight"] = torch.randn(inp).to(torch.bfloat16)
save_file({**tensors, **plain}, str(src / "model.safetensors"))
A = {n: torch.randn(r, inp) * 0.1 for n in ("q_proj", "k_proj", "v_proj")}
Bm = {n: torch.randn(out, r) * 0.1 for n in A}
pre = "base_model.model.model.language_model.layers.0.self_attn."
save_file({**{f"{pre}{n}.lora_A.weight": A[n] for n in A}, **{f"{pre}{n}.lora_B.weight": Bm[n] for n in Bm}},
          str(adp / "adapter_model.safetensors"))
json.dump({"r": r, "lora_alpha": 2 * r}, open(adp / "adapter_config.json", "w"))

res = subprocess.run([sys.executable, "-c", CONVERT, str(src), str(dst), str(adp)], capture_output=True, text=True)
print(res.stdout.strip(), res.stderr.strip()[-800:])
assert res.returncode == 0
got = {}
for f in dst.glob("*.safetensors"):
    got.update(load_file(str(f)))
ok = True
for name in ("model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.self_attn.k_proj",
             "model.language_model.layers.0.mlp.down_proj"):
    w_ref = torch.from_numpy(ref["dequant_int4"](tensors[name + ".weight_packed"].numpy(),
                                                 tensors[name + ".weight_scale"].float().numpy(), [out, inp]))
    short = name.rsplit(".", 1)[-1]
    if short in A:
        w_ref = w_ref + 2.0 * (Bm[short] @ A[short])
    diff = float((got[name + ".weight"].float() - w_ref.to(torch.bfloat16).float()).abs().max())
    print(f"{short:9s} max |converted - reference| = {diff:.2e} (both rounded to bf16)")
    ok &= diff == 0.0
ok &= not any(k.endswith((".weight_packed", ".weight_scale", ".weight_shape")) for k in got)
ok &= torch.equal(got["model.language_model.layers.0.input_layernorm.weight"], plain["model.language_model.layers.0.input_layernorm.weight"])
ok &= json.load(open(dst / "model.safetensors.index.json"))["weight_map"].keys() == got.keys()
print("CONVERT OK" if ok else "CONVERT MISMATCH")
