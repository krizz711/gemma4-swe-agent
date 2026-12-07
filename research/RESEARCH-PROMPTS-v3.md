# Research prompts, round 3 (8 Oct 2026)

Paste the shared context first, then one prompt. Ask for primary sources (GitHub issues/PRs, official docs, papers, Kaggle notebooks with run logs) with concrete numbers, and for unsupported claims to be marked "unverified".

## Shared context (paste before each prompt)

> I am fine-tuning a LoRA adapter for **Gemma 4 31B instruction-tuned** for a coding-agent competition.
>
> **Serving (fixed by the competition).**
> - The served model is `gemma-4-31b-it-qat-w4a16-ct` (int4 group-32 compressed-tensors) on **vLLM 0.19.1**, 4× NVIDIA L4.
> - Settings: `enable_lora=True`, `max_loras=8`, `max_lora_rank=128`, max context 32,768, gemma4 tool and reasoning parsers.
> - Architecture: `Gemma4ForConditionalGeneration`, dense, 60 text layers, hidden 5376, MLP 21504.
> - Attention: sliding window 1024; every 6th layer is full attention with head_dim 512, 4 KV heads and **no v_proj** (K=V).
> - Text weights are named `model.language_model.layers.N.self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`. There is a vision tower but no audio.
>
> **Training.**
> - Kaggle **TPU v5e-8** (8 chips × 16 GB HBM), Keras 3.15 + **keras-hub 0.32.0** (`Gemma4Backbone`), JAX backend.
> - Base: the `gemma-4-31b-it-qat-q4_0-unquantized` bf16 weights (62.5 GB), sharded 8 ways, decoder-block remat.
> - Examples are multi-turn agent trajectories of **8k–16k tokens**, with loss on about 35% of tokens.
> - The adapter is exported to HF PEFT safetensors (`base_model.model.model.language_model.layers.N...lora_A/B.weight`, r=16).
> - Fallback hardware: Kaggle 4× L4 (24 GB each) with PyTorch.

## 1. Long-sequence LoRA on TPU v5e-8 for a 27–31B model (most urgent)

What sequence lengths have people actually reached when LoRA-fine-tuning **Gemma 2/3/4 27B–31B (or other ~30B dense models)** on a **TPU v5e-8** or v3-8, with Keras/KerasHub, JAX, MaxText or Flax?

I want:
- the memory techniques that made 8k–16k tokens fit in 16 GB per chip: remat/gradient-checkpointing policies, sequence or context parallelism, fp8 or int8 frozen weights, host offload, splash/flash attention on TPU;
- measured step times and MFU;
- the exact Keras distribution `LayoutMap`s or MaxText configs used;
- known Keras 3 / keras-hub Gemma4 + JAX sharding bugs.

Prefer runnable notebooks and logs over blog claims.

## 2. vLLM LoRA serving for Gemma 4 (needed before the adapter can count)

How does **vLLM (0.19–0.21)** load PEFT LoRA adapters for **Gemma 4** (`Gemma4ForConditionalGeneration`)?

- Which module names and prefixes must `adapter_model.safetensors` use (`base_model.model.model.language_model.layers...` vs `language_model.model.layers...`)? Is there an `hf_to_vllm_mapper` or `packed_modules_mapping`, and how does it treat q/k/v and gate/up?
- Which target modules are supported: is LoRA on `o_proj` and on the MLP supported, and what happens on the K=V full-attention layers that have no `v_proj`?
- Does LoRA work with a **compressed-tensors int4 (w4a16)** base in vLLM 0.19, and with tensor parallel 4?
- What does enabling LoRA cost in KV-cache memory (one report says the cache shrinks to about 0.76×)?

Quote the vLLM source or the issue/PR numbers.

## 3. Hyper-parameters for small-data agent SFT on a ~30B model

For LoRA/full SFT on **200–800 multi-turn coding-agent trajectories** (SWE-Gym, SWE-smith, R2E-Gym, Nebius SWE-rebench, SWE-Dev, Kimi-Dev, SkyRL warm-starts or similar) on **27–32B** models:
- what learning rates, epochs, LoRA ranks, alphas and target modules were used;
- packing or no packing;
- how many tokens per example;
- whether thoughts were kept;
- what overfitting looked like (pass@1 vs epochs);
- how much a resolved-only filter plus a per-task cap of about 2 trajectories mattered.

I want a table of (paper, base model, #trajectories, method, lr, epochs, rank, result before → after) from primary sources.
