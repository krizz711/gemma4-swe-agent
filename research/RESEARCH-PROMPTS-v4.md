# Research prompts, round 4 (9 Oct 2026)

Paste the shared context first, then one prompt. Ask for primary sources (GitHub issues/PRs with numbers, official docs, papers, notebooks with logs) and for every unsupported claim to be marked "unverified".

## Shared context (paste before each prompt)

> I'm competing in Kaggle's "Google – Gemma 4 Developer Agent" competition.
>
> **The model is fixed:** `gemma-4-31b-it-qat-w4a16-ct`.
> - Gemma 4 31B instruction-tuned, dense, with int4 weight-only group-32 compressed-tensors quantization.
> - Served by vLLM 0.19.1 on 4× NVIDIA L4 (tensor parallel 4), 32k context.
> - Thinking mode is on, with the `gemma4` tool-call and reasoning parsers. An optional LoRA adapter is allowed (rank ≤ 128).
>
> **What I control:**
> - A declarative Google ADK agent: agent.yaml, prompts, and Python "skill" scripts that run inside the task sandbox. There are no custom Python callbacks and no server changes.
> - Sampling parameters: temperature, top_p, top_k, presence/frequency penalty, stop.
> - The LoRA.
>
> **Each task:**
> - The agent gets a Python repo snapshot and an issue.
> - Tools: about nine built-in ones (read_file, edit_file with old_string/new_string, write_file, run_command, search, submit_patch…) plus our skills.
> - Budget: 28 tool calls and 6 minutes per task (about 9 s per model call with thinking).
> - Scoring is SWE-bench style: hidden FAIL_TO_PASS tests on about 120 tasks from private repos.
>
> **Where we stand:** our agent resolves 19/38 (50%) of a local SWE-bench-style dev set. The public leaderboard top is about 24%.

## 1. Gemma 4 tool-call strings: the `<|"|>` delimiter and quote fidelity (most urgent)

Background:
- Gemma 4's native call syntax is `<|tool_call>call:edit_file{old_string:<|"|>…<|"|>,new_string:<|"|>…<|"|>}<tool_call|>`.
- `<|"|>` is a special token, and there is **no escape mechanism**. vLLM's parser reads a string value up to the next `<|"|>`, and keys run up to the first `:`.
- **The failure:**
  - In quote-heavy code (triple-quoted docstrings, regexes, f-strings), our model sometimes emits `<|"|>` where it meant a literal `"`.
  - The value then ends early, and the rest of it is parsed as bogus keys. `old_string` goes missing, and the tool returns "mandatory input parameters are not present".
- **How often:** this hits 4–9 of 38 tasks per run, up to 87 failed calls in one run.
- **Why it's costly:** failed calls don't count toward the call cap, and the mangled call stays in the history and gets copied, so the agent loops until the time cap.
- We don't know whether this is inherent to Gemma 4 or caused by the int4 quantization.

Questions:
1. Is this documented anywhere? Check Google's Gemma 4 function-calling docs and model card, Hugging Face chat-template discussions, and issues in vLLM, llama.cpp, Ollama, SGLang, LM Studio and Unsloth. Give exact issue/PR numbers.
2. Does it occur with bf16 Gemma 4, or only with quantized versions? Are there any measurements of tool-call argument fidelity against quantization (QAT int4, GPTQ/AWQ, GGUF Q4)?
3. What fixes have people shipped (template changes, parser recovery heuristics, prompt conventions, constrained decoding, fine-tuning)? Which ones are possible for us, given we can change only the prompt, skill scripts, sampling parameters and a LoRA, and not the server, template or parser?
4. Which edit-tool designs are robust to this? For example:
   - line-range edits;
   - anchors chosen to avoid quotes;
   - a unified-diff/patch skill with fuzzy matching;
   - replacing a whole function by name via `ast`;
   - a quote placeholder decoded by the skill.

   What is the evidence on which edit formats weak or quantized models handle best? Examples: Aider's edit-format benchmarks, SWE-agent/OpenHands str_replace failure rates, diff-format studies. I want numbers.

Deliverable:
- a table of (source, model/quantization, symptom, fix, measured effect);
- a ranked list of fixes we can apply with prompt, skills or LoRA only.

## 2. What works best for Gemma 4 and other ~30B open models as SWE agents

1. What SWE-bench Verified/Lite (or similar) results have been reported for these models?
   - **Models:** Gemma 4 31B, plus comparable open models: Gemma 3 27B, Qwen3-32B, Qwen2.5-Coder-32B, Devstral Small, GLM-4 32B, and others.
   - **Scaffolds:** mini-swe-agent (bash only), SWE-agent, OpenHands, Agentless, Moatless, Google ADK.
   - **Settings:** thinking on/off, quantized vs bf16, and the step/time budget used.
2. At this model size, which design choices made the biggest measured difference?
   - bash-only vs tool-rich;
   - a fixed localization pipeline (Agentless-style) vs free exploration;
   - writing a reproduction script first;
   - self-verification by running tests;
   - number of steps;
   - prompt style;
   - temperature.
3. Gemma 4 specifically:
   - What is Google's official guidance for agentic and function-calling use (system-prompt format, thinking combined with tools, recommended sampling)?
   - What failure modes are known: loops, premature submit, overlong thinking, ignored tool results?
4. Under a tight budget (28 calls / 6 minutes), what does the evidence say about trading exploration for earlier editing and testing?

Deliverable:
- a table of (model, quantization, scaffold, budget, benchmark, score, source);
- the top 5 transferable design choices, each with its evidence.

## 3. (Only if TPU run 2 shows slow compile/load) JAX/KerasHub efficiency on Kaggle TPU v5e-8

Background:
- We LoRA-train the 31B model on Kaggle TPU v5e-8 (8 × 16 GB), using Keras 3 + keras-hub 0.32 `Gemma4Backbone` on JAX.
- The model is sharded 8 ways, with per-decoder-block remat and chunked attention. Sequences are 8k–16k tokens.
- **Measured costs:**
  - loading 62.5 GB of bf16 safetensors from a Kaggle model mount through KerasHub's HF converter takes **34 minutes**;
  - XLA compiles a jitted 4k forward in **about 12 minutes** (60 unrolled decoder blocks).
- Quota is 20 TPU-hours per week.

Questions:
1. Does a **persistent JAX compilation cache** survive across Kaggle sessions? For example, write it to /kaggle/working and re-attach that output as an input. Does it work on TPU v5e with current JAX, and are the cache keys stable across sessions?
2. Can Keras 3 / KerasHub run the decoder stack as a **scan over layers** to cut compile time? Is there an existing Gemma implementation that does it (MaxText, Tunix, Flax NNX)?
3. How can loading be made faster? Options: convert once to a sharded Orbax/Keras checkpoint and reload, parallel safetensors reads, and measured local-disk vs model-mount throughput on Kaggle TPU VMs.
4. What step time and MFU should we expect for LoRA on a 31B dense model at 8k–16k tokens on v5e-8 with remat? Would int8 frozen base weights (AQT/Qwix) help?

Prefer runnable notebooks and logs over blog claims.
