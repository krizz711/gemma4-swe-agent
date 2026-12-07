# Research prompts, round 2 (8 Oct 2026)

Paste the **shared context** first, then one numbered prompt. Ask for primary sources (paper, repo, model card, official docs) with the numbers, and for every claim that has no source to be marked "unverified".

## Shared context (paste before every prompt)

> I am competing in a Kaggle competition to build a coding agent that fixes real issues in private Python repositories.
>
> **Model and serving.**
> - The model is fixed: `gemma-4-31b-it-qat-w4a16-ct` (Gemma 4 31B instruction-tuned, quantization-aware-trained int4 weights in compressed-tensors format).
> - It is served by vLLM 0.19.1 on 4× NVIDIA L4 (tensor parallel 4, max context 32,768 tokens, thinking enabled, gemma4 tool-call and reasoning parsers).
> - Decode speed is about 35 tokens/s, about 8.7 s per model call.
>
> **Agent format and budget.**
> - The agent is declarative Google ADK: YAML, prompts, and "skills" that are stdlib Python scripts run inside the task sandbox.
> - Tools: run_command, read_file, edit_file, write_file, get_status, submit_patch, run_skill_script.
> - No custom callbacks, no network in the sandbox. An optional PEFT LoRA adapter (.safetensors) may be shipped.
> - Scoring: ~120 hidden tasks run sequentially within 12 hours (≈5.5 minutes per task including setup). The score is the fraction whose hidden tests pass.
>
> **Compute and rules.**
> - My compute is free tiers only: Kaggle 4×L4 about 15 wall-hours per week, Kaggle TPU v5e-8 20 hours per week, and a laptop without a usable GPU.
> - Distilling from proprietary models (Claude, OpenAI) is not allowed; open-weight teachers are.
>
> **Where we are.** Our agent resolves about 42% of a 38-task local set. The main failure modes are wandering (40% of tasks use all 28 tool calls; almost none of those succeed) and submitting a wrong fix without running tests.

## Priority A: decides whether we can win

**1. LoRA training on the exact served checkpoint.**
How do I train a LoRA adapter that vLLM 0.19 will load on top of `gemma-4-31b-it-qat-w4a16-ct` (compressed-tensors, int4 weights)? Cover:
- (a) Training against the bf16 base vs the dequantized QAT weights, and what mismatch that causes at serving time.
- (b) QLoRA memory math for 31B with 16k–24k-token sequences on 4×L4 (24 GB each), and on a TPU v5e-8 via KerasHub/JAX, including converting a Keras/JAX LoRA to PEFT safetensors.
- (c) Correct target module names for the Gemma 4 architecture (attention + MLP, sliding-window layers, logit soft-capping).
- (d) Known failures loading LoRA on quantized checkpoints in vLLM.
- (e) How much KV cache a LoRA costs in vLLM, and rank vs memory.

I want working recipes, repos and issue threads, not general LoRA theory.

**2. Self-distillation / rejection-sampling fine-tuning for an agent that already solves ~40%.**
What gains do RFT, STaR or ReST-style rounds give when the base model already resolves 30–50% (not 5–10%)? Cover:
- How many successful trajectories are needed.
- Whether training on short successful runs reduces turn count and wandering.
- Reported failures, for example SWE-Gym, where adding on-policy successes dropped SWE-bench Lite from 15.3% to 8.7%: why that happened and how to avoid it.
- Mixing in failed-but-well-localized runs with loss masking.
- How many iteration rounds are worthwhile.

Give numbers per paper.

**3. Small-scale synthetic bug tasks that transfer to real issues.**
Compare SWE-smith, SWE-Synth, R2E-Gym, BugPilot, SWE-Flow and similar on which bug-generation methods (AST mutation, LLM rewrite, PR reversal, coverage-guided masking) produce training tasks whose trajectories transfer best to real GitHub issues. Cover:
- How to write the issue text without leaking the failing test.
- How to avoid trivial bugs.
- The minimum number of repositories and tasks for transfer.

Constraint: I can only use pure-Python libraries whose tests run with pytest offline.

**4. Making a coding agent converge instead of wandering.**
What is the evidence (with numbers) for these methods reducing exploration loops in open models on SWE-bench-like tasks: explicit plans, "commit to an edit by step N" policies, step-budget awareness, localize-then-edit pipelines, reflection after failures, and training on short trajectories? Which work through prompting alone, and which need fine-tuning?

## Priority B: removes specific failure modes

**5. Gemma 4 chat template and vLLM gemma4 parsers, at token level.**
I need the exact Gemma 4 serialization of:
- tool declarations;
- assistant tool calls;
- tool responses;
- the thinking channel (markers, `enable_thinking`, `thinking_token_budget`).

Also: whether previous turns' thoughts are re-rendered into the prompt; how vLLM's `gemma4` tool and reasoning parsers parse them; known bugs; and how to build SFT samples with assistant-only loss masks that match this template exactly.

**6. Degenerate repetition in tool calling.**
A 4-bit 31B model sometimes emits one response containing dozens of identical tool calls, or repeats the same command for many turns. Cover:
- What causes this in quantized models and with thinking.
- Which sampling settings reduce it (temperature, top_k, min_p, repetition, presence or frequency penalty), with evidence.
- Whether those parameters can be passed through Google ADK `generate_content_config` → LiteLLM → vLLM.

**7. Under-specified issues.**
About 14% of tasks give only a title and a GitHub URL, with no body and no network. How do strong agents infer intent? Options include reading the code around the title's identifiers, docstrings, changelog and docs, existing tests, and the model's prior knowledge of the library. Is there evidence on what works?

**8. Choosing and interpreting existing tests during repair.**
How do agents pick which existing tests to run after an edit (regression test selection, predicting fail-to-pass tests), and how should an agent treat failures in tests that assert the old behaviour the issue changes? I want techniques usable in a stdlib-only script.

## Priority C: efficiency and the paper

**9. Time-optimal behaviour under a hard global budget.**
With a hard budget (≈5.5 min and about 28 tool calls per task, 85% of time spent decoding), cover:
- What is known about budget-aware reasoning (thinking budget vs accuracy curves for tool agents, adaptive thinking, early exit, budget-aware prompting)?
- Which methods cut tokens without cutting accuracy?

**10. Paper-track positioning.**
Survey prior work on issue localization for SWE agents: lexical/BM25, AST-based, code-graph and embedding retrieval. Include Agentless, LocAgent, CoSIL, OrcaLoca, CodeRAG, SWE-agent's ACI, Moatless and others. Report their measured localization and resolve numbers, and where results disagree.

I plan a short paper: "Lexical + AST localization vs provided code graphs and embeddings for a 4-bit 31B agent, with a gold-patch audit of task gradability and a runtime model." What is novel enough, what reviewers will ask, and what baselines must be included?

## Not needed from outside research

These I do directly from Kaggle's API:
- competitor approaches from public notebooks and the forum;
- the leaderboard;
- the harness source code.
