<h1 align="center">Gemma 4 SWE Agent</h1>

<p align="center">
  <b>Eight weeks of building, training and measuring a software-engineering agent<br>
  for a fixed 4-bit Gemma 4 31B, under a budget of 28 tool calls and 8 minutes per task.</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-1e9bff?style=flat-square">
  <img alt="Google ADK" src="https://img.shields.io/badge/agent-Google%20ADK-1e9bff?style=flat-square">
  <img alt="vLLM" src="https://img.shields.io/badge/serving-vLLM%200.19.1-1e9bff?style=flat-square">
  <img alt="JAX / Keras" src="https://img.shields.io/badge/training-JAX%20%2F%20Keras%20on%20TPU%20v5e--8-ff2fa8?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-7f8db0?style=flat-square">
</p>

---

## TL;DR

This is our working repository from Kaggle's **Google – Gemma 4 Developer Agent** competition (Oct–Dec 2026). The task:
fix real bugs in unseen Python repositories with a fixed model, `gemma-4-31b-it-qat-w4a16-ct`, inside a strict sandbox
and time budget. We treated it as a research problem and built the whole loop ourselves:

- **About 30 agent designs**: prompts, budgets, and stdlib *skills* the agent calls as tools (BM25 + AST localization,
  line-number editing, a supervisor gate, a patch checker).
- **An evaluation pipeline that runs agents the way the scorer does**: paired multi-arm runs on Kaggle 4×L4 GPUs, with
  every model call recorded (5,000+ agent runs, more than 67,000 recorded calls).
- **A TPU training pipeline on the exact served int4 weights**: LoRA SFT, rejection-sampling fine-tuning, a teacher
  distillation converter, and a memory-light DPO trainer.
- **A body of measurements** on *why* a 4-bit 31B agent fails, and how much of what you see in a single run is noise.

The headline findings: **thinking is the one big lever; the agent finds the bug but hesitates to edit it; prompts
cannot fix behaviour deep into a run; tool-call arguments break in a contagious way; and almost every change we tried,
including seven trained adapters, stayed inside run-to-run noise.** The evidence is below.

---

## The challenge

| Constraint | Value |
|---|---|
| Model | `gemma-4-31b-it-qat-w4a16-ct`: Gemma 4 31B, dense, int4 weight-only (group 32); fixed, no other models |
| Serving | vLLM 0.19.1 on 4× NVIDIA L4, 32k context |
| Submission | A *declarative* Google ADK bundle: `agent.yaml`, prompts, sampling, budgets, optional stdlib skill scripts, optional LoRA adapter. No arbitrary code in the loop |
| Test set | About 120 tasks from **private** Python repositories, graded by hidden fail-to-pass / pass-to-pass tests |
| Budget | About 120 tasks run one after another in a single **12-hour** job; we used 28 tool calls and 8 minutes per task |

Every design choice below lives inside those walls: you cannot add a stronger model or run code outside the agent's
tools, and every extra token of thinking is time taken from the 12 hours.

---

## What we built

```mermaid
flowchart LR
    subgraph Design["Agent design"]
        B["ADK bundles<br/>prompts · budgets · skills"]
        G["compile_gate · skill_probe<br/>(run exactly as the scorer)"]
    end
    subgraph Eval["Evaluation on Kaggle 4×L4"]
        N["notebook generator<br/>paired arms · scorer vLLM settings"]
        R["call recorder<br/>messages · tools · reasoning · timing"]
        E["scorer-like task environments<br/>126/129 gold patches pass"]
    end
    subgraph Data["Task data"]
        S["synthetic bugs<br/>(AST mutations)"]
        W["SWE-rebench + FreshSWE<br/>conversions"]
        X["held-out exam repos"]
    end
    subgraph Train["Training on TPU v5e-8"]
        Q["exact int4 → bf16<br/>dequantization"]
        T["LoRA SFT · RFT · DPO<br/>layer-wise step"]
        C["teacher-trajectory<br/>converter"]
    end
    subgraph Analysis["Analysis"]
        A["stage anatomy · edit hazard · time audit<br/>difficulty bands · root-cause classifier"]
    end
    B --> G --> N
    S & W & X --> N
    N --> R --> A
    E --> N
    R --> T
    C --> T
    Q --> T --> B
    A -->|next design| B
```

**Agent bundles** (`submissions/`). Every version is a complete, compilable ADK bundle with an `ATTRIBUTION.md` where it
builds on public work:

| Skill | What it does |
|---|---|
| `locate` | Stdlib BM25 over AST-split definitions. 75.8% file@10 and 64.8% block@10 on 128 public tasks (forum baselines: grep 52%, the provided embedding search 9%) |
| `verify` | Compiles the change and runs the nearest tests, separating failures the patch introduced from ones that were already there |
| `edit-lines` | Edits by line number, so no quoted `old_string` has to survive the tool-call parser |
| `sh` + supervisor | Routes commands through a gate that puts "edit now" signals *above* the tool output, and refuses commands after call 16 while nothing has changed |
| `context` | One call returns a whole definition, the functions it calls, its call sites and the tests that use it |
| `check` | Deterministic patch review: what changed, other places that may need the same change, and the existing tests of the changed modules (45 s cap, read-only) |

**Evaluation** (`tools/`). `build_eval_notebook.py` generates Kaggle notebooks that serve the model with the scorer's
exact vLLM flags. They run several agent arms interleaved on the same tasks, with gold, null, real or rollout modes, and
record every call. Per-task scorer-like environments raised the share of practice tasks whose reference fix passes from
52/129 to 126/129. That changed what our local numbers meant.

**Training** (`tools/train/`, `tools/teacher/`). We trained on what the scorer *serves*: the int4 checkpoint dequantized
exactly, which differs from the published bf16 weights by 6.7%. Chunked attention and a layer-wise training step (two
small jitted programs reused across all 60 layers) fit 16k-token sequences on a TPU v5e-8: 7.6 s per step, 11.4 of
15.75 GB HBM. Adapters export in the PEFT layout the scorer's patched vLLM loads, including its key = value layers.

---

## The journey

| When (2026) | What we did | What we learned |
|---|---|---|
| **7–9 Oct** | Read the scorer harness end to end; built a compile gate and a skill probe that run bundles exactly as scored; wrote the `locate` skill; first paired runs on 4×L4 | Thinking stays on: a public 129-task sweep showed it roughly **doubles** solves (about 38% vs 18%). The provided code-graph tools only accept exact qualified names, skip async functions, and their embeddings are collapsed |
| **9–14 Oct** | Wrapper sprint: `verify`, line-number edits, a title-only "experiment mode", a supervisor gate (v2–v10); TPU LoRA pipeline; two rounds of self-trained adapters | Mechanical fixes worked (failed edit attempts fell from 47/90 to 3/40) but solves stayed within noise. Self-training on our own solved runs taught nothing new |
| **13 Oct** | Hesitation study over 485 recorded runs, plus a replay experiment at 83 moments of hesitation | The chance of making a first edit is flat at about **6% per call**. A line inside the tool output triples it |
| **16–22 Oct** | Teacher distillation: converted 1,000 open-weight teacher runs (Qwen3-Coder-480B, CC-BY-4.0) into our 28-call tool format, had Gemma write the reasoning for each step, trained three adapters | In a 300-run check, 92% replayed exactly (median 54 teacher calls → 8 of ours). The adapters fit the data but added no solves, and **any LoRA costs about 30% decode speed** in vLLM |
| **22–28 Oct** | Rebuilt evaluation around scorer-like environments; phase experiments X1–X3; behaviour by task difficulty; a medium-task benchmark; RFT1–3 and a DPO trainer on TPU | Solved and failed runs of the *same* task edit equally often; the solved ones read and search less and iterate more. **97% of wall time is generation.** No adapter beat the base agent |
| **28 Oct–1 Nov** | Time and tool audits, a safe-delete fix, a temperature test, a root-cause study over 5,263 runs, a literature review | Broken tool-call arguments **spread by copying** and are triggered by empty strings. Hard tasks fail mostly at the edit, not the search |
| **November** | Public-config audits, the deterministic `check` skill, final selection | Local wins did not carry to the leaderboard. A 1–3 task difference is invisible in one run of about 58 tasks |

---

## Findings

### 1. Almost nothing beat the noise

<p align="center"><img src="docs/figures/fig1_every_change_vs_noise.png" width="760" alt="Every change we tested against its paired control, with the gap between two runs of the same agent"></p>

*Every change we tested, as the change in solve rate against its paired control (percentage points, same tasks, same
session). **Rings:** the same agent run twice on the same tasks, which differed by 15 and 12 points. **Shaded band:**
±12 points, the smaller of those two gaps. **Blue:** prompt, tool and budget changes. **Pink:** trained LoRA adapters.
No change got past the gap between two runs of the same agent, and every adapter landed at or below zero.*

<details>
<summary>Rows of figure 1</summary>

| # | Change (vs paired control) | Tasks |
|---|---|---|
| 1 | `verify` skill v2 vs v1 | 38 |
| 2 | Recovery and short-issue rules | 38 |
| 3 | Contract-first prompt vs Budget-Fit prompt | 38 |
| 4 | Contract-first + `locate`/`verify` | 38 |
| 5 | Line-number edits only | 27 |
| 6 | Title-only experiment mode, held-out exam | 25 |
| 7 | Same, discriminating tasks | 27 |
| 8 | Not keeping earlier thoughts, exam | 25 |
| 9 | Same, discriminating tasks | 27 |
| 10 | Task-memory file + edit rules | 27 |
| 11 | Supervisor gate in tool outputs | 27 |
| 12 | Same, exam | 25 |
| 13 | Dropping the `verify` skill (98 tasks × 2) | 196 |
| 14 | A locator sub-agent | 50 |
| 15 | Thinking budget 1024 instead of 2048 | 50 |
| 16 | 60-line reads instead of 120 | 50 |
| 17 | One search after locating | 75 |
| 18 | Reproduce first | 75 |
| 19 | Thinking 1024 + 60-line reads | 75 |
| 20 | Row 19 again, on 101 fresh tasks | 101 |
| 21 | Rows 17 + 18 + 19 combined | 101 |
| 22 | `context` skill + self-checking edits | 38 |
| 23 | Same, hard tasks only | 26 |
| 24 | Temperature 1.0 instead of 0.2 | 44 |
| 25–26 | Self-trained adapters (rejection sampling), rounds 1–2 | 20, 25 |
| 27–29 | Teacher-distilled adapters A1–A3 | 98 |
| 30–32 | RFT1–3: Gemma's own fastest / most direct solved runs | 76 |
| 33 | DPO: solved vs failed runs of the same task | 76 |

</details>

The same holds at the leaderboard scale: across our 20 scored submissions, the public and private halves of the *same
run* correlated at only +0.17. **Measure the noise first**: run one unchanged agent two or three times before trusting
any comparison.

### 2. The agent finds the bug, then hesitates

<p align="center"><img src="docs/figures/fig3_hesitation.png" width="760" alt="Why hard tasks failed, and how a nudge in the tool output changed the next action"></p>

*(a) Why hard tasks failed, over 1,689 failed runs: **1** saw the place to fix and never edited it (41%); **2** never
found the right place (24%); **3** right place, wrong fix (24%); **4** incomplete or broken patch (12%). (b) Chance that
the next call is an edit, at 83 recorded moments of hesitation × 3 samples: **1** as recorded (3.6%); **2** with a
generic "edit now" line inside the tool output (12.0%); **3** with a line naming the region it kept re-reading (12.0%).*

- In 41 of 52 analysed runs the agent had read the exact region the reference fix changes by about its **4th** call.
- After call 5, the chance of a first edit stays at **5–7% per call** all the way to the budget. The harness's own
  "only N calls left" warnings did not move it.
- Runs that never edit solve **0%**. Runs that edit solve **40–55%**, whenever the edit comes.
- Rules written in the prompt fade deep into a run: a "notes file + edit now" prompt moved the first edit only from
  call 19 to 17. Hard constraints worked. Signals *inside tool outputs* tripled edits, and nudged edits hit the right
  file 28 times in 30.

### 3. Tool-call arguments break, and the breakage spreads

- `edit_file` lost its `old_string` argument in **40%** of calls (139 of 350). In all 191 malformed calls the
  `new_string` survived, and 122 of them contained quotes.
- With the gemma4 tool parser, a closing string delimiter sometimes comes out as a backtick and swallows the next
  argument. Skill calls then arrive without `skill_name`: 19–28% of them in the gated design.
- Once one broken call is in the history, the next skill call breaks **64%** of the time: the model copies the
  broken shape.
- The main trigger was **empty-string arguments**: 26 of 31 deletions written as an empty `text` arrived garbled,
  against 16 of 192 with text. A `delete: true` flag removed it.

### 4. Time, not tokens, is the budget

<p align="center"><img src="docs/figures/fig2_where_the_time_goes.png" width="760" alt="Where the base agent's model time went"></p>

*Where the base agent's model time went (76 runs on 38 medium tasks), left to right: reading 24.9%, running scripts
20.4%, searching 16.2% (all before the first edit), other 0.6%; applied edits 9.9%; **refused edits 1.1%**; after the
edit, reading and searching 5.7%, tests 2.7%, compile and diff 1.2%, other 0.2%; submitting 2.6%; **replies without a
tool call, mostly the harness's mid-run summaries, 12.4%**; **tool calls with broken arguments 2.2%**. Pink = time that
did no work.*

- Generation is **96–97% of wall time**. Tools are about 3%.
- The harness summarizes the conversation once the prompt passes 14,336 tokens: about 1.2 summaries per run, about
  34 s each, **10.5%** of model time. Smaller reads and thinking budgets barely changed that.
- Turning on LoRA in vLLM slows decoding by **about 30%** at any rank (104 tok/s → 73–81), on every request. An adapter
  has to save that much time before its accuracy counts.

### 5. Learning from its own runs did not transfer

Seven adapters, all trained on the served int4 weights and all compared in paired runs: two rounds of self-training,
three teacher-distilled adapters (A1–A3), three rejection-sampling adapters (RFT1–3) and one DPO adapter. **None beat
the base agent** (for example 31–33 vs 36 solves of 76 on held-out medium tasks). Training loss fell and preferences
fit, but solves did not follow. This matches published results for self-improvement on weak bases (SWE-Gym), and the
serving cost above made it harder still.

### 6. Thinking is the one lever that clearly mattered

A public 129-task sweep by Ayush Thakur found that turning thinking off cut solves from about 38% to 18%, and hiding
earlier thoughts cut them to 27%. Our own paired test agreed: not keeping earlier thoughts lost the held-out exam (4 vs
7). Thinking budgets from about 1k to 4k tokens performed about the same in our tests.

---

## Engineering highlights

- **Scorer-faithful evaluation.** A compile gate and a skill probe that go through ADK's real code paths, plus a
  notebook generator for paired multi-arm runs with the scorer's vLLM flags. The recorder stores every message, tool
  call, reasoning trace and timing, so every later analysis was free.
- **Exact training target.** The served int4 checkpoint is dequantized exactly (no reliance on the published bf16
  weights). Chunked attention and a layer-wise step make full-length training fit on a TPU v5e-8, and the PEFT export
  is verified to load in the scorer's patched vLLM.
- **DPO without a second model in memory.** Each side's backward pass runs separately and the LoRA gradients are
  combined by the chain rule. This matches `jax.grad` of the joint loss to 3e-5 relative error, with an NLL anchor.
- **Teacher trajectories that fit the budget.** Open-weight teacher runs are replayed on the real files and converted
  into our tool format with the real outputs: 92% replay exactly, and 54 teacher calls become 8.
- **Task data with held-out repositories.** A synthetic bug generator (AST mutations), a SWE-rebench conversion (222
  verified tasks across 145 repos), a FreshSWE integration (227 of 229 reference fixes pass), and an exam set from
  repositories never used in training.
- **Behaviour analytics.** Stage anatomy, edit hazard, phase timing, a compaction audit, read anatomy, difficulty bands,
  and a root-cause classifier with unit tests.

---

## Repository map

| Path | What |
|---|---|
| `submissions/` | About 30 agent bundles (v0–v15, the X-series, contract-first derivatives), each a complete ADK bundle |
| `wrapper/skills/check/` | The deterministic patch-check skill |
| `tools/build_eval_notebook.py` | Kaggle 4×L4 evaluation and rollout notebooks: paired arms, gold/null/real/rollout modes, call recording |
| `tools/build_tpu_eval_notebook.py` | The same evaluation served by vLLM-TPU with a merged adapter |
| `tools/compile_gate.py`, `tools/skill_probe.py` | Compile a bundle and run a skill exactly as the scorer does, on CPU |
| `tools/train/` | TPU training: notebook builder, int4 loading, LoRA in PEFT layout, SFT rendering, RFT selection, DPO, and their tests |
| `tools/teacher/` | Teacher-trajectory converter and the reasoning-writing notebooks |
| `tools/synth/`, `tools/fresh_split.py`, `tools/lblike_split.py` | Task generation and splits |
| `tools/replay/` | Replaying recorded hesitation points with nudges |
| `tools/research_loop/` | Root-cause normalizer, classifier and cuts |
| `tools/*.py` (analysis) | `analyze_stages`, `phase_metrics`, `activity_time`, `compaction_audit`, `read_anatomy`, `difficulty_bands`, `behaviour_patterns`, `edit_path_audit`, `medal_odds`, `vs_cf` |
| `research/` | Write-ups (root-cause analysis, literature review, wrapper architecture, hard/medium benchmark), task splits, run summaries |
| `analysis/` | Strategy notes written during the competition |
| `ARCHITECTURE.md` | The full design and runbook as it evolved |
| `docs/figures/` | The figures above and the script that draws them |

## Running it

CPU checks (no GPU needed). `compile_gate.py` and `skill_probe.py` need the competition's harness wheels
(`adk_submission`, `swegemma`) installed; the training tests need `keras-hub` and JAX, which run on CPU.

```bash
python tools/compile_gate.py submissions/v8-vague                                  # compile a bundle as the scorer does
python tools/skill_probe.py submissions/v8-vague <repo_dir> verify scripts/verify.py '{}'   # run a skill through ADK

OPENBLAS_NUM_THREADS=1 python tools/train/test_lora_tiny.py      # LoRA layout, PEFT export, vLLM names, K=V v_proj
OPENBLAS_NUM_THREADS=1 python tools/train/test_chunked_attn.py   # chunked attention == KerasHub attention
OPENBLAS_NUM_THREADS=1 python tools/train/test_layerwise.py      # layer-wise step == monolithic jit
OPENBLAS_NUM_THREADS=1 python tools/train/test_int4_load.py      # exact dequantization of the served checkpoint
OPENBLAS_NUM_THREADS=1 python tools/train/test_dpo.py            # chain-rule DPO gradients == jax.grad
python docs/figures/draw_figures.py                              # redraw the README figures
```

The GPU and TPU parts run as Kaggle notebooks generated by `tools/build_eval_notebook.py` and
`tools/train/build_tpu_notebook.py`. They need the competition's harness wheels and model, which are not in this repo.

## Lessons we would carry to the next agent project

1. **Measure the noise before anything else.** Run one unchanged agent several times on the same tasks. If the spread
   is as large as the effects you hope for, more variants will not tell you anything.
2. **Replace, don't add.** Every extra rule or phase we bolted on either did nothing or hurt on hard tasks.
3. **Constraints beat instructions.** Behaviour changed when a tool's output or its interface changed, not when the
   prompt asked.
4. **Check serving costs before training.** A 30% decode tax can erase an adapter's gain before accuracy is measured.
5. **Record everything.** Full call traces turned every new question into an analysis instead of a new GPU run.

## What is not here

- **Competition data and harness code:** they stay on Kaggle under the competition rules.
- **Model and tokenizer files:** Gemma 4 is distributed by Google under its own terms.
- **Other people's notebooks and forum posts.**
- **Raw call recordings, large generated task files and our day-by-day lab notebook.**

## Credits

- **Contract-first prompt:** Hanh Tran (honghanhhh), Apache-2.0. **Budget-Fit configuration:** Wilmer E. Henao
  (verracodeguacas), Apache-2.0. Bundles derived from them carry an `ATTRIBUTION.md`.
- **Teacher trajectories and tasks:** `nebius/SWE-rebench-openhands-trajectories` and `nebius/SWE-rebench`, CC-BY-4.0.
  Used for training data; not redistributed here.
- **FreshSWE-Py** (moshegolderson) for post-release evaluation tasks.
- **Google DeepMind and Kaggle** for the competition, the harness and the model.
- Our Kaggle teammates, for GPU time and runs.

**How this was built:** much of the code and analysis was written with an AI coding assistant (Claude Code), then run,
checked and decided on by us.

## License

Our code is released under the [Apache License 2.0](LICENSE). Third-party material keeps its own license, as noted in
each bundle's `ATTRIBUTION.md`.
