# Gemma 4 Developer Agent: research brief

Written 7 Oct 2026. Sources: all 134 forum threads (`research/forum_dump_2026-10-07.md`), the competition pages, `HARNESS_README.md`, and the 12 most-voted or best-scoring public notebooks (`research/notebooks/`).

## 1. The competition in one page

| Item | Fact |
|---|---|
| Prize | $65k (37k / 18k / 10k). There is also a separate paper track with a $35k pool; its deadline is **12 Nov**. |
| Deadlines | Entry and team merge **25 Nov**. Final submission **2 Dec 2026** (23:59 UTC). |
| Submissions | 1 per day; you pick 2 at the end. Teams can have up to 5 people. |
| What you submit | A `submission.zip` holding a declarative Google ADK agent: `agent.yaml`, prompts, sub-agent YAMLs, `eval_config.yaml`, optional **skills** (`.py` scripts that run inside the sandbox) and optional **LoRA adapters**. No Python runs on the host. 3 GiB limit. |
| Model | Fixed: `gemma-4-31b-it-qat-w4a16-ct`, served by a patched vLLM 0.19.1 on 4×L4 (TP4), **32,768-token context**, `gpu_memory_utilization 0.80`. |
| Task | SWE-bench style. Each task is an issue in a Python repo; the agent writes a patch, which passes or fails the hidden tests. |
| Test set | About 120 tasks from **private repos**: about 58 on the public LB and about 60 on the private LB. All are scored in **one sequential 12-hour run**. The 12 hours include sandbox setup but not validation (about 2 h). Going over 12 h currently **errors the whole submission**. |
| Train set | 129 tasks from fastapi, rich, requests and httpx, with reference patches and tests. |
| Tools | `run_command`, `read_file` (150 lines / 10k chars), `edit_file`, `write_file`, `submit_patch` (free), `get_status` (free), and 3 graph tools. |
| Per-task knobs | `eval_config.yaml`: `max_time_minutes`, `max_tool_calls`, `max_turns`, `timeout_seconds`. These are the only keys read. |

## 2. Leaderboard on 7 Oct (1,935 teams)

- #1 Yurnero (Grandmaster): **0.24**, i.e. 14 of 58 tasks.
- Next: three teams at 0.18, then a **wall of about 15 teams at 0.17** (10 of 58).
- Best public notebooks score 0.12–0.13. The official sample scores 0.01 or errors.
- **Noise:** one byte-identical zip scored 0.12, 0.10 and 0.06 on different days, so the LB moves about ±2–3 tasks between identical runs. Several people report that local CV and LB **do not correlate**. Do not chase single LB numbers.

## 3. What the community has measured

### Works
- **Thinking on, with thoughts kept.** This is the biggest single lever. In Ayush Thakur's 129-task sweep, turning thinking off cut the resolve rate from about 38% to 18%, and hiding thought summaries cut it to 27%. Use `include_thoughts: true` with `thinking_budget` 2048–4096. `include_thoughts: false` turns thinking off completely.
- **Temperature 0.4–1.0** is slightly better than 0.2 (51 vs 48 of 129 tasks), within noise.
- **Budget fit.** `max_output_tokens: 8192`, because vLLM rejects any request where prompt + max output exceeds 32,768 tokens, and that rejection **throws away the patch**. Also `timeout_seconds ≥ 240`, because the same value caps the *grading* pytest run, and a short one fails correct patches.
- **"Edit by the 12th call" rule.** Runs with no source edit by call 12 fail 87% of the time (verracodeguacas). That notebook's 8 min / 28 calls config scored and finished inside 12 h.
- **`git grep` over graph tools** for finding code.

### Does not work
- **Graph tools.** They match only exact fully-qualified ids. They contain no `async def` functions, no `self.method()` edges, and only `calls` edges. The embeddings are collapsed (random pairs average about 0.8 cosine). Plain grep found the gold file in 67 tasks against 35 for the embeddings. TF-IDF over function definitions puts a changed function in the top 10 for **52%** of tasks, against **9%** for the embeddings (Akhil Chinta's audit). One `search_similar_code` call on a big class can overflow the context and kill the task.
- **Analyzer sub-agent.** +1 task, which is noise, and it costs runtime.
- **Prompt rules against loops.** The model ignores them once it starts looping; one run repeated the same command 69 times. **Capping tool calls** limits the damage better than any wording tried.

### Harness failure modes that score 0 even after a correct edit
1. Context overflow (`ContextWindowExceededError`) discards the patch.
2. Calling an **undeclared tool** ends the task. The harness prompt advertises the graph tools even when you don't declare them.
3. Passing `run_skill_script` a list argument where it expects a string crashes the task (about 3% of skill calls).
4. Editing an existing test file can make `test_patch` fail to apply.
5. Compile-broken patches: escaped quotes written into the source.

### LoRA status
- Loading was broken (adapters were silently zeroed) and was **fixed in wheelhouse v23+**. A noisy test adapter now visibly changes outputs.
- Cost: shipping any adapter shrinks the KV cache from about 36.4k to 27.7k tokens (0.76×), because LoRA doubles the CUDA graphs. Rank barely matters.
- **Nobody has publicly shown a trained adapter improving the LB yet.** This is open ground.
- Allowed training data (host answers):
  - Gemma's own trajectories: yes.
  - Other open-weight models: yes.
  - Public HF trajectory datasets: yes.
  - Proprietary teachers: only if their license allows it. The Claude and OpenAI terms forbid training competing models, so **avoid them**.

### Training-set traps (for local CV)
- In the public environment, many gold patches fail because test packages are missing: `typing_inspection`, `inline-snapshot`, `dirty-equals`, `python-multipart`. Starlette 1.6.0 also breaks old fastapi.
- About 8 requests tasks are dead on Python 3.13 (an SSL check), and 6 tasks need names that appear nowhere in the issue.
- The usable "sound" subset is **114 of 129** tasks (dmitriigluzdov's audit).
- Hidden tasks were curated more strictly: 100% gold-pass, no impossible tasks, and a frontier model can solve each one.

## 4. Where the edge is (ranked)

1. **Time-budget engineering.** This is table stakes; everyone at 0.17 has it. On the scorer a 4.5-min cap took about 10 h, so overhead is about 0.5 min per task. The safe budget is about 5–5.5 min per task, or more if many tasks end early.
2. **Deterministic skills: the CodeDoctor transfer.** A stdlib-only Python skill script that, in **one tool call**:
   - pulls identifiers and error strings from the issue,
   - parses the repo with `ast` (including async defs, methods and `self.` calls),
   - ranks definitions with BM25 or TF-IDF plus rank fusion,
   - returns the top-10 `file:line` locations with short snippets.

   This replaces 5–8 exploration calls, which is about a third of the per-task budget, and it fixes exactly what the graph tools get wrong. Add a second skill, `verify`, that runs `py_compile`, then the nearest tests, then a diff sanity check, all in one call.
3. **LoRA SFT on successful trajectories: the Kaggriculture lesson.** Every winner there trained a learned policy, and we didn't. The plan:
   - Run the agent on many *public* SWE tasks (SWE-Gym, SWE-rebench, SWE-smith; repos beyond the 4 here, because the test repos are private).
   - Keep the resolved runs and render them in the scorer's exact chat template.
   - Train a rank-16 LoRA.

   The aim is fewer malformed calls, fewer loops, earlier edits and correct use of our skills. This needs a rented 80 GB GPU.
4. **Prompt polish.** Cheap, but too noisy to measure on the LB; only adopt changes with a large measured effect.

### CodeDoctor → this competition

| CodeDoctor part | Usable? | Why |
|---|---|---|
| BM25 / lexical + symbol index | **Yes** | Port to pure stdlib inside a skill script |
| Rank fusion, query analysis | **Yes** | Same |
| Execution verification ("behavioral evidence after retrieval") | **Yes, as an idea** | Becomes the `verify` skill |
| tree-sitter / C++ indexer | No | Skills may only contain `.py`; Python's `ast` replaces it |
| F2LLM embeddings | No | There is no second model or GPU in the sandbox |
| Version / incremental indexing | No | There is one snapshot per task |

Paper track (optional, 12 Nov, $35k pool): "lexical + AST localization vs the provided code graphs for a 4-bit 31B agent" fits CodeDoctor and your IEEE paper experience.

## 5. Measurement plan (do this first)

- Local eval set: the 114 sound tasks plus the missing wheels. Exclude the 6 "hidden name" tasks. Hold out Rich, and add our own mined tasks from other repos to test generalization.
- Compare configs **paired** on the same tasks, with 2+ seeds. Use the LB only as a sanity check.
- Calibrate scorer speed once on Kaggle 4×L4 (thinking on is slower than the 3.8 s per call measured with thinking off).

## 6. Compute reality

- **This laptop cannot run the model.** It has 7.7 GB RAM and an RTX 2050 with 4 GB; the 4-bit 31B model needs about 20 GB of VRAM before any context. Deleting files frees **disk**, not RAM. The laptop is for editing, packaging, unit-testing skill scripts, reading traces and submitting.
- **RAM upgrade:** the TUF F15 FX506HF has one 8 GB stick and a free slot. Adding one 16 GB DDR4-3200 SO-DIMM gives 24 GB, enough to run the Docker sandbox side of the harness locally.
**Your budget is free-first (decided 7 Oct), so the order is:**
1. **Kaggle 4×L4 notebooks** (free; 2× quota burn, so about 15 effective hours a week; queues of 4–24 h). Use them for all scorer-speed runs and small evals. Queue jobs overnight.
2. **Kaggle TPU v5e-8** (free, separate quota) for LoRA training through KerasHub/JAX. A public notebook already does this (`nursrijan/gemma-4-devagent-kerashub-lora-training-on-tpu`). The adapter must then be converted to PEFT `.safetensors` and checked to load in the patched vLLM.
3. **Modal** ($30 free credits a month) for short GPU bursts.
4. **Google Colab:** the free T4 (16 GB) **cannot** hold the 31B model. Only Colab Pro with an A100 can.
5. **AWS later:** `g6.12xlarge` has 4×L4, the **same hardware as the scorer**. That makes it the best paid option for exact timing calibration on spot instances (check current spot prices, and look for student credits).
- Rules: don't send competition tasks to third-party APIs (unanswered on the forum, #746251). Use public repos for any external-model runs. Code is shared only inside the team or publicly on Kaggle.

## 7. Eight-week plan

| Week | Dates | Goal |
|---|---|---|
| 1 | 7–13 Oct | Workspace, eval harness (Docker sandbox + remote vLLM), sound-task list, reproduce the budget-fit baseline, first LB submission |
| 2 | 14–20 Oct | Localization + verify skills; time calibration on 4×L4 |
| 3–5 | 21 Oct–10 Nov | Trajectory generation + LoRA SFT; paper draft if going for the paper track |
| 6–7 | 11–25 Nov | Rejection-sampling rounds, ablations; team decisions by 25 Nov |
| 8 | 26 Nov–2 Dec | Freeze. Final picks: one proven-safe, one strongest |

Standing rule: **no submission without your explicit OK** (daily slot, irreversible).
