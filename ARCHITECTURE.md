# Gemma 4 Developer Agent: system architecture

Version 1, 7 Oct 2026. This is the build plan for the whole system. Every layer must pass its verification gate before anything is built on top of it. Status keys: ✅ verified, ⚠️ claimed (forum or docs) but not yet re-verified by us, ⏳ planned.

## 0. Principles (Kaggriculture lessons applied)

1. **Verify before you build.** Every assumption gets a gate (§8). In Kaggriculture, an unverified replica (`pin_shops`) invalidated weeks of numbers.
2. **Measure paired, on fixed splits.** SELECT / CONFIRM / HOLDOUT task sets, never tuned on HOLDOUT. Compare two configs on the *same* tasks. A tight CI on a contaminated split once turned +206 into +40.
3. **The leaderboard is a sanity check, not a selector.** An identical zip scored 0.12, 0.10 and 0.06, and one task = 0.017.
4. **Train a learned policy early.** Every Kaggriculture winner trained on top replays and we didn't. Here that means LoRA SFT on resolved trajectories (§5–6), starting in week 3, not week 7.
5. **Crash-proofing beats cleverness.** A crashed task scores 0 even after a correct edit (§1, fact F1).
6. **Never submit unasked.** Every submission needs the user's explicit OK.

## 1. Verified facts this design rests on

Read from the official harness source (`harness/src`: swegemma 0.2.7, adk_submission 0.2.12, google-adk 1.36.1, the 09-30 wheelhouse) and checked locally.

| # | Fact | Evidence | Design consequence |
|---|---|---|---|
| F1 | Any exception in the agent loop (context overflow, undeclared tool, bad skill argument) sets `agent_patch = ''`, **even if `submit_patch` already ran** | `swegemma/harness/agent_runner.py` 758 is only reached on the normal path; 799–801 is the generic `except` | Crash-proofing is priority #1: cap every output, declare every advertised tool, fix the skill call shape |
| F2 | Timeout, tool-call cap and turn cap end **normally**: the working tree is diffed and graded | agent_runner.py 635–672, 741–796 | Hard budgets are safe stop-losses; an edit made in time always counts |
| F3 | The harness prompt advertises the 3 graph tools whenever graph data exists, whatever we declare | agent_runner.py 144–181 | Declare all 9 tools; tell the model not to use the graph ones |
| F4 | Skill scripts run as `python3` **inside the task sandbox**, with cwd = a temp dir and the repo at `/workspace` | `adk_eval_core/sandbox/base.py` 164–223; ADK `skill_toolset.py` 571–662 | Deterministic tools (search, verify) are possible; scripts must find `/workspace` themselves |
| F5 | Each `run_skill_script` call costs 1 tool call (`check_budget`); `load_skill` costs none | `swegemma/context.py` 467–550 | One rich skill call should replace several exploration calls |
| F6 | `run_skill_script` crashes if `file_path` is a list (`.startswith` sits outside the try) | skill_toolset.py `RunSkillScriptTool.run_async` | The prompt and SKILL.md give the call shape in prose; LoRA trains it in |
| F7 | Skill script output is **not truncated** by the harness | skill_toolset.py (no cap) | Our scripts cap their own output (`locate` ≤ 3,500 chars) |
| F8 | The callback registry is empty: no hooks, no custom Python on the host | `adk_submission/registry.py`; compiler | Levers are only: prompt, tool subset, skills, sub-agent structure, sampling, budgets, LoRA |
| F9 | Allowed YAML: LlmAgent / Sequential / Parallel / Loop, `output_key`, `include_contents`, `skills`, `agent_tool` | `adk_submission/schema.py` | A scout→coder Sequential design is possible but untested on our side |
| F10 | The harness nudges at most 3 times in a row without a tool call, then stops | agent_runner.py 677–739 | Text-only replies waste turns; the prompt says "always end with a tool call" |

## 2. System overview

```mermaid
flowchart LR
  subgraph R[A. Runtime agent - what we submit]
    P[prompt + budgets] --> AG[root LlmAgent<br/>Gemma 4 31B QAT]
    AG --> T[9 harness tools]
    AG --> S[skills: locate, verify]
    AG -.-> L[LoRA adapter - stage 3]
  end
  subgraph E[B. Evaluation plane]
    G0[L0 laptop gates<br/>compile, skill tests, locate eval] --> G1[L1 fake-model harness run<br/>WSL, no GPU]
    G1 --> G2[L2 Kaggle 4xL4 eval<br/>real model, traces]
  end
  subgraph D[C. Data plane]
    TS[task sets<br/>SELECT / CONFIRM / HOLDOUT] --> TR[trajectories<br/>own + public, rendered as scorer]
  end
  subgraph M[D. Training plane]
    TR --> SFT[LoRA SFT / rejection sampling<br/>Kaggle TPU or 4xL4]
  end
  subgraph X[E. Release plane]
    ZIP[compile gate -> zip -> ledger] --> SUB[submit after user OK]
  end
  R --> E
  G2 --> TR
  SFT --> L
  E --> X
```

## 3. A. Runtime agent (target v1)

| Part | Choice | Why |
|---|---|---|
| Structure | One root `LlmAgent`. A Sequential scout→coder variant is only an experiment. | The analyzer sub-agent gave +1 task, which is noise (forum), and costs time and context |
| Tools | All 9 harness tools declared, plus skills | F3 (undeclared tool = crash) |
| Skill `locate` ✅ | BM25 over `ast` blocks + exact-identifier, quoted-string, traceback and path evidence. Modes: query, callers, symbol | 1 call; beats grep and the embeddings (§8) |
| Skill `verify` ⏳ | One call: `py_compile` the changed files; run the nearest test file; check the diff for touched tests, stray files in `/workspace` and an empty patch | Replaces 3–4 calls, and catches compile-broken patches before submitting |
| Prompt | Locate → read top 1–2 → edit by call 12 → verify → submit. Call shapes in **prose**, not code blocks. | Code examples raised malformed tool calls from 5% to 31% (forum, D A M) |
| Sampling | Thinking on (`include_thoughts: true`, budget 2048–4096), `max_output_tokens: 8192`, temperature 0.4–1.0 | Thinking roughly doubles the solve rate; 8192 avoids context-overflow crashes |
| Budgets | Starting point: 8 min, 28 calls, `timeout_seconds` 240. To be **re-fitted from L2 timing**. | The whole run must fit 12 h; `timeout_seconds` also caps the grading pytest |

Crash-proofing checklist, all from F1:
- every tool output stays small (`read_file` ranges, skill output caps);
- `max_output_tokens` is 8192;
- the skill call shape is stated exactly;
- no `load_skill` round-trips, because the prompt already contains the usage.

## 4. B. Evaluation plane

| Level | What | Where | Cost | Status |
|---|---|---|---|---|
| L0 | `tools/compile_gate.py`: the official compiler on our folder, with inert tools | laptop venv `C:\dev\gemma4-venv` | seconds | ✅ |
| L0 | `tools/eval_locate.py`: localization hit-rate on 128 public tasks | laptop + repo clones `C:\dev\gemma4-data` | 4–5 min | ✅ |
| L0 | `tools/skill_probe.py`: skill through ADK's real `run_skill_script` → executor → python3 | laptop | seconds | ✅ |
| L1 | Real `swegemma` Evaluator + subprocess sandbox + a scripted fake model that calls `locate`, reads the top hit, applies the gold patch, submits (`tools/build_eval_notebook.py --mode gold`) | Kaggle CPU notebook `g4-l1-gold-audit` | 35 min, no quota | ✅ 8 Oct |
| L2 | Real model on 4×L4 with the scorer's vLLM settings; records every request to `calls.jsonl.gz` (`--mode real`) | Kaggle notebook `g4-l2-*`, internet off | 2× GPU quota | ⏳ first run 8 Oct |

**L1 result (8 Oct):**
- 129 tasks, **0 crashes**.
- **73 gradable** (gold patch resolves): rich 41/48, fastapi 31/67, requests 1/13, httpx 0/1. This matches the forum's ~71 for the Kaggle image.
- `locate` ran through the real `run_skill_script` path on every task and found the repo.
- **Bug found and fixed:** the harness writes its wrapper `.adk_exec_*.py` into the repo root while a skill runs. It was `locate`'s #1 hit on 86/129 tasks. `locate` now skips hidden files. Git excludes the wrapper, so it never leaked into patches.
- Also seen: a `run_command` string over ~128 KB fails with `Argument list too long` (bash argv limit), so no giant heredocs.

**L2 v0 result (8 Oct, `research/l2_v0`, analysis `tools/analyze_l2.py`):** bundle `v0-skillprobe` on the first 24 SELECT tasks, scorer vLLM settings, 8 min / 28 calls / thinking budget 4096.
- **9/24 resolved (37.5%)**: fastapi 7/10, rich 2/14. 0 crashes. This meets the S0 gate (35–40%).
- **Timing model**:
  - Each model call costs about **5.4 s + 28.6 s per 1k completion tokens** (decode ≈ 35 tok/s). Prompt length adds ~0. Decode explains 85% of model time.
  - Tool time is negligible: 1–19 s per task, against 55–470 s of model time.
  - The 16 of 578 calls with more than 2k completion tokens (long thinking) take 26% of model time.
  - Mean agent time is 295 s per task, so 120 tasks ≈ 9.8 h plus 10.6 min model load. That fits 12 h with about 15% margin, unless the hidden repos are slower.
- **KV cache at the scorer setting: 36,720 tokens** (0.80 util with cudagraph profiling). Only about one 32k sequence fits, so concurrent data generation needs a higher util setting.
- **Failure taxonomy (15 failures):**
  - 10 submitted a wrong fix: 7 of those never ran a test, while 9/9 resolved tasks ran pytest.
  - 4 hit the 8-minute cap, all on rich, all with 4k+ token thinking calls.
  - 1 hit the call cap.
- **`locate` call shape:**
  - The model calls `locate` first in 21/24 tasks.
  - 5 of 21 first calls were malformed: 4 sent the query as `positional_args`, 1 sent no args. They got only the usage line.
  - Fixed: bare argv tokens are now the query.
  - The model's own short queries (1–4 words) are fine. Re-run offline they reach file@10 16/21, equal to an issue-derived query.
- **The request recorder failed in this run**: LiteLLM passes `response_obj`/`start_time`/`end_time` as keywords. Fixed and verified locally against LiteLLM's real logging path.
- **Next levers, by evidence:**
  1. A `verify` skill that makes testing one call: py_compile plus the nearest test file, cached by diff hash, plus a prompt rule "run verify before submit_patch".
  2. A thinking budget of 2048 vs 4096 (a time/quality trade-off), measured paired.
  3. The `locate` fix above.

**L2 Runs A/B (8 Oct, all 38 SELECT tasks, `research/l2_v1`, `research/l2_v1b`):**

| Run | Bundle | Resolved | Mean agent s | Call-capped | Time-capped |
|---|---|---|---|---|---|
| A | `v1-verify` (verify v1, thinking 4096) | **16/38 (42%)** | 246 | 15 (1 resolved) | 3 |
| B | `v1b-think2048` (thinking 2048) | **16/38 (42%)** | 261 | 14 | 1 |

- **Thinking 2048 vs 4096:** no difference. The two runs agree on 15 of 16 resolved tasks and B is not faster. Keep 4096.
- **Run-to-run agreement is high** (15/16 shared resolutions), so on this set noise is about ±1 task, not the ±3 feared.
- **v0 vs v1** on the 24 shared tasks: 9 vs 7. v1 lost 2 and gained 0. Neither loss was caused by verify:
  - fastapi_15589 never called locate and wandered;
  - rich_3278 emitted one degenerate response with dozens of repeated `edit_file` calls.
- **Regression found:**
  - **20 of 57 `locate` calls had no args at all**, so they printed only the usage line. The likely cause is the v1 prompt's "verify … no args" leaking onto locate.
  - Fixed in `v2-verify2`: the prompt says locate always needs a query and verify does not, and locate's no-args reply now gives the exact call shape.
  - Lesson: any prompt edit can shift call shapes, so L2 analysis must count call shapes per skill every run.
- **Call cap = wandering:** 15/38 tasks used all 28 calls, with 207 `run_command` + 166 `read_file` among them, and only 1 was resolved. Raising the cap would mostly buy more wandering. The real fix is a policy that converges: the LoRA's job.
- **verify use correlates with success:** 15/21 resolved when verify was called vs 1/17 when not. This is confounded: tasks that go well reach verifying.
- **The recorder works:** 1,017 calls, all 38 tasks.
  - Each call holds system + user + every past assistant turn (with `tool_calls` *and* `reasoning_content`) + tool results, plus the 13 tool schemas and the params (`chat_template_kwargs.enable_thinking`, `thinking_token_budget`).
  - Each record carries vLLM's `prompt_tokens`, so the template round-trip gate becomes: re-render with the model's chat template and match that count.

**L2 v2 (8 Oct, `research/l2_v2`): 19/38 (50%)**, paired +3/−0 vs v1 and +3/−0 vs v1b; 2 tasks solved for the first time.
- `locate` call shapes 36/36 OK (the prompt fix worked).
- verify was used in 26 tasks: 19/26 resolved vs 0/12 without it. It told 5 tasks "pre-existing only", and 4 of those resolved.
- Caps: call 8 (was 15), time 5 (was 3). Mean agent 274 s.
- Remaining: quote mangling in 4 tasks (46 failed calls) and the short-issue gap.
- Next bundle `v3-recover` targets both. Submission candidate `v2-submit` = v2 with a 6-minute cap (see `submissions/LEDGER.md`).

**L2 v3 (8 Oct): 18/38**, +2/−3 vs v2. Noise level, so it is not adopted.
- The short-issue rule and test listing did not lift short issues (3/16) and cost calls (12 call-capped).
- Across v1/v1b/v2/v3, 15 tasks resolve every time and 21 at least once. Prompt-level gains are plateauing; the LoRA is the next lever.
- **First LB submission:** `v2-submit` (v2, 6-minute cap), ref 56942777, 8 Oct, with the user's OK.

**Submission time safety (8 Oct, forum 746250 + our 100 task timings):**
- Scored runs show about 0.5 min per task of setup and verification on top of agent time, plus about 12.6 min fixed startup. Ayush measured 8.68 s per call with thinking on Kaggle 4×L4; ours is 8.8.
- A bootstrap of 120 tasks from our timings gives:

| Hidden tasks vs ours | 8 min cap: P(>12 h) | 6 min cap: P(>12 h) |
|---|---|---|
| 1.2× slower | 3.6% | 0% |
| 1.4× slower | **92%** | 0% |
| 1.6× slower | – | 6.2% |

- A 6-minute cap would have cost at most 2 of 16 resolved per run, and a capped task is still graded on its working tree.
- **Rule: any LB submission uses `max_time_minutes: 6`** (with 28 calls). The 8-minute cap stays for local diagnostics only.

**Research #6, answered from our own traces + vLLM 0.19.1 source (8 Oct): repeated calls are a quote-mangling problem, not a sampling problem.**
- Across the 3 runs (2,474 model responses) **every response contained exactly one tool call**, so there were no in-response bursts.
- Identical-call repeats (≥3×) happen in about 6/38 tasks per run, half of which still resolve.
- **Malformed tool arguments** hit 4/24, 9/38 and 7/38 tasks (21, 87 and 44 failed calls), almost all `edit_file`. The worst case is rich_3278 in run A: 68 identical failed edits until the 8-minute cap.
- Mechanism:
  - The gemma4 call syntax wraps string values in the special token `<|"|>` with **no escaping** (template `format_argument`; parser `_parse_gemma4_args` reads to the next delimiter, and keys run up to the first `:`).
  - With quote-heavy code (triple-quoted strings, regexes) the model emits `<|"|>` where it meant a literal `"`. The value ends early, the rest becomes bogus keys (`"(?"`), and `old_string` goes missing ("mandatory input parameters are not present").
  - **These failed calls do not count toward `max_tool_calls`**, so only the time cap stops the loop.
  - The mangled call is re-rendered into history and then copied.
- Levers:
  1. A prompt recovery rule (v3 candidate): on "mandatory input parameters are not present", never repeat the call; re-anchor `old_string` on nearby lines without double quotes, or split the edit.
  2. The LoRA: training renders values exactly as the template does, so correct quote-heavy calls teach the right token.
  3. The 6-minute submission cap bounds the damage.
- Sampling settings:
  - Verified end to end through ADK → LiteLLM (`drop_params`) → a capture server: `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, `stop` all arrive. `seed`, `min_p` and `repetition_penalty` are not available.
  - Presence and frequency penalties only see the current response (vLLM docs), so they cannot touch cross-turn loops, and they would push `new_string` away from copying `old_string`. **Not adopted.**
  - Gemma's own defaults (`generation_config.json`) are temperature 1.0, top_k 64, top_p 0.95. Our 0.4 makes identical retries more likely. Ayush measured 0.4 vs 1.0 as a tie in quality, so a paired test of 1.0/top_k 64 is queued.

**Research round 3 (team's #5, #6, #7), checked against our files and runs (8 Oct):**
- **#5 template/SFT:** the token format matches what we verified, with two corrections.
  - (a) Our served template's generation prompt adds **nothing** after a tool result (the model continues its turn) and only `<|turn>model\n` otherwise. There is no `<|channel>thought\n` and no `preserve_thinking` flag; that comes from a newer template than the one served.
  - (b) **Its loss-mask collator is wrong for agents.** In Gemma 4, tool results are rendered *inside* the model turn (`…<tool_call|><|tool_response>…<tool_response|><|channel>thought…`). Masking by `<|turn>model … <turn|>` spans would train on tool outputs.
  - Our masks are span-based: loss on `<|channel>thought…<channel|>` + `<|tool_call>…<tool_call|>` + final text; zero on `<|tool_response>…<tool_response|>`, system, tools and user.
- **#6 repetition:**
  - Its main fixes (`min_p`, `repetition_penalty`, vLLM repetition detection via `extra_body` or server flags) are **impossible here**. The submission schema rejects `http_options`/unknown fields, ADK forwards only 7 params, and the scorer controls vLLM flags.
  - Its grammar-constrained-decoding mechanism does not apply: the scorer parses tool calls after generation.
  - Its temperature range 0.15–0.40 conflicts with Gemma's own default 1.0 and with Ayush's measured tie.
  - Kept: never greedy. Our measured mechanism (quote mangling, cross-turn copying) stands.
- **#7 under-specified issues:**
  - Interactive clarification is impossible (no user).
  - True and important: memorization helps on public repos but **not on the private hidden repos**, so our fastapi/rich numbers are likely inflated.
  - **Our data:** issues under 300 chars resolve **1/13, 3/16, 2/16** (10–19%) vs **8/11, 13/22, 14/22** (60–73%) for longer ones. 55/129 public issues are short, so this is our largest failure pool.
  - Experiment queued: for short issues, read the existing tests that exercise the identifier in the title before editing. Mechanism: a prompt rule plus `locate` listing the test functions that reference its top hit.

**Research #8 (test selection), checked:**
- It confirms our `verify` design. Its static "AST symbol anchoring" is our test picker. Its "claim invalidation" (restore the parent and see whether the test flips) is our v2 worktree comparison (introduced vs pre-existing).
- **Rejected:** "automated test repair / update stale assertions". Tests are reset before grading and our prompt forbids test edits. An obsolete-assertion failure is reported as "expected if the issue asks for that change", never repaired.
- Not needed: runtime-ordered prioritization (our pytest runs take 1–4 s), `sys.settrace` coverage (overhead for 3/73 no-test-file cases).
- Its sample uses `git diff HEAD~1`; our case is the working-tree diff vs HEAD.

**Research #10 (paper positioning) → plan for the 12 Nov paper:**
- "Lexical vs graph vs embeddings" alone is crowded (LocAgent, CoSIL, OrcaLoca, SWERank, IssueExec, RPG-Encoder). Its estimate: novelty about 6/10 as phrased, about 8/10 as a *controlled* study.
- **Framing:** what actually limits a fixed 4-bit 31B agent under one fixed harness and budget. We have measured data on four axes no single prior paper connects:
  1. **Localization representation**, controlled: same model, prompt, budget, output format; only the representation changes. Conditions: BM25, AST, lexical+AST (`locate`), provided embeddings, provided graph tools, and **oracle localization** (gold file/function given). The oracle condition tells whether localization is the bottleneck at all.
  2. **Task gradability:** the gold-patch audit (73/129 gradable in the Kaggle image) and *necessary vs developer-edited* locations.
  3. **Tool-call fidelity:** the quote-mangling failure mode (15–25% of tasks hit).
  4. **Runtime:** the per-call timing model and the 12 h fit.
- **Compute scoping** (quota is shared with the competition): localization metrics for every representation are offline on CPU (all 129 tasks, plus LocBench if time allows). End-to-end resolve runs only for {no-skill v0, `locate`, provided-graph tools, oracle}. v0/v1/v2 already exist, so only about 2 new GPU runs are needed.
- Slices: single- vs multi-file, identifier-rich vs title-only, gradable vs not.
- Ablations framed as "is X alone sufficient?" with **matched controls that isolate the mechanism** (style borrowed from a GroupFFN paper the team shared):
  - oracle localization: is localization the bottleneck?;
  - `verify` skill vs a prompt-only "run pytest" rule at the same call budget;
  - agent-format SFT vs the same token count of non-agent Gemma text.
- Working title: "What Limits a Quantized Coding Agent? A Controlled Study of Repository Representations, Tool-Call Fidelity and Task Gradability".
- Correction: the research says "4-bit Qwen-32B"; our model is Gemma 4 31B.

**`verify` skill, measured on gold fixes (L1, fake model applies the gold patch, then calls verify; 73 gradable tasks):**

| Version | Clear go (passed / only pre-existing failures) | Fails only with the change | Unclassified failure | No test file |
|---|---|---|---|---|
| v1 (`v1-verify`) | 49 | – | 16 | 8 |
| v2 (`v2-verify2`) | **63** (52 + 11) | 6 | **1** | 3 |

How v2 works:
- On failure it re-runs only the failing tests in a `git worktree` of HEAD under `/tmp`, so the agent's tree is never touched, and labels each failure *introduced* or *pre-existing*.
- It uses `--continue-on-collection-errors`, so a test file that cannot import (missing fastapi test dependencies here) no longer aborts the run.
- When no test name matches, it falls back to matching folder names.
- pytest takes 1–4 s.

The 6 "introduced" failures are old tests asserting the behaviour that the issue changes; the message tells the model this can be expected. GPU Runs A/B (8 Oct) used v1.

Task splits, fixed once (`research/splits/`, from L1, seeded and interleaved per repo):
- **SELECT** = 38 gradable tasks. L2 runs use `l2_first24.txt`.
- **CONFIRM** = the other 35 gradable tasks.
- **HOLDOUT** = tasks we mine from *other* public Python repos, since the hidden repos are private.

Decision rule: a change ships only if it wins **paired** on SELECT, does not lose on CONFIRM, and its timing still fits 12 h. LB submissions only for candidates that passed.

Trace analytics on every L2 run: the failure taxonomy (loop, overflow, malformed call, timeout, no edit by call 12, compile-broken, wrong file) is what drives the next change.

## 5. C. Data plane

- **Sources**:
  1. Our own agent's L2 runs: keep only the resolved ones (rejection sampling).
  2. Public open-model trajectories (allowed by the host), e.g. `nebius/SWE-rebench-openhands-trajectories`, SWE-Gym, SWE-smith.
  3. Synthetic drills for exact call shapes: skill calls, `edit_file` old_string fidelity.
- **Relabel to what the harness would execute** (the Kaggriculture winners' trick): convert other harnesses' actions into our 9 tools + skills, then render them through the **exact** Gemma 4 chat template and tool-response encoding the scorer uses, with thoughts kept.
- **Filters**: resolved; edited by call 12; no command repeated ≥3×; prompt ≤24k tokens at every step.
- **Rules**: no proprietary-model teachers (Claude/OpenAI terms forbid it); competition tasks are never sent to third-party APIs.

## 6. D. Training plane

- Rank-16 LoRA on the attention + MLP projections, trained against the QAT weights the scorer serves.
- **Where (free-first):**
  - Kaggle TPU v5e-8 via KerasHub/JAX, then convert to PEFT `.safetensors`;
  - or Kaggle 4×L4 with PEFT.
  - Which path works is itself a gate.
- **Select checkpoints by resolve rate on SELECT/CONFIRM, never by validation loss.** In Kaggriculture, validation accuracy correlated −0.86 with outcome.
- **LoRA gates (all required):**
  1. Loads in the patched vLLM 0.19.1 (wheelhouse v28). The adapter must carry `v_proj` = `k_proj` on the 10 K=V layers (see the scorer-wheel audit in §9c).
  2. Changes logits against the base.
  3. Tool-call parse rate ≥ the base's.
  4. KV cache ≥ 27k tokens.
  5. Paired gain ≥ 3 tasks on CONFIRM, with HOLDOUT not negative.
  6. The 12 h fit still holds.

## 7. E. Release plane

- Every candidate lives in `submissions/<version>/`. `compile_gate.py --zip` builds the scorer-ready zip.
- **Ledger** (`submissions/LEDGER.md`): date, sha256, config diff, SELECT/CONFIRM numbers, LB score, notes.
- Submit only with the user's explicit OK.
- Final 2 picks: one **proven-safe** (time fit confirmed by a scored run), one **strongest**.

## 8. Verification matrix

| Technology / claim | How verified | Status |
|---|---|---|
| Official harness installs and compiles our YAML + skills (Python 3.13, Windows) | `compile_gate.py` on the sample and on `v0-skillprobe` | ✅ 7 Oct |
| Skill script executes through ADK's real path and finds the repo | `skill_probe.py` (query + callers modes) | ✅ 7 Oct |
| `locate` beats grep/TF-IDF/embeddings | `eval_locate.py`, 128 tasks: **file@10 75.8%, block@10 64.8%** (forum: grep file@10 52%, TF-IDF block@10 52%, embeddings 9%) | ✅ 7 Oct |
| F1–F10 harness behaviour | Source read, see §1 | ✅ for the public wheel; ⚠️ the scorer may carry later patches |
| Thinking on ≈ 2× solve rate | Forum (Ayush, 129 tasks) | ⚠️ re-check in L2 |
| Seconds per model call on 4×L4 (thinking on) | Forum: 3.8 s with thinking off | ⚠️ calibrate in L2 |
| LoRA loads and changes outputs on the scorer stack | Forum (dmitriigluzdov) | ⚠️ re-check before training |
| KerasHub TPU LoRA → PEFT conversion → vLLM | Public notebook exists | ⏳ gate in stage 3 |
| Scorer compaction threshold (14,336 vs 32,768) | HARNESS_README vs forum conflict | ⚠️ design to survive both |

## 9. Stages and gates

| Stage | Dates | Build | Gate to pass |
|---|---|---|---|
| S0 Foundations | 7–13 Oct | Harness audit ✅, L0 gates ✅, sound-task splits, L1 fake-model run, first L2 baseline (budget-fit config) on SELECT | L2 baseline reproduces about 35–40% of SELECT; timing model predicts the 12 h fit |
| S1 Skills + prompt | 14–24 Oct | `locate` tuning, `verify` skill, prompt with prose call shapes, budget re-fit | Paired SELECT gain, CONFIRM not worse, zero new crash types; first LB check |
| S2 Data | 21 Oct–3 Nov | Trajectory corpus: own resolved runs + converted public ones, exact scorer rendering | ≥500 clean trajectories; template round-trip test passes |
| S3 LoRA | 28 Oct–17 Nov | Training path (TPU or 4×L4), adapter gates (§6) | All six LoRA gates |
| S4 Iterate | 11–25 Nov | Rejection-sampling rounds, ablations; team decisions by 25 Nov | Paired gains hold on HOLDOUT |
| S5 Freeze | 26 Nov–2 Dec | Final 2 picks, ledger, writeup | One safe + one strongest selected |

Paper track (optional, deadline 12 Nov): "Lexical + AST localization vs the provided code graphs for a 4-bit 31B agent". The S0–S1 data already covers most of it.

## 9b. v1.1: research integration (8 Oct)

Sources: the team's deep-research file (`Desktop/gamma_kag.txt`, topics 001–055; its numbers are secondary and unverified unless marked), the CodeDoctor reuse review, and our own tests.

**Accepted (changes the build):**

| Finding | Evidence | Change |
|---|---|---|
| Less context resolves more | Oracle study, 70 tasks: whole files 27.1% vs signatures-only tiers 32.9% vs keep/drop 35.7% | `locate` returns spans, not files; the prompt asks for narrow `read_file` ranges |
| Writing new tests wastes budget | Up to 50% of tokens/calls; 83.2% of task outcomes unchanged when suppressed | Prompt: run the nearest **existing** test; no new test files or long repro scripts by default |
| Syntax-checked edits help | SWE-agent ablation: edit+lint 18.0% vs edit 15.0% vs no edit tool 10.3% | `verify` skill runs `py_compile`; **experiment:** a `safe_edit` skill that reverts an edit if it breaks syntax |
| Compact ranked search beats paging | SWE-agent: summarized search 18% vs iterative 12% | `locate` output format stays (already built) |
| Model-written identifier query beats the raw issue | Claimed +35% first-file; **our test:** function@10 64.8→68.8%, 10 better / 5 worse (n=128, not yet significant) | Keep the SKILL.md instruction: query = title + error lines + identifiers |
| 1-hop neighbours help, flattened 2-hop hurts | 1-hop 29.67% vs 2-hop 26.0% resolve | **Experiment:** add caller/callee/test *names* (not code) to `locate` results |
| Recovery separates winners | Passed tasks recovered from 95.0% of errors vs 73.5%; long recovery preambles *reduced* accuracy | Short prompt rule ("if a tool errors, change approach"); recovery examples in SFT data |
| Harness fidelity dominates training | A model trained on one harness fell from 62.4% to 3.6% on another | SFT data must be rendered in the **exact** scorer harness format: top data-plane priority |
| Rank-16 QLoRA teaches Gemma 4 31B the tool format | Community gemma4 ReAct project | Supports S3 sizing |
| Run-to-run noise of 2–6 points even at T=0 | 60k SWE-bench trajectories | Paired, repeated evaluations (already the rule) |
| Re-running tests on unchanged code is common (83% of tasks) | Trajectory audit | `verify` caches its result by diff hash in `/tmp` and returns the cached result |
| CodeDoctor evidence traces | CodeDoctor `RankedDocument` signals | `locate` already prints why-tags; the evaluator logs ranks |

**Rejected (does not fit this competition), with reason:**
- **Tree-sitter, C++ graph engine, CSR / perfect hashing / mmap / lock-free / multi-threading (research Part 6).** Skills may only contain `.py/.md/.txt/.yaml/.json`, so no compiled binaries or grammars. Python's own `ast` is exact for these Python-only repos. Indexing takes 1–2 s while one model step takes 5–30 s, so latency is not the bottleneck.
- **Persistent, incremental or versioned indexes.** Every task is a fresh container on a different repo.
- **Dense embeddings or cross-encoders at runtime.** There is no torch or second model in the sandbox, and the provided embeddings are collapsed.
- **Framework-level interception** (blocking duplicate reads, auto git checkpoints, phase budget gates, test-time predictors). There are no callbacks (F8); only prompt- and skill-level versions are possible.
- **Multi-model pipelines, speculative decoding, FlashAttention settings.** One model; the scorer controls serving.
- **RL** (PPO-Lagrangian, GRPO). Beyond free compute; SFT plus rejection sampling instead.
- **LLM query expansion.** The research itself reports MRR −26–32%.
- **Repository overview/context files.** The research reports −3% success at +20% cost.

**New experiments queued (S1):**
1. Sequential localize→edit→verify pipeline vs single agent (claimed: Agentless 48% vs SWE-agent 28% with Qwen3-32B).
2. `safe_edit` vs native `edit_file`.
3. `locate` + 1-hop neighbour names.
4. A learned reranker (logistic weights shipped as JSON inside the skill) once we have 300+ labelled tasks.

**Remaining research topics (056–160):**
- **Skip** 056–065, 031, 074 and 077–080.
- **Low priority:** 082, 086–095. The point that matters is already decided: one `locate` tool, not many graph tools.
- **Do, at the stage that needs them:** 106–125 (tool design and verification: S1) and 146–160 (trajectory data, template fidelity, SFT vs RFT: S2–S3; this is the most valuable remaining research).

## 9c. v1.2: training-data research (topics 146–160, 8 Oct)

Source: the team's research on trajectory filtering, length, SFT sizing, error-correction data, drills, SWE-Gym, SWE-smith, normalization, template fidelity, tool-response encoding, reasoning retention, SFT vs DPO/GRPO and environment fidelity. Numbers are the papers' own, unverified by us.

**The decision it drives:** the strongest and most consistent finding is that *environment and format fidelity beat dataset size*:
- SWE-Gym: +14 points from fewer than 500 trajectories.
- A model trained in one harness fell from 62% to 4% in another.
- Template mismatches silently cost 16 points (DeepSeek DSML vs Hermes).

So the data plane is re-ordered:

| Priority | Source | Why |
|---|---|---|
| **D1** | Gemma 4 31B's **own** rollouts in the **real harness** (our Kaggle notebook), kept only when resolved (rejection sampling) | On-policy, exact tools, exact template, exact thoughts. Allowed teacher. |
| D2 | D1 on tasks Gemma first failed, re-run with a **privileged hint** (gold file + function name) that is stripped from the stored trajectory (FailForge-style, reported +6.6) | Extends coverage to harder tasks. Keep only runs that still read the hinted code before editing, so the student never learns ungrounded leaps. |
| D3 | Converted open-weight trajectories (`nebius/SWE-rebench-openhands-trajectories`), actions relabeled to our 9 tools + skills | Only if D1+D2 give fewer than ~300. Lower value: different harness. |

**Where D1/D2 tasks come from:** the 129 public tasks stay **evaluation only** (SELECT/CONFIRM), since training on them would contaminate our own measurement. Training tasks are SWE-smith-style synthetic bugs on pure-Python libraries whose test dependencies already exist in the Kaggle image:
- Generation: AST mutations plus "rewrite the function body"; the reported best types are LM-Rewrite and PR-mirroring.
- Keep a bug only if it breaks an existing test.
- Gemma itself writes the issue text from the diff and the failing-test output. Do not leak the failing test into the issue: that leak cut reproduction attempts by 66%.
- Repository diversity scales roughly with the log of the number of repos, and task difficulty barely matters (SWE-smith ablations), so aim for many small repos rather than hard bugs.

**Synthetic task format (S2 design, from the harness source, 8 Oct):** a task needs only a `tasks.jsonl` row and `snapshots/<instance_id>.tgz`.
- The harness extracts the tarball into `/workspace` and makes its own baseline commit (`container_setup.setup_baseline_commit`).
- Grading applies `test_patch` and runs pytest on the files it touches. `FAIL_TO_PASS`/`PASS_TO_PASS` are optional fields.

So a synthetic task, built with the evaluator unchanged:
- **Snapshot** = the library with one injected bug, *and the failing test functions removed from their test file*.
- **`test_patch`** = re-adds exactly those test functions.

The agent therefore faces hidden failing tests, exactly like the competition. Libraries must be pure Python, with test dependencies already in the Kaggle image (the subprocess sandbox venv sees the image's site-packages).

**Kaggle image probe (8 Oct, `research/env_probe`):**
- Python 3.12. 91 of the ~150 candidate pure-Python libraries are installed.
- Test dependencies present: pytest, anyio, numpy, pandas, pytz, tzdata, coverage.
- Missing: hypothesis, pytest-asyncio, pytest-mock, mock, freezegun, syrupy, inline_snapshot, dirty_equals.
- First synthetic-task repos, whose tests need only what is present: more-itertools, toolz, tabulate, sortedcontainers, cachetools, click, jinja2, markdown, sqlparse, tomlkit, pyparsing, inflect, funcy, jmespath, parso, peewee, networkx, bleach, html5lib, jsonpatch, python-slugify, termcolor.
- The generator runs as a Kaggle CPU notebook with internet on (it clones repos and runs suites many times). Its output (tasks.jsonl + snapshots) becomes a data source of the rollout notebook.

**Synthetic task generator built (8 Oct, `tools/synth/gen_tasks.py`).**
- Mutation operators, spliced into the source text with only the mutated node changed: compare swap, binop swap, and/or swap, drop `not`, constant ±1, drop a guard `if … return/raise`.
- A mutation is kept when 1–8 previously passing tests fail.
- The failing tests are removed from the snapshot; `test_patch` adds them back.
- Each snapshot is a fresh 1-commit repo, so git history cannot leak the change.
- Local check on more-itertools: 3/3 tasks (hidden tests absent; buggy + tests fail; gold + tests pass), about 18 s per task.
- Scaling run on Kaggle CPU (internet on, no quota): `g4-synth-a`, `g4-synth-b` over 18 flat-layout libraries, ≤30 tasks each.
- Still to do:
  - gold-audit the synthetic tasks through the real harness (L1);
  - issue text written by Gemma from the failure, without naming tests, with ~40% short issues to match the real distribution;
  - rollouts with request recording.

**Synthetic audit (8 Oct):**
- First pass: 50/144 graded with the gold patch. 81 of the 94 failures were PASS_TO_PASS nodes: the grader requires every F2P+P2P node to pass, with loose name matching.
- Fixed by listing F2P only (as the real tasks do). Second pass: **205/229 (90%)**.
  - 100%: cerberus 30/30, parso 30/30, pathspec 19/19, simplejson 27/27, voluptuous 24/24.
  - Near: tabulate 29/30, pyflakes 24/30, bleach 20/27.
  - Dropped: emoji 2/12 (environment).
- 203 gradable ids are in `research/splits/synth_gradable_bd.txt`.
- Next gate: a **null audit** (fake model submits without the fix, 3 parallel workers). Every task must be unresolved, and this also tests the parallel runner.

**S3 training path (planned 8 Oct, from Kaggle's model listing):**
- Kaggle hosts `google/gemma-4` → Transformers `gemma-4-31b-it-qat-q4_0-unquantized` (the QAT weights before int4 rounding, about 62.6 GB). This is the closest trainable match to the served int4 model.
- It also hosts `keras/gemma4/gemma4_instruct_31b` (KerasHub, TPU-ready) and Flax `gemma-4-31b-it`.
- Public "LoRA" notebooks are demos and do not train the 31B on agent-length data:
  - the KerasHub one uses Gemma 2 at 1k tokens;
  - the QLoRA one uses Unsloth bnb-4bit on 2×T4 at 1k tokens.
- Our examples are 8k–18k tokens. Compute estimate for 31B LoRA at about 16k tokens per example, roughly 4·N·T = 2e15 FLOPs:
  - 4×L4 pipeline: about 40 s/example, so about 11 h wall per 1,000 examples (22 quota-h).
  - TPU v5e-8: about 3 s/example, so about 1 h per 1,000. **TPU first.**
- Plan:
  1. KerasHub Gemma4 on TPU v5e-8, preferably loading the HF QAT-unquantized weights; fall back to the Keras `gemma4_instruct_31b` preset.
  2. LoRA r=16 on q/k/v/o + gate/up/down, assistant-span loss masks from the verified template rendering, loss computed only at supervised positions (the 262k vocab makes full logits about 8.6 GB per 16k example).
  3. Export to PEFT safetensors: transpose Keras kernels, HF module names `base_model.model.model.language_model.layers.N...` (verify against vLLM's expected names).
  4. Run the six LoRA gates on 4×L4.
- A tiny proof-of-path run (10 examples, rank 8) comes before any real training.

**S3 training path: built and locally verified (8 Oct).**
- TPU type: the API shape name is `TpuV38`, but Kaggle's UI shows the session as **TPU v5e-8** (8 chips × 16 GB HBM). So the first estimate (about 3 s per 16k example, about 1 h per 1,000) may hold; the proof run measures it.
- Served architecture specifics:
  - full-attention layers (5, 11, …, 59) have head_dim 512, 4 KV heads and **no v_proj** (K=V);
  - module names `model.language_model.layers.N.{self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj}` (read from the served safetensors header via a range request).
- `tools/train/lora_keras.py`: **PEFT-layout LoRA** (A [r,in], B [out,r]) whose `kernel` property returns base + hf_to_keras(scale·B@A). Two reasons:
  - KerasHub's built-in LoRA is per-head (not exportable at r ≤ 128);
  - Gemma4's FFN uses `ops.matmul(x, layer.kernel)` directly (a "HOTFIX"), so `call` patches would skip the MLP.
- `tools/train/test_lora_tiny.py` on a tiny 6-layer Gemma4 (sliding + K=V layer), all pass:
  - 41 LoRA layers; B=0 gives an identical output;
  - 82 trainable variables, all LoRA (the trainable-order bug was found and fixed);
  - grads reach all FFN LoRA;
  - **export equals KerasHub's own HF exporter delta to 1.5e-8**.
- `tools/train/render_sft.py`: calls → token ids + loss mask with the verified template.
  - Supervision starts after `<|turn>model\n`, masks `<|tool_response>…<tool_response|>`, ends with `<turn|>`.
  - Proof set: 37 v2 runs, median 10.4k tokens, 37% supervised. **Proof only** (public tasks), never used for a shipped adapter.
  - To do: split runs at compaction points.
- `tools/train/build_tpu_notebook.py`, notebook `g4-tpu-proof`:
  - loads the QAT-unquantized HF weights text-only (config `gemma4_text` + prefix pinned to `model.language_model`), sharded (1×8 mesh), with decoder-block remat;
  - base-NLL correctness check on the model's own outputs;
  - memory and step time at 4k/8k/12k; 12 steps; PEFT export.
  - The cells were smoke-tested on CPU first (`smoke_tpu_cells.py`).

**TPU proof run 1 (8–9 Oct): load and correctness PASSED; training OOM.**
- Load: the 62.5 GB QAT-unquantized weights took **2,052 s** (34 min, reading from the Kaggle model mount). That leaves 7.15 GiB in use per chip; LoRA r=16 (410 layers) adds 0.46 GiB.
- **Base NLL on the model's own recorded outputs = 0.54** (4 examples at 4k: 1.02 / 0.00 / 0.68 / 0.45). Loading, the template and the masks are right. The 0.00 is an example with no supervised token in its first 4k.
- First train step at T=4096: **19.0 GB needed vs 15.75 GB HBM**. Arguments 8.5 GB (weights + LoRA + Adam), program 10.45 GB.
- The two largest allocations were full fp32 attention scores [32 heads, 4096, 4096] = 2 GB each, held on every chip.
  - Cause: KerasHub calls `ops.dot_product_attention`. Keras's TPU splash path needs a concrete mask, so under jit it falls back to XLA attention.
  - The heads were not split across chips, because q/k/v were sharded on d_model.
- Each eval call also recompiled (~12 min), because the supervised-position array changed length per example.
- **Fixes (run 2):**
  - (a) A notebook `ATTN` cell replaces `Gemma4TextAttention._compute_attention` with exact chunked attention: query chunks of 512 under `jax.checkpoint`, causal + `0 ≤ i−j < W` on sliding layers, GQA by repeat, heads sharded on `model`.
  - (b) Query and attention-output kernels are sharded on heads (32/8). K/V stay on d_model, because the 4 K=V heads can't split 8 ways.
  - (c) Decoder-block outputs are sharded on d_model, so the remat residuals cost T·d/8 per chip.
  - (d) Supervised positions are padded to P=T, giving one compile per bucket.
  - (e) No crash when no bucket fits; metrics are written after the probe.
  - `test_chunked_attn.py` on 8 virtual CPU devices: outputs equal KerasHub's to 1.8e-5 and LoRA grads to 2.9e-5 relative. An off-by-one window control is detected (3.8).
  - Estimated per-chip memory: about 11 GB at 8k and 12.5 GB at 16k. Run 2 probes buckets 8192 and 16384.

**Training base = the served int4 weights, not the QAT-unquantized bf16 (9 Oct).** Measured with byte-range reads of both checkpoints, `layers.0.self_attn.k_proj`:
- ‖served dequantized − QAT latent‖ / ‖QAT latent‖ = **6.7%**; only 11% of the values are identical.
- The served scales equal absmax/7.5 rounded to bf16 on 100% of groups, so the served model is a min-max int4 quantization of the QAT latent. The latent sits 0.19 grid steps from that grid on average.
- Re-quantizing the latent ourselves reproduces 98.8% of the int4 values, but the rest (rounding boundaries) leaves a 3.1% error. Not exact enough.
- **Decision:** load the served `gemma-4-31b-it-qat-w4a16-ct` checkpoint and dequantize it exactly in the loader (notebook `INT4` cell, `--base served`, the default).
  - Format: int4 stored +8, 8 nibbles per int32 low-first, group 32, bf16 scales. The nibble order was confirmed on the real tensor.
  - It also reads 23 GB instead of 62.5 GB.
  - `test_int4_load.py` checks that a tiny served-format checkpoint loads exactly (max diff 0; 41 dequantized, 44 plain).
- The 0.54 base NLL of run 1 was on the latent weights. On the served weights it should be at least as low, since the recordings came from the served model.

**Model facts verified from the served checkpoint's own files (`research/model_files`, 8 Oct):**
- `Gemma4ForConditionalGeneration`, **dense, not MoE** (`enable_moe_block: false`, `num_experts: null`).
- 60 layers, hidden size 5376, MLP 21504, 32 heads / 16 KV heads, head_dim 256.
- Sliding window 1024, with every 6th layer full attention. `final_logit_softcapping` 30; no attention soft-cap key.
- Vision tower present and unquantized (in the quant ignore list); no audio.
- int4 symmetric, group size 32, pack-quantized. 23.3 GB on disk, 5.96 GiB per GPU in vLLM.
- Generation defaults: temperature 1.0, top_k 64, top_p 0.95.
- **LoRA targets:** `q/k/v/o_proj` + `gate/up/down_proj` of the text layers; exclude `vision_tower`/`embed_vision`.
- **Train against the dequantized int4 values** (int × scale), which are exactly what vLLM multiplies with. Not the original bf16, and not an NF4 re-quantization.
- Research round 2 (#1) wrongly called this model MoE and gave wrong weight sizes. Its vLLM issue numbers are unverified. In any case the scorer's vLLM cannot be patched, so only what the scorer stack loads counts (forum: LoRA loads in wheelhouse v23+).

**Template round-trip gate (S2): PASSED in substance (8 Oct).**
- Re-rendering 200 recorded calls through `chat_template.jinja` matches vLLM's `prompt_tokens` to −1 token on 193/200, when:
  - the history `tool_calls[].function.arguments` are parsed from JSON strings to dicts (vLLM does this; as strings the counts are off by up to 127);
  - and `<bos>` is prepended.
- The remaining constant 1 token (probably the generation-prompt tail) gets pinned with vLLM `/tokenize` in S2.
- The rendering shows:
  - native call syntax: `<|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>`;
  - tool results: `<|tool_response>response:name{value:…}<tool_response|>`;
  - **thoughts of every step since the last user message are re-rendered** as `<|channel>thought…<channel|>`.
  - So SFT examples keep all in-turn thoughts in context, and the loss covers thought + call tokens of the assistant steps.

**Recording = rendering:** the L2 notebook now logs every request exactly as LiteLLM sends it to vLLM (messages, tools, params, response, latency, tokens) to `calls.jsonl.gz`. SFT examples are rendered from these records through the model's own chat template. Nothing is re-serialized by hand.

Template round-trip gate (S2): the token IDs from re-rendering a recorded call must equal the IDs vLLM served for it. Check with vLLM's `/tokenize` on the same messages.

**SFT recipe (accepted defaults):**
- Train on assistant tokens only. Tool results stay in the context with zero loss.
- **Zero loss on assistant turns whose tool call errored** (SWE-Lego error masking, +2 points reported). The model still sees the error and the recovery, but does not learn to produce the failing call.
- Per task, keep the **shortest** resolved trajectory that read a gold-patch file before editing: a cheap version of P2T's "shortest-above-floor" (reported up to +10.8 points, 15% fewer tokens). No LLM critic needed, because we have the gold patch.
- Keep about 15–25% of trajectories that contain an error followed by recovery. Shortest-path-only data makes brittle policies.
- Keep Gemma's thoughts exactly as generated, since they are on-policy and the scorer runs with thinking on. Do not rewrite them into summaries. Prefer the trajectory with less thinking text when there is a tie.
- LoRA r=16–32, alpha 32–64, all attention + MLP projections, lr 1e-4 to 2e-4 cosine, 2–3 epochs. Hundreds of verified trajectories are the right scale; quality beats volume (unverified synthetic data cost 4–6 points in APIGen).
- Drop any trajectory that uses `git log`/`git show` on future history, edits tests, or repeats a command 3 or more times.

**Accepted with conditions:**
- **Synthetic call-shape drills**, for example the `run_skill_script` file_path string or `edit_file` old_string fidelity: only if L2 shows a call-shape failure rate above ~5%. Drills with templated thoughts would teach an off-policy thinking style.
- **DPO** on resolved vs failed rollouts of the same task: a second-stage option after SFT, only if SFT gains plateau and pairs are plentiful.

**Rejected:**
- GRPO/PPO and on-policy RL: rollout cost is far beyond free compute.
- LLM step critics (SRFT, SWE-TRACE rubric agents): need a strong critic, and proprietary critics are disallowed.
- ORPO: weak SWE evidence.
- Pruning dead-end steps out of trajectories (DAG leaf pruning): the surviving thoughts still refer to the removed steps. Select naturally short trajectories instead.
- Turn-count curricula: our trajectories are at most ~28 calls.
- OTel/ATDP provenance layers and embedding-based tool mapping: enterprise tooling, not needed for one fixed harness.
- The "nine canonical tools" in the normalization paper are not our nine harness tools.
- Constrained decoding: the scorer controls serving.

**Research round 2 (prompts 1–4), accepted into the recipe:**
- **At most 2 successful trajectories per task**, preferring the fewest steps. This counters "easy-data bias", the likely cause of SWE-Gym's 15.3→8.7 drop.
- **At most 2 RFT rounds** while verification is outcome-only. Gains plateau after round 2.
- **Mask the loss on assistant turns that triggered a tool error.** Nebius RFT on Qwen2.5-72B with 6,548 filtered trajectories went 11.4→39.0 on Verified.
- **Mix on-policy with off-policy open-weight data (D3)**: pure on-policy stays inside the model's current skills.
- **Synthetic bugs:**
  - Cheap procedural AST mutations (+8.6 in SWE-smith) plus Gemma-written function rewrites (+9).
  - No LLM "please add a bug" (LM-Modify, +5.7 only).
  - Moderate difficulty beats hardest.
  - Issue text must not leak the failing test or its identifiers: scrub them with `ast`.
  - ≥12 repos for baseline transfer; returns scale with log(#repos). In our *own* generation notebooks we can install extra test deps (hypothesis, freezegun, pytest-mock) to widen the repo pool; the scorer is unaffected.
- **Convergence:**
  - Prompt-level levers are limited to an explicit plan plus budget awareness (get_status, skill outputs ending with "next step" hints).
  - Forced-edit fallbacks and plan re-injection need callbacks, which we do not have.
  - Teaching convergence is the LoRA's job: RFT on short trajectories.

**Caution recorded:** in SWE-Gym, adding more on-policy successes once *dropped* Lite from 15.3% to 8.7%. Every data addition is gated by a paired SELECT/CONFIRM result, never assumed to help.

**Throughput plan for D1:** the scorer runs tasks one at a time, but data generation can run 4–8 agents concurrently against one vLLM server, at a higher memory setting (0.92) only for data generation. Expected 3–5× more rollouts per GPU-hour; the exact gain will be measured. The L2 notebook prints the vLLM KV-cache size to size this.

**Scorer-wheel LoRA audit (8 Oct).** Source read from the competition wheelhouse's own `vllm-0.19.1` wheel, not from upstream.
- **Upstream v0.19.1 `Gemma4ForConditionalGeneration` does not declare `SupportsLoRA`; the scorer's patched wheel does** (`gemma4_mm.py:883`). So LoRA claims made from upstream source do not apply; only this wheel counts.
- Name mapping: `parse_fine_tuned_lora_name` strips `base_model.model.` and applies `hf_to_vllm_mapper` (`model.language_model.` → `language_model.model.`). Our PEFT keys land on `language_model.model.layers.N.{self_attn,mlp}.*`.
- Packing: `qkv_proj` ← q/k/v, `gate_up_proj` ← gate/up. A missing slice is packed as `None` and gets no delta. `o_proj`/`down_proj` are plain row-parallel LoRA.
- int4 base: `BaseLinearLayerWithLoRA.apply` runs the base layer's own `quant_method.apply` and then adds the punica LoRA delta. Compressed-tensors `weight_packed` is handled explicitly. TP4: the q/k/v LoRA B is sliced per KV head and rank. No structural blocker, but the empirical gate still decides.
- **Bug found and fixed: K=V layers.**
  - vLLM loads base `k_proj` into both the K and V slots of `qkv_proj` (`gemma4.py:1649-1658`).
  - KerasHub computes `V = value_norm(key_dense(x))`, so in training the k_proj LoRA moves V as well.
  - An adapter without `v_proj` on those 10 layers would therefore serve a different V than the one trained.
  - Fix: `export_peft` now writes the k_proj LoRA a second time as `v_proj` on K=V layers.
  - `test_lora_tiny.py` check 5 verifies this and the vLLM name mapping. `fix_kv_adapter.py` patches adapters exported before the fix (the queued `g4-tpu-proof` is one).

**Research round 4 (RESEARCH-PROMPTS-v4 #1, #2, plus a third report), checked against the scorer wheel and our 5 L2 runs (9 Oct):**
- **Our own data first.** Over 413 recorded `edit_file` calls:
  - 191 were malformed. **In all 191, `old_string` is missing and `new_string` is present**, and in 122 of those `new_string` itself contains quotes and parsed fine.
  - 133 well-formed edits contain literal `"` (17 triple-quoted).
  - Per task-run: 18 of 131 hit malformed edits, and 8 never produced a well-formed edit. Bogus keys come from regex/`Column(` text (`(?`, `r"(?P<url>`).
  - So the failure is specific to *reproducing existing file text* in `old_string`, not to quotes in general.
- **Refuted for our stack:**
  - "The vLLM regex `[^"]*` truncates every quoted value" (vLLM #39069). The server's `Gemma4ToolParser` uses the delimiter-aware `_parse_gemma4_args`. The regex `_parse_tool_arguments` lives only in the offline `gemma4_utils` helpers, and the 133 quoted edits survived.
  - "QAT puts embeddings on the int4 grid": served `embed_tokens` is BF16.
  - "Context amnesia: vLLM reads only `reasoning`, ADK sends `reasoning_content`." vLLM does read only `reasoning` (`chat_utils.py:1512`), but LiteLLM sends **both** keys in every recorded assistant message (2,310/2,310), and our template round-trip matches with thoughts included.
  - "`skip_special_tokens` leaks reasoning" and "`call:` needs leading whitespace" (#54256): the server regex is `<\|tool_call>call:`, and 2,474 recorded responses each had exactly one parsed tool call with separate reasoning.
  - "ADK needs `durable_workflow`/MongoDB": not our harness. "Group-32 asymmetric": the config says symmetric.
- **Rejected:**
  - Base64-encoded edit payloads: the model can't encode code mentally with any reliability, and `new_string` is not the failing argument.
  - Greedy decoding: it conflicts with Google's defaults (temperature 1.0, top_k 64, top_p 0.95) and with report 2's Kaggle ablation.
  - A fixed Agentless pipeline: needs callbacks. Our `locate` + `verify` skills are the skill-level version.
  - A BATS budget header: tool outputs can't be intercepted.
- **Adopted as experiments:**
  1. **A line-anchored edit skill**, the "hashline"/AST-edit idea, with the direction confirmed by our data. It replaces lines start..end with `new_text`, with no `old_string`. It refuses and reverts if a `.py` file no longer compiles, and echoes a numbered before/after region so miscounted lines are visible. Offered as the fallback after a malformed `edit_file`, since 8/131 task-runs never got a single edit through. Requires a paired L2 run on SELECT.
  2. Temperature 1.0 / top_k 64. Report 2 cites a Kaggle ablation (51/129 best at 1.0, unverified); this was already queued as a paired test.
  - **The skill set must be final before the D1 rollouts**, because SFT data must be on-policy for the shipped tools.

**9 Oct (afternoon): training path rebuilt, harness facts, and the 10 Oct schedule.**
- **TPU run 3** (int4 base): load 18 min; base NLL **0.33** (latent was 0.54), confirming the served weights match the recordings. The eval compile took 27 min for 60 unrolled blocks, then the kernel died while compiling the train step (host RAM; no HBM error).
- **Layer-wise step** (notebook `LAYERWISE` cell):
  - one sliding block and one full block are jitted (forward, plus backward via `jax.vjp` with recompute) and reused for all 60 layers in a Python loop;
  - the LoRA/frozen split is mapped by variable identity, because `add_lora` freezes the block itself;
  - LoRA values are pinned to their original sharding after each optimizer step, so nothing recompiles.
  - `test_layerwise.py` on 8 virtual devices: loss identical (diff 0.0), all 164 LoRA grads within 1.2e-6, exactly 2 compiled programs per direction for 12 layers, loss falls after a step.
  - Host RAM is logged every 2 minutes. **TPU run 4** pushed with this.
- **Harness compaction** (ADK `EventsCompactionConfig`, about 14k tokens) fires in **29/38** tasks, about twice each.
  - The harness asks Gemma for a summary, and the next request **replaces the issue with "For context: [model] said: <summary>"** (10,153 → 1,417 chars).
  - Agent lever (v6 idea): smaller tool outputs delay compaction.
  - SFT lever: `render_sft.py` now drops summary calls and splits each run into segments at compactions. One example per segment, supervising only that segment's new steps across all model turns (a harness nudge after a text-only reply starts a second model turn). Harness-error steps get zero loss.
  - Segments whose token steps do not align one-to-one with messages are dropped (rare template corner cases).
  - `test_render_segments.py` passes on v2/v3. On v2 resolved runs: 27 segments, 346 steps, 91 error steps masked, 1 misaligned dropped.
- **Context budget** (`tools/context_budget.py`, v2 run): `read_file` is **67.7%** of all tool-output characters (median 1.8k, p90 5.2k per call); run_command 21%, edit_file 5%, locate 4%, verify 1%.
  - v6 candidate: read only the reported function's line range (≤ ~60 lines). This should delay compaction, which replaces the issue with a summary.
- **Multi-arm eval** (`build_eval_notebook.py --arms a=dir,b=dir --fast-kv`): one vLLM load, arms interleaved per task, a paired summary at the end. Smoke on Kaggle CPU gold mode: 12/12, 0 crashes.
- **Scheduled for the 10 Oct reset** (`tools/schedule_gpu_runs.py`, detached, log `research/gpu_schedule_10oct.log`):
  1. `g4-l2-arms-v2v4v5`: v2 / v4 (edit-lines) / v5 (+ /tmp heredoc rule), 38 SELECT tasks, par 3, fp8 KV. About 7 quota-h.
  2. `g4-rollout-v5-r1`: v5 on 396 synthetic tasks, par 4: round-1 SFT data. About 16 quota-h.

**LoRA gate PASSED on the scorer stack (9 Oct, `g4-pilot-lora-gate` v3; vLLM 0.19.1 wheelhouse build, TP4, w4a16).**
- Three synthetic adapters in our exact export layout (r=8, 420 modules, K=V layers with a `v_proj` copy) were mounted through the harness's own `discover_adapters` and served as `gate_rand`, `gate_zero`, `gate_kvv`.
- First-token log-probs at temperature 0 against the base:

| Adapter | Max log-prob diff | Meaning |
|---|---|---|
| gate_zero (B=0) | **0.0** | Exact control: LoRA plumbing adds nothing by itself |
| gate_rand | **2.5** | Adapters are applied |
| gate_kvv (only K=V-layer v_proj ≠ 0) | **0.5** | vLLM applies the duplicated v_proj, so the K=V export fix is live |

- KV cache with LoRA at 0.92 util + fp8: **78,064 tokens** (scorer 0.80 + bf16: ~36.7k, measured on 8 Oct).
- The swegemma-0.2.11 registry fallback worked on GPU (smoke call OK).
- The rollout path then died in the ISSUES cell (`re` undefined; it had never run on GPU). Fixed. `tools/lint_notebook.py` now gates every push: each cell may only use names defined by it or earlier cells (pyflakes on cells 0..k). Both builders refuse to push on lint failure.

**Harness update: wheelhouse re-published 9 Oct 14:43 UTC (swegemma 0.2.7 → 0.2.11, adk_submission 0.2.12 → 0.2.13; vLLM and google-adk unchanged).**
- `swegemma.models.discovery` and `swegemma.models.registry` are gone. The REAL_MODEL cell and `compile_gate.py` now fall back to `adk_submission.discovery.discover_declared_models` and build the same binding: alias → `openai/<served>`, adapters → `openai/<name>`. Tested locally on the new wheels; all bundles compile; the v4 zip is unchanged.
- New `ToolErrorPlugin`: tool exceptions come back as `{"status": "error", "error_type", "error"}` instead of killing the task. A one-element-list `file_path` for skills is now coerced.
- **The initial prompt now carries a pruned workspace tree** (`find -maxdepth 3`, ≤200 lines; docs/tests/examples pruned). The model sees the layout without a call, but the prompt is longer, so compaction may come sooner.
- Results from 8 Oct (old harness) are not directly comparable. The 10 Oct paired run puts all arms on the new harness.

**Round-1 runbook (RFT on Gemma's own solved synthetic runs).**
1. Rollouts: `g4-rollout-v5-r1` (scheduled). Then download its `calls.jsonl.gz` and `rows.jsonl`.
2. Render: `python tools/train/render_sft.py --calls <calls> --rows <rows> --out research/sft/r1.jsonl --only-resolved --max-tokens 16384`. This gives segments, error-step masking and drops misaligned segments.
3. Publish: `python tools/train/publish_sft.py g4-sft-r1 research/sft/r1.jsonl`.
4. Train on TPU: `python tools/train/build_tpu_notebook.py --slug g4-tpu-r1 --data munalsingh/g4-sft-r1 --data-file r1.jsonl --rank 32 --alpha 64 --lr 2e-4 --epochs 2 --no-probe --buckets 8192,16384 --hours 8 --push`. That means the served int4 base, layer-wise step, warmup + cosine, and a PEFT export with K=V v_proj.
5. Gate and paired test on 4×L4 (vLLM load, logits change, KV size, v5 vs v5+LoRA on SELECT). Ship only on a paired gain.

**Public open-weight trajectory datasets (D3), measured 9 Oct (`tools/traj/profile_traj.py`).**
- Rules: external data and models are allowed if public and free (section 6a/6b). Nebius SWE-rebench-OpenHands (Qwen3-Coder-480B) and NVIDIA SWE-Hero are both CC-BY-4.0.
- **They do not fit our harness as whole trajectories.**
  - Nebius: of 32,161 resolved, 189 have ≤28 tool calls that map onto our tools (think/task_tracker folded into thoughts), and only **11** of those fit ~24k tokens. The median is 61 calls.
  - NVIDIA shard 0: 3 of 2,500 at ≤28 calls, and **0** within 24k tokens.
- `nebius/SWE-agent-trajectories` is short (31 steps, 8.4k tokens) but was made by fine-tuned Llama-3 agents: weaker than Gemma 4, and Llama's license restricts training other models on its outputs. **Rejected.**
- What remains usable from the Qwen3-Coder sets is **step-level edit drills**: 339k `str_replace` edits, many quote-heavy, from strong resolved runs. Each becomes a short example: issue, then our `read_file` of the region in our JSON format, then the correct `edit_file`. This targets the measured `old_string` failure (14% of task-runs, past the 5% gate for call-shape drills). It is a supplement only; the full-flow data stays D1 (Gemma's own rollouts).
- **Our own runs:** `write_file` to /tmp is refused ("Path traversal detected") in 31–34 calls per run, about 80% of tasks, because the prompt says to put scratch scripts in /tmp. v5 fix: create scratch files with `run_command` + heredoc into /tmp.

**Research round 3 (RESEARCH-PROMPTS-v3), verdicts (8 Oct):**
- **#1 Long-sequence LoRA on TPU v5e-8.**
  - The reported GQA `IndivisibleError` comes from sharding the head axis 8 ways. Our LayoutMap shards the hidden/model axis, so it does not apply.
  - The MaxText context-parallel and int8-frozen-weight configs are unverified for Gemma4. They are a fallback only if the proof run OOMs at 8k.
  - The proof run's bucket table (4k/8k/12k memory and step time) decides the max example length.
- **#2 vLLM LoRA serving.**
  - Names and mapping: confirmed by the wheel audit above.
  - "Broken with w4a16 + TP4": not supported by the wheel source. It stays a gate (load + logits change), not an assumption.
  - "Silently inert adapter": this is why gate 2 (logits change against the base) exists.
  - KV-cache cost of about 0.76×: already inside our measured 36,720 tokens, because L2 ran with `enable_lora=True`.
- **#3 Small-data agent SFT hyper-parameters.** Adopted:
  - resolved-only data, at most 2 trajectories per task;
  - **no packing** (one trajectory per sequence; the attention masks of different trajectories must not mix);
  - 2–3 epochs, with the checkpoint chosen by SELECT resolve rate;
  - LoRA lr 1e-4 to 2e-4 (5e-4 is the upper bound);
  - **rank 32** for the real run (16 was the proof; adapter memory is negligible next to the 62 GB base; the scorer allows up to 128), alpha = 2r, all seven projections.
  - Rejected: "reasoning digests", because the scorer's context is fixed and thoughts must stay as generated; and full-parameter SFT, which does not fit on the free hardware.

## 10. Risks

- **The scorer differs from the public wheel** (hosts patch live): design for both behaviours, re-read the wheelhouse each week.
- **12 h overrun errors the whole run**: budgets carry a 15% margin, re-fitted from L2 timing.
- **Private-repo domain shift**: HOLDOUT from other repos; no fastapi-specific prompt rules.
- **Kaggle GPU queues (4–24 h)**: queue overnight; L0/L1 gates keep GPU runs rare and meaningful.
- **LoRA KV cost (0.76×)**: an adapter must beat that context loss; gate 5 checks it.
