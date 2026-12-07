# Research sweep, 17 Oct 2026: forum, public notebooks, ended competitions

Sources read:
- **Forum:** all 216 topics re-dumped (40 new since 11 Oct). The local dump is gitignored.
- **Public notebooks:** the 22 most relevant of 217, chosen from ~90 new or re-run since 7 Oct.
- **Konwinski Prize:** 1st to 5th and 8th place writeups.
- **AIMO-3:** 1st, 2nd, 3rd and 37th place writeups.
- **Leaderboard:** the full public leaderboard.

Everything below is paraphrased. Claims marked *(author)* are single-draw or self-reported and were not reproduced by us.

## 1. Facts that change our plan

1. **Smaller models are allowed** (host, topic 748287, 11 Oct): `gemma-4-12b-it-qat-w4a16-ct`, `-e4b-`, `-e2b-`.
   - Conditions are unchanged: 4×L4, 12 h, the same per-task budgets.
   - Every agent in a bundle must use the same variant, but each may carry its own LoRA.
   - The 12B needs `--hf-overrides {"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}`. The scorer already has it, and the vision_embedder load bug is fixed in the latest wheelhouse.
   - One participant measured **about 67 tok/s single-sequence for the 12B against about 35 for the 31B**. A LoRA's decode cost would then be affordable.
   - The 12B is much weaker. In Konwinski Prize 2nd place, going from a 14B to a 32B model was a large jump.
   - Unknown until measured: where 12B (base and adapted) sits against the 31B on our exam set.
2. **LoRA serving on the scorer** (host, topic 749191):
   - The scorer uses the Getting Started configuration, including `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`. LoRA submissions up to rank 64 have scored.
   - With `--enable-lora`, CUDA graphs are captured twice, and the KV cache drops to **about 27.7K tokens** at util 0.80 (Nir Aberman; 45K without LoRA).
   - Our recorded prompts peak at about 19K (p95 14.3K, because compaction fires at 14,336), so a single request still fits. The KV cache is **not** what timed out our LoRA run. The decode overhead is.
   - Michi Yamamoto found the same independently: an identical bundle scored 0.15 without its r16 adapter and "exceeded the allowed runtime" with it.
   - DECEM measured LoRA at about 11% slower decode; our G0 measured 1.28-1.43× decode time.
   - **So the adapter arm needs its own, tighter time budget, and the runtime projection is a hard gate, not a footnote.**
3. **How hidden tasks were filtered** (host, topic 748428):
   - Tests fail before the gold patch and pass after.
   - Repositories vary in size and domain.
   - Only tasks that **a strong commercial model with a simple configuration solved, or failed by one assertion,** were kept.
   - The hidden set is therefore "frontier-agent-solvable". That is the same population as teacher-resolved SWE-rebench tasks, so it supports distillation from a strong teacher.
4. **Scorer details confirmed or changed since 11 Oct:**
   - `eval_config.yaml` applies only to the agent phase. The scoring pytest has its own 300 s timeout.
   - Queue time does not count toward the 12 h.
   - Wheelhouse 29-31 changes:
     - an error no longer discards the patch;
     - an unknown tool name returns a tool error;
     - test and test-config edits are stripped from every patch;
     - a default `thinking_budget: 4096` is merged into every agent, and only `thinking_budget: 0` turns thinking off.
   - Compaction at 14,336 tokens: a participant's answer; the host has not answered, but it is consistent with our recorded prompt lengths.
5. **Training on other models' outputs:** the host ruled (742807) that it is fine as long as the model's licence terms are followed. Qwen3-Coder (Apache 2.0) plus the nebius trajectories (CC-BY-4.0) are fine. Claude/GPT outputs are not (their terms forbid it); thread 749585 is still unanswered by the host.

## 2. Our +1-token render mismatch: solved on CPU

A public study (dmitriigluzdov, "Task Soundness, Serving and Evaluation", appendix A) said its renderer matched the served prompt only after two fixes:
- the `reasoning` field, which we already have via as_sent;
- **wrapping string contents as text parts**, which vLLM does for this template.

I tested it on our own recordings (`render_offset.py` and `render_diff.py` in the session scratchpad):

| Rendering | exam_v10_v8 (300 calls) | rollout-v8-r2 (400 calls) |
|---|---|---|
| contents as strings (what render_sft / assemble_sft do now) | 289 at −1 | 378 at −1 |
| contents wrapped as `[{"type":"text","text":…}]` | **289 exact** | **378 exact** |

- The other 11 and 22 calls are summarizer calls with no tools, plus one +109 outlier. They are not render errors.
- **The token:** only the system message differs. With parts, the template puts a space between the system text and the first `<|tool>declaration` ("…if needed. <|tool>declaration…"). With a plain string it does not.
- **Effect:**
  - Every training example we render today differs from what the model sees at inference by one token, at the system/tools boundary.
  - It is small, but it is a real train/inference mismatch, and the fix is one line.
  - `server_tokens()` in Stage B tokenizes on the server, so the prefill contexts are already right.
  - diag3's VERIFY cell should show exactly this first difference. Use it to confirm.
- **Fix, after diag3 confirms:**
  - wrap string contents as text parts in `render_sft`, `assemble_sft.render` and `render_check`, and in Stage B's `local_tokens`;
  - then update the frozen regression mask; every mask shifts by one position after the system block.

## 3. Training data checks prompted by the sweep

- **Compaction:** only 18 of 1000 converted_v11 conversations render longer than 14,336 tokens (median 8.2K, p90 11.1K). Almost all teacher examples live in the no-compaction regime the model will actually be in.
- **Public evidence on LoRA SFT is negative so far.**
  - dmitriigluzdov trained r16 on 23 tasks' own traces (412 turns, 30 steps). NLL fell 27%, but the adapter resolved **2/32 runs against 4/32 for the base**.
  - No public notebook shows a LoRA gain.
  - This matches our own self-RFT nulls and supports our gate: resolution on held-out tasks, never loss.
- **What fails, from 692 public local runs** (dmitriigluzdov's dataset, counted by leoprovorov):
  - 28% of runs ended with no patch at all. These were context overflow (75, all empty), timeouts with no edit (52), and stopping without an edit (53).
  - Thinking-on runs that finished within 14 calls resolved 52%; runs that went on to 15-20 calls resolved 5%.
  - This is the same edit-hazard curve we measured.
- **Forcing early edits mostly creates wrong edits in the right file** (kimdonggyu1255, topic 749198):
  - Under Budget-Fit, of 65 unsolved tasks, 51 had an applied edit, and 42 of those touched a file the reference patch changes.
  - **The bottleneck is edit correctness, not localization.** This is the strongest public argument for distilling teacher edits rather than adding more prompt rules.

## 4. Leaderboard (17 Oct, 3,025 teams)

Scores are floor(k/58) to two decimals.

| Score | Tasks | Teams | Ranks |
|---|---|---|---|
| 0.24 | 14 | 2 | 1-2 |
| 0.22 | 13 | 27 | 3-29 (gold cut ≈ rank 16) |
| 0.20 | 12 | 92 | 30-121 |
| 0.18 | 11 | 315 | 122-436 (silver cut ≈ rank 151, bronze ≈ 302) |
| **0.17** | **10** | 391 | 437-827 |

- One more public task puts us in the band holding both the silver and bronze cuts. Two more (0.20) is solidly silver.
- A single draw is ±0.08 (forum consensus; a byte-identical archive scored 0.12 / 0.10 / 0.06).
- The private half decides the result.
- The public recipe has converged: one agent, contract-first, about 8 min / 28 calls / 240 s, thinking on.
  - The "0.22" and "0.24" titles are single author draws.
  - honghanhhh's "LB 0.24" bundle is the parent of our cf.
  - flexonafft's budget-aware v2 *(author 0.22)* tied Budget-Fit in a 31-task paired screen (9 vs 9).

## 5. Lessons from ended competitions

**Konwinski Prize** (2025, offline SWE-bench on Kaggle, open models of 14-70B; wrong answers were penalised):
- Every top solution was an **Agentless-style pipeline**, not a free agent.
- The component the winners called most important was **reproduction tests**:
  - generated with context from the repo's existing tests (their imports, classes, call patterns);
  - kept only if they reproduce the issue;
  - used to accept or reject candidate patches.
- Further points:
  - **SEARCH/REPLACE (or git-conflict-marker) edits instead of raw diffs** gave many more valid patches. Our edit-lines skill is the same idea.
  - Several candidates per issue (one greedy, the rest sampled), then selection. Greedy at every step for stability.
  - **Regex traceback parsing** gives the exact file and line when the issue has a traceback.
  - "If the model does not find the right files at the start, little else helps." Giving it every ground-truth file barely helped.
  - Reasoning models did not beat Qwen2.5-Coder-32B. 14B to 32B was a big jump.
  - Time control: a global guard plus a per-issue guard.
- **What carries over:**
  - Our teacher demos already include a repro script run before and after the fix, our version of the winners' reproduction-test check.
  - Parallel candidates are not available to us: ADK 1.36's ParallelAgent with tools is broken (topic 748287), and the host won't migrate to v2.
  - Skipping is irrelevant here, because there is no penalty and an empty diff scores zero.

**AIMO-3** (2026):
- The top 3 did **no fine-tuning**. The gains came from inference engineering:
  - prompts written from error analysis of many full traces (the 3rd-place team categorised 1,120 traces with a stronger model);
  - parallel samples with weighted voting;
  - adaptive time allocation with early stopping.
- **Their warning matches ours:** tuning on the ~10 problems that flip between runs overfits. They validated on problems outside the reference set.

## 6. Leads worth a decision (not yet acted on)

1. **12B arm.** One paired run of the 12B on the exam set (v11 prompt, base) tells us whether "12B + adapter + more time" is a real option. Pursue only if 12B base is within about 2 tasks of 31B v8.
2. **TPU rollouts.** sauravbellam's T1/T2 notebooks (unrun publicly):
   - they serve the unquantized QAT 31B with vllm-tpu 0.31.0 on TPU v5e-8, behind the real harness;
   - this would give v11 Gemma rollouts, for a larger rehearsal set, on TPU quota instead of GPU;
   - the cost is a custom wheelhouse and tens of minutes of XLA compilation.
3. **Test-only dependencies.** kevindiazcordova installs `inline-snapshot` and `dirty-equals` in the subprocess sandbox, raising gold-resolvable public tasks from 74 to 105 of 129. This is relevant if we ever grade on the public tasks again.
4. **Render fix** (section 2): apply after diag3 confirms.

## Sources

Forum topics:
- 748287 (new models)
- 749191, 749528 (LoRA serving)
- 748428 (task filtering, sandbox)
- 748584 (compaction)
- 748443, 748618, 749597 (time limits)
- 749198 (edit timing)
- 748756 (training data)
- 742807 (distillation rules)

Public notebooks:
- dmitriigluzdov: task-soundness-serving-and-evaluation; public-agent-ideas-and-evidence
- hitarthjain0: what-took-lb-0-12-0-24
- zhukovoleksiy: walkthrough-findings-submission
- leoprovorov: single-agent-anytime-patch
- flexonafft: budget-aware-coding-agent-v2
- kevindiazcordova: validated-oracle-trajectories
- sauravbellam: tpu-t1, tpu-t2
- denpugovkin: offline-qlora

Konwinski Prize topics: 568884, 568888, 568799, 597207, 596181, 596375, 590920.

AIMO-3 topics: 703222, 702423, 702479, 700274.
