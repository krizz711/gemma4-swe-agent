# Experiment results, negative results included

31 Oct 2026. Completed experiments only. Parked or queued work is listed separately at the end. Sources:
submissions/LEDGER.md (dated entries) and the archived runs in C:/dev/g4-rollouts. Local scores are solves on the
named task set; leaderboard scores are k of 58 public tasks from one draw (identical zips swing 3-5 tasks).

## Scaffold and prompt variants (local, paired against the base of the day)

| Date | Experiment | Local result | Leaderboard | Verdict |
|---|---|---|---|---|
| 8 Oct | v1 (verify skill) vs v1b (thinking 2048) | 16/38 each; no time saved | - | Kept 4096 then; 2048 since v7 |
| 8 Oct | v2 (verify v2) | 19/38 (+3/-0) | v2-submit 7 | Local gain did not show on the leaderboard |
| 10 Oct | cf, v6, bf18, v2s (38 tasks) | cf 20, v6 19, bf18 18, v2s 18 | cf 10, then 9 | cf adopted as the leaderboard reference |
| 10-11 Oct | v7b (edits only through edit-lines) vs cf | 7 vs 6 of 27 (+2/-1) | - | Kept: edit_file lost old_string in 40% of calls |
| 11 Oct | v8 (title-only experiment mode) vs v7b | exam 8 vs 5, focused 9 vs 8 | v8 8 | Promoted locally; leaderboard 8 |
| 12 Oct | v8c (include_thoughts false) | net +2/-4 | - | **Negative**: old thoughts matter |
| 12 Oct | v9 (notes file, event-triggered edit rules) | focused 8 vs 7 | - | **Null**: rules not followed |
| 13 Oct | v10-gate (no run_command, edit-now gate) | 6 vs 7 and 6 vs 7 | - | **Negative**: 19-28% of skill calls lost skill_name |
| 17 Oct | v11 (v8 minus verify) | 76 vs 76 of 196 (98 tasks x 2) | v11 9 | Equal to v8; became the base |
| 23-24 Oct | X1: t1k, r60, loc vs v11 (50 tasks) | 18, 18, 15 vs 19 | - | **Null / negative** |
| 24 Oct | X2: t1kr60, rep1, s1 vs v11 (75 tasks) | 32, 31, 29 vs 28 | t1kr60 8 | Did not replicate in X3 (35 vs 36) |
| 25 Oct | X3: fast vs v11 (101 tasks) | 40 vs 36 (+10/-6) | fast 5 | Cut no-edit runs (30% → 22%) but turned them mostly into wrong fixes; leaderboard lowest |
| 28 Oct | v14-tools (context skill, edit-lines with checks) vs v11 | try A 19 vs 16; try B (26 hard + upper-mid) 7 vs 7 | - | **Failed its pre-registered gate**: the hard-task win (4-0) did not replicate |
| 28 Oct | v15 (v11 + empty-text delete fix) | - | 8 | Fix confirmed in ADK; effect too small to see on the leaderboard |
| 29 Oct | cf-t1 (cf at temperature 1.0) | - | 9 | Byte-identical to the rank-3 team's v24, which drew 14 |
| 30 Oct | Temperature test: cf vs cf-t1, 44 hard tasks, paired | cf 19, cf-t1 17; timeouts 6 vs 12; hard 4 vs 2, medium 7 vs 6 | - | **Negative**: no gain, twice the timeouts. Gate: no difference |
| 30 Oct | cf on the 26 hard + upper-mid tasks (from the temperature test) | cf 12/26 (46%) vs v11 30/104 (29%) and v14 17/52 (33%) across sessions | - | cf is the champion candidate on hard tasks; paired confirmation pending |

## Training (LoRA)

| Date | Adapter | Result | Verdict |
|---|---|---|---|
| 11 Oct | Round 1: self-RFT on easy mutation tasks | base 4, e1 4, final 4 of 20 | **No effect** |
| 14 Oct | Round 2: self-trained on 170 own solved trajectories | exam 5 and 6 vs 7 | **Negative**; leaderboard run timed out (12 h) |
| 20 Oct | A1 (per-step teacher), A2 (+2,000 DeepSeek conversations) | 98 tasks: v11 38, A2 37 (+5/-6), A1 31 (+2/-9) | **Negative**; A2 on the leaderboard: 7 |
| 22 Oct | A3 (DeepSeek whole runs) | 36.25 vs 40 (98-task mean) | **Negative**; leaderboard 8 |
| 28 Oct | RFT1, RFT2, RFT3, DPO1 (38 medium tasks x 2) | v11 36; RFT2 33, RFT3 32, RFT1 32, DPO1 31 | **Negative**, even at equal serving speed |

## Diagnostics (measurements, not interventions)

- **Where time goes (28 Oct):**
  - generation is 97% of wall time;
  - harness summaries take about 10.5% of model time (1.18 per run, 34 s each);
  - a LoRA-enabled server costs about 16% per token;
  - broken skill calls: 2.2% of model time (v11) to 4.0% (v14), copied 64% of the time once one is in the history.
- **Reading before the first edit (28 Oct):**
  - 13% discovery, 50% after seeing the eventual region, 37% in runs that never edit;
  - 40% re-reads;
  - first sight of the region at call 3, first edit at call 14.
- **Edit paths (29 Oct):** `edit_file` breaks as often as edit-lines on hard tasks (25% vs 26% of edit attempts) and
  cascades more (89% vs 71%).
- **Leaderboard-family pooling (30 Oct):** cf at temperature 0.2 draws 11, 10, 9; at 1.0 draws 14, 9. The family's
  true score is about 10-11 of 58.
- **Failure taxonomy (30 Oct; tools/research_loop, ROOT_CAUSE_ANALYSIS.md), hard-task failures:**
  - no commit after seeing the fix region 41%, localization 24%, fix quality 24%, incomplete or broken 12%;
  - title-like issues are 65% of hard runs and solve 7%, against 16% for described issues;
  - forced commitment converts no-commit runs mostly into wrong fixes.
- **E1 replay (31 Oct; g4-e1-replay, tools/research_loop/e1_analyze.py), what kind of wrong our wrong patches are:**
  - The official grader runs on CPU: gold patches resolve 96/96, with 0 crashes.
  - Replaying recorded edits is faithful for only some runs: 9 of 28 recorded-resolved runs reproduce the exact
    patch length, and 12 of 28 resolve again. So 180 of 275 failed replays are excluded, and the remaining 95 are a
    biased sample (simpler edits replay more faithfully).
  - Of the 95 valid failed replays:
    - new behaviour wrong or missing: 47%;
    - existing tests break while the new tests pass: 20% (35% on design-split hard tasks);
    - both at once: 19%;
    - incomplete multi-file change: 7%;
    - environment: 6%.
  - Gemma's own check had passed in 30 of the 45 "new behaviour wrong" failures and 8 of the 19 regression-only ones.
  - Regressions (39% of valid failures) are what the check skill's REGRESS part targets. That is evidence for running
    W1, not a result of it.

## Parked or queued (not results)

- cf leaderboard draw 3: submitted 30 Oct, pending.
- TPU examiner v3: the public-task half failed in sandbox setup (a bug in our notebook). The FreshSWE half ran
  (181/240), but its fidelity against GPU is unproven.
