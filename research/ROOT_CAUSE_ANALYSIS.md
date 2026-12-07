# Root-cause analysis: why our Gemma 4 agent sits at 0.13-0.17

30 Oct 2026. Evidence base: 5,263 archived agent runs from 45 notebooks (C:/dev/g4-rollouts), 4,980 of them on tasks
whose gold patch we hold (the competition's 129 public tasks plus our synthetic / rebench / PR-mirror / FreshSWE
tasks), 12 scored leaderboard draws of ours and 2 of the rank-3 team's byte-identical bundles. Every number below is
reproducible with `tools/research_loop/` (normalize.py -> classify.py -> cuts.py) and the tools named in each section.
Nothing here comes from a queued or unfinished run.

## Answers first

1. **Why we are stuck at 0.13-0.17.** Every bundle we have shipped shares the same weakness. On hard tasks, where the
   issue does not pin down the expected behaviour, Gemma finds the right code within 3 tool calls and then cannot
   decide what the fix should do. It either loops until the budget ends, or commits a guess that its own check
   confirms and the hidden test rejects. Our interventions moved runs between those two failure modes. They did not
   turn them into solves. A single leaderboard draw swings 3-5 tasks (the same files drew 0.24 for the rank-3 team and
   0.15 for us), which hid this behind noise.
2. **The biggest bottleneck: not knowing the intended behaviour (requirement inference).** It shows up as "saw the fix
   region, never edited", 41% of hard-task failures.
3. **The cause is understanding and reasoning, amplified by the budget.** Localization is secondary (about 24% of
   hard failures, mostly an edit in the wrong file). Implementation errors that break the code are rare (2.7%). Harness
   costs are real but are amplifiers, not causes: summaries take about 10% of model time, and broken tool calls 2-4%.
4. **What can be fixed without training:** the wasted budget inside the loops (9.3 re-reads of the same region per
   stuck run), part of the verification gap, and multi-file completeness. Intent inference itself cannot be bought
   with a prompt.
5. **Published evidence:** online trajectory monitoring with diagnostic messages, +6.9-23.5% on problematic instances
   (Graphectory, OOPSLA 2026); tests used as patch filters double precision (SWT-Bench, NeurIPS 2024); underspecification
   is the dominant loss and is hard for models to even detect (Ambig-SWE, 2025). Details are in LITERATURE_REVIEW.md.
6. **What architecture could do better:** the same single agent with a stall-aware verification discipline.
   Multi-agent and retrieval architectures attack weaknesses we do not have, or need features the scorer does not
   support (parallel agents, callbacks). See ARCHITECTURE_PROPOSALS.md.
7. **The smallest decisive experiment:** E1, a CPU-only patch replay. It applies every recorded failed patch to its task
   and runs the gold FAIL_TO_PASS and PASS_TO_PASS tests, separating "wrong new behaviour" from "broke existing
   behaviour". It costs no GPU quota and decides whether pre-submit regression checks are worth building. E2, a
   stall-point replay, decides whether a loop monitor converts stuck runs into solves or only into wrong fixes. See
   EXPERIMENT_ROADMAP.md.

## 1. Where the leaderboard really stands

| Bundle family | Draws (k of 58) | Mean |
|---|---|---|
| cf at temperature 0.2 (= rank-3 team's v19, byte-identical) | 11 (theirs), 10, 9 | 10.0 |
| cf at temperature 1.0 (= rank-3 team's v24, byte-identical) | 14 (theirs), 9 | 11.5 |
| v11 / v15 (edit-lines line) | 9, 8 | 8.5 |
| v8, x2, budget-aware, A3 | 8 each | 8.0 |
| A2, v2 | 7 each | 7.0 |
| x3 | 5 | 5.0 |

- No bundle is separable from cf by leaderboard draws.
- The rank-3 team's "0.24 recipe" is our cf-t1 file for file, and drew 0.15 for us.
- With the better of two private picks, a true 10-11 of 58 gives about 58-73% for bronze (tools/medal_odds.py,
  28 Oct leaderboard).

## 2. Failure taxonomy (tools/research_loop/classify.py)

Each failed run with a known gold patch gets one primary category. The "fix region" is the gold hunks ±15 lines in
base-commit coordinates. Hard = solved at most 30% of the time across all other archives' runs of that task; it is
our best stand-in for the leaderboard (the v11 line solves 18% there, about its leaderboard rate).

| Category | All failures (2,963) | Hard failures (1,689) | v11 line, hard |
|---|---|---|---|
| C1 saw the fix region, never edited | 37.7% | **40.8%** | 41% |
| B1 never opened a gold file, no edit | 5.9% | 8.8% | 6% |
| B2 opened a gold file, not the region, no edit | 0.1% | 0.2% | - |
| B3 edited only wrong files | 7.8% | 10.4% | 8% |
| B4 right file, wrong region | 6.0% | 4.4% | 7% |
| D1 patch breaks test collection | 2.5% | 2.7% | 2% |
| D2 right region, missed other gold files | 12.3% | 8.8% | 8% |
| D3 right region, wrong fix | 25.4% | 20.7% | 28% |
| DX right file, region unknown (file-level edit tools) | 2.2% | 3.2% | 0% |

Grouped on hard tasks: planning symptom (no commit) 41%, localization 24%, fix quality 24%, incomplete or broken
implementation 12%. Sandbox failures (F0) do not appear: runs that crashed before any model call left no trajectory.

Validity checks:
- Solved runs read the fix region before editing 99% of the time, so the proximity rule finds real fix regions.
- The rules pass 11 unit cases (tools/research_loop/test_classify.py).

## 3. Root causes, separated from symptoms

### RC1: requirement inference on underspecified issues (primary)

- **Issue style dominates difficulty.** 65% of our hard-task runs face a title-like issue (under 25 words once links
  are removed). Those solve 7%, against 16% for described issues. Across all tasks: 24% against 51% (cuts.py §1).
- **The failure mode follows the issue style.** On hard title-like issues the failures are 47% no-commit and 28% wrong
  fix. On hard described issues they are 28% no-commit and 50% wrong fix. With a description Gemma commits and is
  often wrong; without one it mostly cannot commit.
- **No-commit runs are not lost; they are undecided** (cuts.py §3, 1,118 C1 runs):
  - they first see the fix region at tool step 3 (median);
  - they then take 25.5 more steps and re-read the region 9.3 times;
  - 80% run experiment scripts;
  - they end at the call cap (511) or the time cap (599), almost never on their own (8).
- **Forced commitment mostly converts no-commit into wrong fixes:**

  | Change vs v11 (same tasks) | No-commit runs | Wrong fixes (D3) | Solved |
  |---|---|---|---|
  | x3 (commit sooner) | -6 | +5 | +4 |
  | v14 (tools) | -6 | +4 | +3 |
  | x2 (t1kr60) | -5 | 0 | +4 |

  None of the three moved the leaderboard. x3 drew 0.08 and x2 0.13; v14 failed its replication.
- **When Gemma commits wrongly it usually believes it.** In D3, the last check after the last edit passed in 54% of
  hard runs (58% overall). There was no check in 39%, and a failing check was ignored in only 7%. Its check tests its
  own reading of the requirement.
- **The literature agrees.** Ambig-SWE finds underspecification costs agents heavily, and most models cannot even
  detect it.

### RC2: the fixed budget and the harness amplify RC1

- Model generation is 97% of wall time; tool execution about 3% (medium test). The cap is spent on Gemma's own tokens.
- Harness conversation summaries (ADK compaction, token_threshold 14,336, set by the scorer):
  - 1.18 per v11 run, median 34 s each, about 10.5% of model time;
  - earlier reasoning stays in the prompt (prompt tokens = 0.35 x other chars + 0.31 x reasoning chars, R² 0.98);
  - about 16-18 minutes of v11's re-reading came after a summary had dropped the earlier read.
- Every stuck run ends at a cap, but stuck runs still have 25 steps left after first seeing the region. The cap is not
  the cause.

### RC3: localization is secondary

- Hard failures: wrong file only (B3) 10.4%, never opened a gold file (B1) 8.8%, wrong region (B4) 4.4%.
- Published agent studies report 35-40% of failed runs never reaching the right files (Understanding Code Agent
  Behaviour, 2025). Ours is about half that.
- LocBench-style checks (20 Oct) found the gold file at call 2. The v14 context skill (AST retrieval) did not move
  solves.

### RC4: multi-file fixes

- Gold patches touching 2+ files solve 29% against 45% for one file (hard tasks: 7% against 11%).
- "Missed other gold files" (D2) is 8.8% of hard failures. Some of it is an artefact: gold patches include files the
  hidden tests do not need. E1 measures how much.

### RC5: tool-call corruption (cost, not cause)

- Broken calls: v11 2.2% of model time, v14 4.0%. One broken call is copied 64% of the time.
- Runs with broken streaks do not solve measurably less (hard: 7 of 52 against 155 of 1,091 clean runs).
- `edit_file` breaks as often as our skill (25% vs 26% of hard-task edit attempts) and cascades more (89% vs 71%).
  tools/edit_path_audit.py.
- The empty-text delete trigger is fixed (v15).

### RC6: model capability (what remains)

- Code that breaks collection is rare (2.5%); the edit-lines compile gate works.
- Capability shows up as RC1: inferring intent and choosing a fix. Seven adapters trained on Gemma's own or
  open-weight trajectories did not change it.

## 4. What was ruled out (with the evidence)

| Hypothesis | Verdict |
|---|---|
| Tools are slow | Tool execution is 3% of wall time. |
| A secret recipe at the top | The rank-3 team's 0.24 bundle is byte-identical to our cf-t1, which drew 0.15. |
| Parallel or multi-agent formations | ParallelAgent with tools is broken in the scorer's ADK 1.36, and staff do not support parallel calls. The rank-3 team's sub-agent designs drew 0.05-0.12. |
| Adapters lose only on time | At equal serving speed they still solved fewer tasks (31-33 vs 36), and RFT3 had the same 19 timeouts as v11. |
| Skills hurt (forum claim) | Our skill path breaks no more than `edit_file`. |
| Hints left unused | Public tasks carry none (0 of 129), and the harness already adds hints when a task has them. |
| A live loop monitor (published remedy) | Only 20% of v14's reads pass through our skills; the rest go through harness tools a bundle cannot observe (no callbacks). It can only be built with partial coverage. |

## 5. Limits of this analysis

- The taxonomy pools agent generations from v7b to v15 plus adapters. The v11-line rows are shown separately where
  they differ.
- "Fix region" is gold hunks ±15 lines. Later edit-lines line numbers drift after earlier edits, and file-level tools
  (`edit_file`, `write_file`, shell edits) can only be placed by file.
- Title-like means under 25 words without links: a heuristic.
- We do not know the issue style of the hidden leaderboard tasks. The host says they come from private repositories
  and are validated. If they are mostly well described, RC1's no-commit share there is lower and the wrong-fix share
  higher.
- No grader test output is archived: rows keep only the pytest exit code. Telling a wrong new behaviour from a
  regression needs E1.
