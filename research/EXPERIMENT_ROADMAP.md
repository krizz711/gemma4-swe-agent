# Experiment roadmap

30 Oct 2026. Ordered by information per unit of quota. Each experiment states its hypothesis, metric, decision rule
(fixed before it runs) and cost. Diagnostics come before interventions. Nothing is submitted to the leaderboard without
explicit approval.

## E0. Leaderboard rotation (running, approved)

- **Question:** which family is truly best on the leaderboard: cf at temperature 0.2, or cf-t1 at 1.0?
- **Method:** one draw per day, alternating. Draws by other teams of byte-identical bundles also count (the rank-3
  team: cf = their v19 at 0.18, cf-t1 = their v24 at 0.24).
- **Decision:** the final two picks are the two best family means, one from each sampling setting unless one leads by
  2 or more tasks over 4 or more draws.
- **Cost:** daily slots only.

## E1. Patch replay against the gold tests (CPU only, no GPU quota): the next experiment to build

- **Question:** what kind of wrong are our wrong patches?
  - (a) the new behaviour is wrong or missing: FAIL_TO_PASS fails;
  - (b) existing behaviour broke: PASS_TO_PASS fails;
  - (c) the files we missed matter: for D2, does FAIL_TO_PASS fail?
- **Method:**
  1. For every failed v11-line run with a non-empty patch and recorded edit-lines edits (hard and upper-mid tasks
     first), rebuild the final working tree. Replay the run's edit-lines calls in order on the task snapshot, with the
     same script and arguments.
  2. Skip runs that also edited through the shell (sed -i, redirects); they cannot be replayed exactly. Report the
     coverage.
  3. Run the task's FAIL_TO_PASS and PASS_TO_PASS tests in the scorer-like sandbox. This reuses build_eval_notebook's
     gold-mode setup, which passed 38/38 gold checks on the medium tasks.
- **Sanity check:** every run recorded as resolved must also pass in replay, or the replay is wrong.
- **Decision:**
  - P3 (pre-submit regression check) is built if 30% or more of D3 + D2 replays fail only PASS_TO_PASS.
  - P4 (completeness hint) is built if 50% or more of D2 replays fail FAIL_TO_PASS.
  - Otherwise both are dropped.
- **Cost:** one Kaggle CPU notebook. About 600 hard and upper-mid failures with patches, about 1-2 minutes each.

## E2. Stall-point replay with correctness (GPU, about 1-2 quota-h)

- **Question:** does a top-of-output stall diagnostic turn stuck runs into correct edits, or only into edits?
- **Method:**
  1. Sample about 200 states from C1 runs (v11 line, hard and upper-mid tasks) right after the fix region was shown
     the third time.
  2. Condition A: the original context. Condition B: the P2 diagnostic placed at the top of the last tool output.
  3. Take 3 samples of the next call per state and condition.
  4. If the call is an edit, apply it and run the task's tests with the E1 machinery.
- **Metrics:** P(edit), P(correct edit: FAIL_TO_PASS and PASS_TO_PASS pass) per condition.
- **Decision:** build P2 only if B at least doubles correct edits over A, with at least 10 absolute correct-edit
  events. A rise in edits alone does not count: x3 and v14 showed that forced edits are mostly wrong.
- **Cost:** single model calls, not full runs. Uses tools/replay (13 Oct nudge replay) plus E1's test runner.

## E3. Temperature test (parked; run only if quota is otherwise idle)

- **Arms:** cf vs cf-t1 on 44 hard tasks (g4-temp-test-a: 26 medium tasks, about 3.2 quota-h; g4-temp-test-b:
  18 FreshSWE tasks, about 2.5 quota-h).
- **Gate (fixed 30 Oct):** cf-t1 is favoured if pooled net is +3 or more with more task wins than losses.
- **Note:** this is an inference-parameter experiment. It is justified only by the leaderboard evidence in E0 and is
  lower priority than E1 and E2.

## E4. Paired evaluation of a built intervention (only after E1 or E2 is positive)

- **Arms:** the intervention against its base (cf + skills + feature vs cf + skills; cf itself as the shipping
  control) on the 44 hard tasks, 2 tries each.
- **Gate:** net +4 or more of 88, more task wins than losses, and the D3 share must not rise. The taxonomy
  (tools/research_loop/classify.py) is rerun on both arms, so the result shows which failure category moved.
- **Leaderboard:** a pass enters the E0 rotation and needs 3 or more draws before it can be a final pick.

## Not scheduled, and why

- Retrieval or reranking models, parallel or multi-agent formations, default RFT/DPO, and new prompt rules. See
  ARCHITECTURE_PROPOSALS.md.
- The TPU examiner: its fidelity against GPU is unproven (the v3 public-task setup failed). It needs a fixed
  scorer-like setup before any result from it can be trusted.
