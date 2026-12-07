# Champion: the best verified agent (31 Oct 2026)

## Shipping champion: cf (contract-first)

- **Files:** `submissions/pub-cf/` (gitignored: public Apache-2.0 bundle by honghanhhh on the Budget-Fit config of
  verracodeguacas).
  - `agent.yaml`: one LlmAgent, tools run_command, read_file, edit_file, write_file, get_status, submit_patch;
    no skills.
  - `configs/sampling.yaml`: temperature 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 4096,
    include_thoughts true.
  - `eval_config.yaml`: timeout_seconds 240, max_tool_calls 28, max_time_minutes 8, max_turns 80.
- **Submission zip:** `submissions/zips/cf.zip`, sha256 afe736e7….
- **Leaderboard draws (k of 58):**

  | Draw | Score |
  |---|---|
  | 10 Oct | 10 |
  | 26 Oct | 9 |
  | 30 Oct | pending |
  | rank-3 team's byte-identical v19 | 11 |

  The 22 Oct draw failed in a scorer-side exception wave.
- **Why it is the champion:**
  - It has the best leaderboard evidence of anything we hold.
  - It also has the best hard-task evidence (30-31 Oct). On the 26 hard and upper-mid tasks of tools test B, cf solved
    12/26 (46%) in g4-temp-test-a, against v11 30/104 (29%, 4 tries) and v14 17/52 (33%).
  - It was stuck after seeing the fix region in 23% of runs (v11 36%) and timed out in 12% (v11 35%).
  - These came from different sessions, and cf has 1 try (about ±10 points). A paired cf vs v11 run on the design
    benchmark is the confirmation still owed.
- **Scorer safety:** no skills and no array-typed tool parameters, so the vLLM 0.19.1 parser freeze reported in forum
  753973 cannot be triggered through a skill call.

### Sampling variant: cf-t1

- `submissions/cf-t1/`, zip `submissions/zips/cf-t1.zip` (sha256 45b064e3…).
- Identical to cf except temperature 1.0, top_p 0.95, top_k 64.
- Draws: ours 9; the rank-3 team's byte-identical v24: 14.
- **Rejected as a pick (30 Oct):** on 44 hard tasks, paired in one session, it solved 17 against cf's 19, with twice
  the timeouts (12 vs 6).

## Local reference: v11

- **Files:** `submissions/v11-prompt/` (byte-identical to `submissions/zips/v11.zip`, which is the one submitted 17 Oct).
  - Tools run_command, get_status, submit_patch, plus the edit-lines skill. thinking_budget 2048. Same 8 min / 28 calls.
- **Leaderboard:** 9 (one draw). v15 = v11 plus the empty-text delete fix: 8 (one draw).
- **Local evidence:** it carries most of our trajectories (5,263 archived runs across agents; the v11 line holds the
  largest share), and every root-cause measurement is on it. It beat all 7 adapters at equal serving speed. v14 failed
  its gate against it.

## Status for the hard + medium mission

- **Baseline:** not yet measured on the fixed benchmark (research/HARD_MEDIUM_BENCHMARK.md). The first paired GPU
  evaluation must include cf and v11 (one try each on the 57 design tasks: about 3.1 h wall ≈ 6.2 quota-h) to
  establish which agent is the champion there.
- **Until then:** v11's archived rates are the provisional reference: design hard 11.8%, medium 47.5%, combined 33.4%.

## Reproducing

- **Local runs:** `python tools/build_eval_notebook.py --mode rollout --par 4 --tasks research/splits/hm_design.txt
  --synth-sources munalsingh/g4-synth-rebench,munalsingh/g4-synth-pr --scorer-like --commit-issues --arms
  "cf=submissions/pub-cf,v11=submissions/v11-prompt" --slug <slug> --push --park`. A teammate then runs it on
  GPU L4×4.
- **Leaderboard:** upload `submissions/zips/cf.zip` as submission.zip (only with explicit approval).
