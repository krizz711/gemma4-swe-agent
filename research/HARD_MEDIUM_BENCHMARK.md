# Hard + medium benchmark (fixed 31 Oct 2026)

Files:
- `research/splits/hm_benchmark.jsonl`: per task, the band, solve rate, run count, source, repository and split.
- `research/splits/hm_design.txt`, `research/splits/hm_heldout.txt`.

Built by `tools/research_loop/benchmark.py` from `research/loop/runs.jsonl.gz` (all archived runs as of 31 Oct).

## Difficulty labels

The competition provides no difficulty metadata. Its `tasks.jsonl` fields are instance_id, repo, base_commit,
problem_statement, hints_text, patch, test_patch and created_at; the hidden test set has none visible either. Labels
are therefore measured: a task's solve rate over every archived agent run of it (all bundles and arms, crashed runs
excluded, at least 4 runs).

| Band | Solve rate | Tasks |
|---|---|---|
| hard | 0 < rate ≤ 0.30 | 35 |
| medium | 0.30 < rate ≤ 0.70 | 54 |

Excluded, with reasons:
- **204 never-solved tasks:** they mix unsolvable, underspecified and ungradable cases and cannot show a relative
  gain.
- **138 easy tasks:** not the optimization target.
- **179 tasks with fewer than 4 runs:** mostly FreshSWE tasks with only 3 TPU runs, and the TPU examiner's fidelity is
  unproven.

## Splits (repository level, locked)

| Split | Hard | Medium | Sources |
|---|---|---|---|
| design | 20 | 37 | public 14, rebench 22, PR-mirror 21 |
| held-out | 15 | 17 | rebench 14, public 11 (all of rich), PR-mirror 7 |

- **Held-out repositories (16):** PagerDuty pdpyras, boltons, pymdown-extensions, dissect.cstruct, blinkpy,
  python-json-config, XlsxWriter, msgpack-numpy, sql-metadata, mplotutils, pydicom, ignite, rich, beniget,
  starlette-exporter, sqlglot.
- **How repositories were assigned:** in a seeded order, whole repositories until about 35% of tasks.
- **Rule:** no held-out repository's runs, replays or failures are looked at while designing an intervention. E1
  records carry the split, and only design-split evidence may motivate a design. The held-out set is evaluated once,
  at the end, for the final comparison.

## Evaluation protocol

1. **Evaluator:** the official swegemma `Evaluator` in our Kaggle notebook (`tools/build_eval_notebook.py
   --scorer-like --commit-issues`, synth sources `munalsingh/g4-synth-rebench` and `munalsingh/g4-synth-pr`).
   - Public tasks run in scorer-like clean environments (gold patches 127/129).
   - Synthetic tasks run on the stock site-packages (gold patches 38/38 on the medium set).
   - The E1 notebook re-checks every replayed task's gold patch.
2. **Arms run paired in one session** on the same tasks, interleaved per task, with the same server, model,
   sampling, tool interface and limits. Only the factor under test differs.
3. **At least 2 tries per arm.**
4. **Reported per arm:**
   - solved/attempted for hard, medium and combined;
   - newly solved and newly broken tasks against the champion;
   - mean agent time, tool calls and timeouts;
   - the projected 12-hour total (mean wall time per task × 120 tasks, which must stay under about 11 hours);
   - failure categories from `tools/research_loop/classify.py` for both arms.
5. **Statistics:** paired task wins and losses, and a repository-clustered bootstrap interval of the difference
   (`tools/difficulty_bands.py`, `tools/medium_test.py`).
6. **Promotion gate for a candidate (design split):**
   - combined solves at least +4 over the champion across 2 tries (about +3.5 points);
   - more task wins than losses;
   - neither band below the champion;
   - the 12-hour projection satisfied.
   A candidate that passes is then run once on the held-out split. It is promoted only if it also holds there.
7. **Mission target:** at least 2× the champion's combined design + held-out solve rate, with no band regressing.
   Absolute differences are reported alongside the relative ones.

## Baseline status

Not yet measured fresh. Provisional numbers from archived v11-line runs are circular, because those runs helped set
the labels:

| Split | Hard | Medium | Combined |
|---|---|---|---|
| design | 20/170 = 11.8% | 124/261 = 47.5% | 33.4% |
| held-out | 20/125 = 16.0% | 49/114 = 43.0% | 28.9% |

The shipping champion (cf, CHAMPION.md) has almost no archived runs on these tasks. The baseline therefore has to be
measured in the first paired GPU evaluation.
