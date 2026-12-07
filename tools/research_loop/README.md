# Research loop

Reproducible analysis for "why does the agent fail, and did a change fix it?". It runs on the archived runs in
C:/dev/g4-rollouts (calls.jsonl.gz + rows.jsonl per notebook, see tools/archive_run.py).

| Step | Script | Output |
|---|---|---|
| 1. Normalize every run | `normalize.py` | research/loop/runs.jsonl.gz: one record per run with outcome, gold patch hunks, difficulty from other archives, and edit / read / check / summary / broken-call signals |
| 2. Classify failures | `classify.py` (rules unit-tested in `test_classify.py`) | One primary category per failed run (C1, B1-B4, D1-D3, DX, F0), by difficulty band, with harness and verification flags |
| 2b. Root-cause cuts | `cuts.py` | Issue type, fix size, anatomy of stuck runs, believed-wrong fixes, v11 line vs others |
| 3. Compare arms | `../difficulty_bands.py`, `../medium_test.py`, `../tools_gate.py` | Paired task wins and losses by difficulty band, repo-bootstrap intervals, pre-registered gates |
| 4. Mechanism | `../read_anatomy.py`, `../compaction_audit.py`, `../edit_path_audit.py` | Where the time and reading went; summaries; broken-call cascades |

Typical cycle after a new eval notebook finishes:

```
python tools/archive_run.py C:/dev/g4-dl/<slug> <slug> --note "..."
python tools/research_loop/normalize.py
python tools/research_loop/classify.py
python tools/difficulty_bands.py --test <slug> --arms <challenger>
```

Then check the gate written in submissions/LEDGER.md before the run. A change counts only if its target category
shrinks without another failure category growing by the same amount: x3 and v14 cut no-commit runs and grew wrong
fixes.

Gold patches come from the archives' tasks*.jsonl and, for the public tasks, the competition's tasks.jsonl (pass
`--extra-tasks`). research/loop/ is gitignored because it holds trajectory-derived data.
