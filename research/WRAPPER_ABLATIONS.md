# Wrapper ablations

Run only after a component passes its efficacy gate (WRAPPER_EXPERIMENTS.md). An ablation that runs before then
measures noise.

| Bundle | Built with | Isolates |
|---|---|---|
| cf | - | the champion |
| cf-check | `build_wrapper_bundle.py check` | all three parts of the check skill |
| cf-check-diff | `--parts diff --out submissions/cf-check-diff` | the DIFF report alone |
| cf-check-complete | `--parts diff,complete --out ...` | + completeness hints |
| cf-check-regress | `--parts diff,regress --out ...` | + the regression run |

A part is removed when:
- its arm is not better than the arm without it on the design tasks (paired, 2 tries);
- it adds timeouts;
- it creates more wrong patches (the D3 share rises);
- or it duplicates what Gemma already does reliably.

No results yet.
