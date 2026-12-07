# Wrapper benchmark

The wrapper is evaluated on the fixed hard + medium benchmark in research/HARD_MEDIUM_BENCHMARK.md: 89 tasks, design
20 hard + 37 medium, held-out 15 hard + 17 medium in 16 repositories, locked 31 Oct before any wrapper result.
Difficulty labels are measured solve rates; the competition ships none.

## Metrics per arm

- Hard, medium and combined solves / attempts.
- **Multi-file solve rate:** tasks whose gold patch touches 2 or more source files.
- Mean agent time, model calls, tool calls, and timeouts.
- Check-skill calls and their outcomes (FAILED reported, hints reported, repair made).
- Newly solved and newly broken tasks against cf.
- Failure categories (tools/research_loop/classify.py).

## Rules

- Same model, sampling, tools and limits in both arms, paired in one session.
- No held-out task is looked at before the final confirmation.
- No oracle information enters a bundle: gold patches and tests are used only offline (E1, labels, scoring).
