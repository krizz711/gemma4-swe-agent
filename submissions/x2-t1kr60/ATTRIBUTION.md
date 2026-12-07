# Attribution
prompts/system.md derives from the contract-first agent by Hanh Tran (honghanhhh, Apache 2.0) on the Budget-Fit budget by
Wilmer E. Henao (verracodeguacas, Apache 2.0). Changes by Munal Singh: v7b (edit-lines-only edits, thinking 2048, review
pass, reads via nl -ba) and v8 title-only mode (locate, guess concrete failing inputs, experiment with a timed repro, fix the case that misbehaves), 11 Oct 2026.
v11 (16 Oct 2026): the verify skill is removed; the check step is py_compile of the changed files, one rerun of the
repro, and a git diff review.

x2-t1kr60 (24 Oct 2026): v11 with thinking_budget 1024 (was 2048) and reads of at most 60 lines (was 120).
