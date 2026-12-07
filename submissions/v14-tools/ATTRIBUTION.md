# Attribution
prompts/system.md derives from the contract-first agent by Hanh Tran (honghanhhh, Apache 2.0) on the Budget-Fit budget by
Wilmer E. Henao (verracodeguacas, Apache 2.0). Changes by Munal Singh: v7b (edit-lines-only edits, thinking 2048, review
pass, reads via nl -ba) and v8 title-only mode (locate, guess concrete failing inputs, experiment with a timed repro, fix the case that misbehaves), 11 Oct 2026.
v11 (16 Oct 2026): the verify skill is removed; the check step is py_compile of the changed files, one rerun of the
repro, and a git diff review.
v14-tools (28 Oct 2026): v11 plus a context skill (one call: a function's definition, the repository functions it calls,
its call sites and the tests that use it) and an edit-lines that, after an edit, reports compilation, shows the whole
edited function, reruns the newest /tmp script and shows the file's diff; the prompt points the reading and checking
steps at them. Aim: fewer model calls before the first edit and per fix, so fewer runs hit the 8-minute cap.
