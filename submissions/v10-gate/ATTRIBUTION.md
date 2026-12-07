# Attribution
prompts/system.md derives from the contract-first agent by Hanh Tran (honghanhhh, Apache 2.0) on the Budget-Fit budget by
Wilmer E. Henao (verracodeguacas, Apache 2.0). Changes by Munal Singh: v7b (edit-lines-only edits, thinking 2048, review
pass, reads via nl -ba) and v8 title-only mode (locate, guess concrete failing inputs, experiment with a timed repro, fix the case that misbehaves), 11 Oct 2026.
v10 gate (13 Oct 2026): every shell command runs through the sh skill, whose supervisor counts calls, puts an 'edit now' line above read output after 4 reads with an empty diff, and from call 16 refuses commands until a source file changes, showing the most-read code with line numbers.
