---
name: verify
description: Checks your current edit in one call. Compiles the changed files, then runs the existing test files most related to the change and reports pass or the first failure.
---

# verify

Run the script with `run_skill_script`. Set `skill_name` to the text verify and set `file_path` to the single text value scripts/verify.py (one string, never a list). No args are needed: it finds your changed files with git diff and picks the related existing tests itself.

To test specific files instead, give `args` one key named tests whose value is the test file paths separated by spaces.

It reports a syntax error with its line, or which tests ran and whether they passed. When tests fail, it re-runs them on the unchanged code and tells you which failures your change introduced and which already existed (ignore those). Running it again on unchanged code returns the cached result, so change the code before re-running.
