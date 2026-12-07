# Wrapper architecture: Gemma 4 31B + thin deterministic layer (31 Oct 2026)

## What the competition harness lets a bundle observe (verified in code)

`swegemma/harness/agent_runner.py` compiles every bundle with
`compile_submission(submission_dir, tool_registry, model_registry, code_executor, ...)` and passes no
`callback_registry`. The YAML schema has `before/after_model_callbacks` and `before/after_tool_callbacks`
(`adk_submission/schema.py`), but they resolve only through that closed registry, so no callback can be used. The
plugins (display, retry, tool error) belong to the harness.

So nothing in a submission can see Gemma's model calls, its tool calls, or their results as they happen.

The programmable layers are:

| Layer | What it can do | Cost and risk |
|---|---|---|
| Instructions (system prompt) | Describe a workflow; Gemma may follow it | Rules deep in a run were ignored (v9; first-edit hazard flat at about 6% per call) |
| Skills (`run_skill_script`) | Deterministic Python in the sandbox, only when Gemma calls it. Can read the working tree and git, run tests, keep state in $TMPDIR across its own calls | One tool call each. Calls can arrive garbled (copied 64% of the time once one is in the history). A list argument with an undelimited `]` can freeze vLLM 0.19.1 (forum 753973) |
| Workflow agents (Sequential / Loop of LlmAgents) | Fixed phase order, each phase a Gemma agent with its own instruction, tools and output_key | Every phase is more Gemma turns. The rank-3 team's sub-agent designs drew 0.05-0.12 against 0.18 for their plain agent. ParallelAgent with tools is broken in ADK 1.36 |
| Generation config / eval budgets | Sampling, thinking budget, caps | Tested: temperature 1.0 lost (19 vs 17, twice the timeouts); thinking 1024 lost on the leaderboard; raising the budget breaks the 12-hour limit |

## The mission's wrapper responsibilities against these layers

| Responsibility | Buildable? | How |
|---|---|---|
| 1 task state | Partly | A skill can keep state between its own calls; it cannot see reads done through harness tools |
| 2 the 8-minute deadline | No | Nothing observes the clock except `get_status`, which Gemma must call |
| 3-4 evidence tracking, preventing repeated exploration | No (about 20% coverage) | Reads go through `read_file` / `run_command`; only skill reads are visible (20% of v14's reads) |
| 5 implementation decision | Only through instructions | It is a reasoning step; a deterministic layer cannot make it |
| 6 files expected vs modified | **Yes** | The check skill reads `git diff` |
| 7 relevant verification | **Yes** | The check skill selects and runs the existing tests that import the changed modules |
| 8 incomplete / suspicious patches | **Yes** | The check skill reports parallel definitions, call sites broken by a changed signature, unexported public names, edited test files |
| 9 limited correction attempts | Through instructions | cf already says "one repair, then stop" |
| 10 when to stop | Through instructions | `submit_patch` ends the run |

## Champion: cf

cf is the base for every wrapper candidate. It has the best leaderboard draws, and on the same 26 hard and upper-mid
tasks it solved 46% against v11's 29%, with fewer stuck runs (23% vs 36%) and fewer timeouts (12% vs 35%). cf is a
single LlmAgent with harness tools only and a short "contract → locate → edit by call 12 → one check, one repair →
submit" prompt.

The lesson from v11 vs cf: every extra workflow rule we added (title-only experiment mode, verify skill, gates)
either hurt Gemma on hard tasks or did nothing. The wrapper must replace, not add.

## Component 1 (built): the check skill, `wrapper/skills/check/`

- **What it is:** a deterministic patch inspection, stdlib only, with no arguments (so no array argument can reach
  the parser bug). It never changes the working tree. It runs in about 1-2 s plus the tests, capped at 60 s.
- **Parts (each switchable for ablations):**
  1. **DIFF:** changed source files and the innermost changed functions, with old → new signatures. Warns when a
     test file is edited (the grader resets those).
  2. **COMPLETE:** other definitions of each changed function in non-test files (e.g. compat copies), call sites that
     no longer match a changed signature, and new public names missing from a package `__all__`. These are hints.
  3. **REGRESS:** the existing test files that import a changed module (ranked by import plus name mentions, at most
     4), run once with `pytest -x -q`. Assertion failures (FAILED) are separated from setup errors (ERROR).
- **How it enters cf (one change, `tools/research_loop/build_wrapper_bundle.py check`):** cf's single post-edit
  check ("run at most one focused check: pytest ... or python -c ...") becomes "call the check skill once". Same
  number of checks, but this one does not depend on Gemma's own reading of the issue. cf's repair line refers to the
  check's evidence. Nothing else changes.
- **Why this component first:**
  - It is the only buildable layer that targets measured failures: missed gold files (8.8% of hard failures), wrong
    fixes that passed Gemma's own check (54-58% of wrong fixes), and regressions (share measured by E1).
  - It replaces an existing step, so its runtime is about the same.
- **Prior evidence to beat:**
  - Our earlier verify skill (v2, classifying pre-existing vs introduced failures) was +3/-0 on 38 tasks on 8 Oct.
  - Removing it from v8 (making v11) changed nothing (76 vs 76 of 196).
  - So the check skill must show its value on hard tasks against cf, not be assumed.
- **Tested locally through ADK's real `run_skill_script` path** on a planted repo:
  - it reported the parallel definition, the call site broken by the signature change, the unexported new name and
    the failing existing test;
  - it handled an unchanged tree;
  - it changed nothing.

## Components not built, and why

- **Exploration and repetition control:** not observable (no callbacks; 80% of reads go through harness tools).
- **Deadline manager:** not observable.
- **Phase state machine as workflow agents:** it adds Gemma turns, and the public evidence is negative.
- **Evidence-based requirement specification as a skill:** the issue's intent is a reasoning task. The repository
  evidence a skill could fetch (tests calling the function, analogous code) is already one `grep` away, and v14's
  context skill (definitions, callers, tests in one call) did not replicate a gain.

Any of these returns only if a measurement shows a mechanism it would fix.
