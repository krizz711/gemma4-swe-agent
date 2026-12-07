# Architecture proposals, judged against the measured weaknesses

30 Oct 2026. Inputs: ROOT_CAUSE_ANALYSIS.md (failure shares on hard tasks: no commit after seeing the fix region 41%,
localization 24%, fix quality 24%, incomplete or broken implementation 12%) and LITERATURE_REVIEW.md.

Hard constraints:
- one model;
- 8 minutes and 28 tool calls per task, 12 hours overall;
- no callbacks;
- the harness tools cannot be wrapped (only skills and sub-agents);
- ParallelAgent with tools is broken in the scorer's ADK 1.36;
- the hidden tests are invisible.

## The twelve candidates

| # | Candidate | Targets | Verdict | Why |
|---|---|---|---|---|
| 1 | Deterministic repository analysis before the LLM | B (24%) | No | Localization is secondary. The v14 context skill (AST definitions, callers, tests in one call) did not replicate a gain (tools test B: 7 vs 7). |
| 2 | Retrieve-and-rerank localization (SWERank) | B | No | Needs a second model, which is not allowed. SWERank's own oracle row shows the ceiling: perfect localization lifted repair only from 24.5% to 25.9%. |
| 3 | AST / dependency-aware retrieval (AutoCodeRover) | B | No (built) | That is v14's context skill; neutral. |
| 4 | Structured issue understanding | A / RC1 | Partly, through evidence | cf and v11 already list the contract strings. For title-like issues the requirement is missing, not mis-parsed; Ambig-SWE finds no non-interactive cure. The only lever is repository evidence: the existing tests around the code (which context already lists) and analogous features. See proposal P1. |
| 5 | Explicit planning and execution states | C | No | Only possible as sequential sub-agents. The rank-3 team's sub-agent designs drew 0.05-0.12 before their plain agent drew 0.18. |
| 6 | Repetition and stagnation detection | C1 (41%) | Yes, partial | It is the published remedy (Graphectory +6.9-23.5% on problematic instances), but only our skills can observe actions: 20% of v14's reads. See P2; judged by E2 first. |
| 7 | Runtime intervention in a loop | C1 | Merged into 6 | Same coverage limit. Rollback is impossible without callbacks. |
| 8 | Patch validation and automatic repair | D1 (2.7%), D3 | Already have / pending E1 | The compile gate already rejects non-compiling edits. Whether D3 is regressions or wrong new behaviour is unknown until E1. |
| 9 | Several independent repair hypotheses | D3 | No | One sequential model with 8 minutes cannot afford candidates, and ParallelAgent is broken. |
| 10 | Selective verification based on the patch | D3 regressions | Pending E1 | Run the existing tests that call the edited functions; context knows them. Worth building only if E1 shows regressions are common. See P3. |
| 11 | State-aware tool orchestration | C1 | Merged into 6 | Through skills only. |
| 12 | Hybrid deterministic + LLM | D2 (8.8%) | Pending E1 | A deterministic completeness hint: other definitions with the same name, compat copies, re-exports. Worth building only if E1 shows the missed gold files matter to the hidden tests. See P4. |

## Proposals, all conditional on the first experiments

### P1. Evidence-first intent for title-like issues (targets RC1)

When the issue does not state the behaviour, the agent should take it from the repository rather than guess. Before
the first edit it would read:
- the existing tests that call the function (context lists them);
- the closest analogous feature, when the title asks for something new.

It then writes one check that fails on the current code, and only then edits. This is SWT-Bench's fail-to-pass
discipline applied to a single patch.

Today, 54-58% of wrong fixes passed a check that never had to fail first.

Tool-side support (no new prompt rules): edit-lines already reruns the newest /tmp script after each edit. It would
also run that script once before the first edit and print both outputs, so Gemma sees whether its edit changed the
behaviour it targeted:

```
Your check before the edit: <tail>
After the edit:             <tail>
Changed: yes / no
```

Expected effect: fewer believed-wrong fixes and better commit decisions. It cannot create information the issue lacks.

### P2. A partial stall monitor in our skills (targets the C1 symptom)

The context skill and edit-lines show mode count how many times each region has been shown (state kept in $TMPDIR).
At the third showing they put a diagnostic at the top of the output. Measured: an appended line is mostly ignored; a
line on top tripled the next-call edit rate in the 13 Oct replay. Example diagnostic:

```
STALL: lines 120-160 of pkg/mod.py shown 3 times. Either state in one sentence the behaviour the issue wants and edit
these lines now, or run one check that distinguishes your two readings.
```

Limits:
- It covers only the 20% of reads that go through our skills.
- No rollback is possible.
- Forced commitment converted no-commit runs mostly into wrong fixes (x3, v14).

So P2 ships only if E2 shows that the diagnostic raises correct edits, not just edits.

### P3. Pre-submit regression check (targets D3, if E1 finds regressions)

After the last edit, edit-lines (or a check skill) runs the existing tests that reference the edited functions, using
context's call-site index, with a 60-second cap. Any newly failing test is printed with its assertion. Built only if
E1 shows that at least 30% of right-region wrong fixes fail PASS_TO_PASS tests.

### P4. Completeness hint (targets D2, if E1 finds the missed files matter)

After an edit, edit-lines lists other definitions of the same name in the package. Two examples: the
`fastapi/_compat/v1.py` and `v2.py` copies of one function, and a re-export in `__init__.py`. Built only if E1 shows that
D2 patches fail FAIL_TO_PASS tests because of the missed files.

## Which agent line to build on

- cf (harness tools only) is our best leaderboard family by draws: 10.0-11.5 of 58, against 8.5 for v11/v15. That
  difference is within the noise.
- P1-P4 need our skills (edit-lines, context), so they live in the v11/v14 line, or in cf with the two skills added.
- If E1 or E2 is positive, the first build is cf + edit-lines + context + P-features. Its paired control is cf itself,
  since cf is what we would ship.

## What we will not build, and why

- **Parallel or multi-agent formations:** broken or unsupported on the scorer, and the public evidence is negative.
- **Retrieval models:** they target a minority failure, and a second model is not allowed.
- **More adapters by default:** seven tested, none beat the base, even at equal time.
- **New prompt rules without a measured target:** call-number rules and "edit now" rules were ignored deep into runs
  (v9; edit hazard flat at about 6% per call).
