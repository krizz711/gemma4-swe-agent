# Literature review: what published work says about our measured failures

30 Oct 2026. Facts were checked against the arXiv pages and proceedings listed in Sources. Where a number came only
from a secondary summary, it is marked as such. Each entry ends with what it means for us, given what we measured in
ROOT_CAUSE_ANALYSIS.md.

Our constraints, which decide applicability:
- one 31B 4-bit model, sequential tasks;
- 8 minutes and 28 tool calls per task, 12 hours overall;
- 32K context, with ADK compaction at 14,336 tokens;
- no callbacks and no custom harness tools: only skills (scripts) and sub-agents;
- ParallelAgent with tools broken in the scorer's ADK 1.36;
- hidden tests not visible.

## 1. Process-Centric Analysis of Agentic Software Systems (Graphectory)

Liu, Chen, Krishna, Sinha, Ganhotra, Jabbarvand. arXiv 2512.02393; PACMPL / OOPSLA 2026.

- **Problem:** outcome-only evaluation hides how agents fail or succeed.
- **Method:**
  - Graphectory turns a trajectory into a cyclic graph. Nodes are actions (type plus arguments). Temporal edges link
    actions in time order; structural edges link directory → file → block.
  - Actions are labelled with phases: Localization, Patching, Validation.
  - Langutory is the run-length-encoded phase string. It flags shortcuts (e.g. L→V) and backtracks (P→L, V→P).
  - Metrics: node count, loop count, average loop length, structural breadth.
- **Data:** 4,000 trajectories. SWE-agent and OpenHands, each with DeepSeek-V3, DeepSeek-R1, Devstral-small and
  Claude Sonnet 4, on the 500 SWE-bench Verified issues.
- **Findings:**
  - Unresolved runs are larger, with more back edges and longer loops.
  - Resolved runs almost always end in Validation; unresolved runs often end in Localization or Patching.
  - Inefficient patterns also appear in successes. One example: 183 failed edit retries before the cost limit.
- **Intervention:** online construction of the graph during the run. When it detects a trajectory issue, it sends the
  agent a diagnostic message and, when applicable, rolls the trajectory back. Reported gain: +6.9% to +23.5%
  resolution "across models for problematic instances", with near-zero overhead and shorter trajectories.
- **Limitations:** two frameworks only; heuristic anti-pattern detectors; single-pass results.
- **For us: high relevance, limited implementability.**
  - Our C1 (41% of hard failures) is exactly their unresolved signature: the run ends in Localization or Patching,
    looping over the same block, 9.3 re-reads per stuck run.
  - A full online monitor needs to see every action. Our bundle sees only the actions that go through our skills:
    20% of v14's reads; the rest go through `run_command`.
  - Adaptation: (a) offline Graphectory-style metrics as our diagnostic (tools/research_loop, tools/read_anatomy.py);
    (b) a partial monitor inside our skills, judged by experiment E2 before building anything.

## 2. SWERank: Software Issue Localization with Code Ranking

arXiv 2505.07849; ICLR 2026. Follow-up: SweRank+, arXiv 2512.20482.

- **Problem:** agentic localization is costly and brittle.
- **Method:** retrieve-and-rerank. A bi-encoder retriever (SweRankEmbed) feeds an LLM listwise reranker
  (SweRankLLM), trained on SweLoc, a dataset mined from GitHub issues and code changes.
- **Results:**
  - State of the art on SWE-bench Lite and LocBench.
  - Paired with the SWE-Fixer repair pipeline on SWE-bench Lite: File Acc@1 83.2 and repair 24.5%, against LocAgent
    78.5 / 22.6 and SWE-Fixer's own localizer 69.7 / 21.0.
  - Oracle localization reached 25.9%.
- **Limitations:** needs separately trained retriever and reranker models.
- **For us: low.**
  - Localization is a minority of our failures (about 24% on hard tasks), and the gold file is found by call 2-3.
  - Their own oracle row shows the ceiling: perfect localization lifted repair only from 24.5% to 25.9%.
  - A second model is not allowed (one model per bundle), and the competition embeddings tested as collapsed.

## 3. SWT-Bench: Testing and Validating Real-World Bug-Fixes with Code Agents

Mündler, Müller, He, Vechev. NeurIPS 2024; arXiv 2406.12952.

- **Problem:** can agents write tests that reproduce an issue, failing before the fix and passing after?
- **Method:** a benchmark built from real issues with golden patches and tests. Metrics: fail-to-pass rate and
  coverage of the golden patch.
- **Results:**
  - Code-repair agents beat dedicated test-generation systems at writing reproduction tests.
  - Filtering proposed patches to those that make a previously failing self-generated test pass doubles the precision
    of code agents (SWE-Agent).
- **Limitations:** filtering trades recall for precision and needs candidates to filter.
- **For us: medium.**
  - 54-58% of our right-region wrong fixes passed Gemma's own last check, and 36-39% had no check after the last edit.
    A check has value only if it failed before the edit; ours mostly confirm a guess.
  - Candidate filtering is unaffordable: one patch per 8 minutes, no parallelism.
  - The transferable discipline is "write the check first, see it fail on the base code, then edit". v8's title-only
    mode does part of it with ad hoc scripts.

## 4. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering

Yang et al., Princeton. arXiv 2405.15793; NeurIPS 2024 (venue as cited by the authors; secondary summaries were used
for the numbers).

- **Problem:** language models use shells badly.
- **Method:** a purpose-built agent-computer interface: search and navigation, a windowed file viewer, an edit command
  with a built-in linter that rejects invalid edits and shows the error, and context management.
- **Results:**
  - GPT-4 Turbo: 12.5% pass@1 on full SWE-bench, 87.7% on HumanEvalFix.
  - SWE-bench Lite: 18.0%, against 11.0% for a shell-only agent.
  - Ablation: removing the linted edit command was the largest drop (18.0% → 10.3%, per secondary summaries).
- **For us: already applied.** Our edit-lines skill is a linted, line-addressed edit command that refuses
  non-compiling edits and shows numbered context. Patch-breaking edits are 2.5% of our failures. The harness tool set
  is otherwise fixed.

## 5. Agentless: Demystifying LLM-based Software Engineering Agents

Xia, Deng, Dunn, Zhang. arXiv 2407.01489; FSE 2025.

- **Problem:** whether autonomous agents are needed at all.
- **Method:** a fixed pipeline.
  1. Hierarchical localization: files, then classes and functions, then edit locations.
  2. Repair: sample several candidate patches.
  3. Validation: run regression tests and generated reproduction tests, then rerank or majority-vote.
- **Results:** 27.33% on SWE-bench Lite at $0.34 per issue (v1). The revised version reports 32.00%; we saw that
  figure only in a secondary summary.
- **Benchmark audit:** in SWE-bench Lite, 4.3% of problems contain the exact patch in the description, and 10.0% are
  missing information critical to solving them.
- **For us: medium, mostly as a diagnosis.**
  - Their "missing critical information" category is our title-like hard tasks, here 65% of hard runs rather than 10%.
  - Sampling several patches does not fit 8 minutes on one sequential model.
  - The regression-test step is testable for us (E1 decides whether it would catch our wrong fixes).

## 6. AutoCodeRover: Autonomous Program Improvement

Zhang, Ruan, Fan, Roychoudhury. ISSTA 2024; arXiv 2404.05427.

- **Method:** stratified context retrieval through AST-based code-search APIs (class, method, code-in-file), plus
  spectrum-based fault localization (SBFL) when a test suite with failing tests exists.
- **Results:** 19% on SWE-bench Lite in the ISSTA version, at about $0.43 per issue. Later self-reported versions:
  30.67% on Lite and 46.2% on Verified (project page, not peer-reviewed).
- **For us: low.**
  - SBFL needs failing tests, and the hidden tests are not available.
  - The AST search is what our v14 context skill does, and it did not move solves (tools test B: 7 vs 7).

## 7. Interactive Agents to Overcome Underspecificity in Software Engineering (Ambig-SWE)

Vijayvargiya et al. arXiv 2502.13069.

- **Problem:** agents receive underspecified issues.
- **Method:** an underspecified variant of SWE-bench Verified, with a simulated user the agent may ask.
- **Results:**
  - Interaction raises performance on underspecified inputs by up to 74% over non-interactive settings.
  - With interaction, models recover roughly 54-89% of their fully specified performance, depending on the model.
  - Most models detect underspecification at near-chance rates.
  - Without a user, Claude Sonnet 4 explored more and tried several solutions; Qwen3 Coder made confident
    assumptions.
- **For us: high, for diagnosis.**
  - This is our RC1. The paper offers no non-interactive fix that matches asking.
  - We cannot ask, so any gain must come from evidence inside the repository (existing tests, analogous features,
    docs) and from not burning the budget on loops.
- **Follow-up:** "Ask or Assume?" (arXiv 2603.26233, 2026) reports 69.4% vs 61.2% for an uncertainty-aware
  multi-agent scaffold on an underspecified Verified variant. It needs a user too.

## 8. An Empirical Study on Failures in Automated Issue Solving

arXiv 2509.13941.

- **Method:** a failure taxonomy (3 phases, 9 categories, 25 subcategories) over SWE-bench Verified trajectories.
- **Findings:** pipeline tools fail early, often in localization; agent tools more often get stuck in repetitive loops
  late in the run.
- **For us:** this matches our measurement. We are agent-style, and our dominant failure is a late loop (C1), not
  localization.

## 9. Understanding Code Agent Behaviour: success and failure trajectories

arXiv 2511.00197.

- **Data:** OpenHands, SWE-agent and Prometheus on SWE-bench Lite and Verified.
- **Findings:**
  - Failed trajectories are longer and more variable.
  - The authors call for mechanisms that catch unproductive reasoning loops early instead of running into step
    limits.
  - On Verified, 35-40% of failed runs never reach the correct files.
- **For us:** we reach the right files more often (B1 + B3 about 19% of hard failures). Our loops end at the call
  and time caps, exactly as they describe.

## 10. Test-first evidence: Agentless validation, TDD-Bench Verified, Otter (added 31 Oct)

- **Agentless validation details (arXiv 2407.01489v2, full text):**
  - It samples 40 reproduction tests per issue and keeps those that print "Issue reproduced" on the original code,
    then picks the most frequent.
  - 213 of 300 problems got a test that reproduces on the buggy code, but only 94 of those also pass with the gold
    patch.
  - Regression tests are the repository tests that pass on the original code, minus those the model flags as needing
    change.
  - Ablation on SWE-bench Lite: majority voting alone 25.67%, + regression tests 27.00% (+4 fixes), + reproduction
    tests 32.00% (+15 fixes).
  - Both gains come from choosing among 40 candidate patches. With 1 greedy test instead of 40, it reaches 90 fixes
    instead of 96.
- **TDD-Bench Verified (arXiv 2412.02883):** 449 Verified issues. Tests are judged fail-to-pass, written before the fix.
  The best model at publication, GPT-4o, wrote a fail-to-pass test 23.6% of the time.
- **Otter (ICML 2025, arXiv 2502.05368):** rule-based input curation, output checks, test repair and a self-reflective
  planner raise fail-to-pass tests to 31.4% (37.0% with a five-sample ensemble) with GPT-4o. Used as a patch filter it
  trades recall for precision.
- **For us:**
  - A self-written test for an issue encodes the right expectation only about a quarter to a third of the time, even
    for GPT-4o.
  - A test-first rule for a single patch from Gemma 31B would therefore often steer it toward a wrong expectation.
  - The value comes from checking against existing behaviour (regression tests) and from selecting among candidates.
  - We can afford the first. The second we cannot (one sequential patch per 8 minutes).
  - E1 measures how often our wrong fixes are regressions, the part a regression check can catch.

## What the literature adds to our plan

1. Loops are a recognised, measurable failure signature, and monitoring with diagnostic messages has evidence
   (Graphectory). In our harness it can only be partial, so it must be tested on our own stuck states first (E2).
2. Self-generated checks help only when they are fail-to-pass checks against independent evidence (SWT-Bench). Ours
   mostly confirm the guess, so E1 measures what kind of wrongness our fixes have before we build any verification
   step.
3. Underspecification is the dominant loss for weak models, and there is no published non-interactive cure
   (Ambig-SWE). Gains must come from repository evidence and budget discipline, not from more exploration.
4. Better localization (SWERank, AutoCodeRover) targets a weakness we mostly do not have.

## Sources

- [Process-Centric Analysis of Agentic Software Systems (arXiv 2512.02393)](https://arxiv.org/abs/2512.02393); [HTML](https://arxiv.org/html/2512.02393v1); [OOPSLA 2026 listing](https://2026.splashcon.org/details/oopsla-2026/74/Process-Centric-Analysis-of-Agentic-Software-Systems)
- [SweRank (arXiv 2505.07849)](https://arxiv.org/pdf/2505.07849); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7f6901ebab786e43b21530328fc989ca-Abstract-Conference.html); [SweRank+ (arXiv 2512.20482)](https://arxiv.org/pdf/2512.20482)
- [SWT-Bench (arXiv 2406.12952)](https://arxiv.org/pdf/2406.12952); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/94f093b41fc2666376fb1f667fe282f3-Abstract.html)
- [SWE-agent (arXiv 2405.15793)](https://hyper.ai/en/papers/2405.15793)
- [Agentless (arXiv 2407.01489)](https://arxiv.org/html/2407.01489v2); [FSE 2025](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/85/Demystifying-LLM-based-Software-Engineering-Agents)
- [AutoCodeRover (arXiv 2404.05427)](https://arxiv.org/pdf/2404.05427v3)
- [Ambig-SWE (arXiv 2502.13069)](https://arxiv.org/abs/2502.13069v3); [Ask or Assume? (arXiv 2603.26233)](https://www.alphaxiv.org/abs/2603.26233)
- [An Empirical Study on Failures in Automated Issue Solving (arXiv 2509.13941)](https://arxiv.org/pdf/2509.13941)
- [Understanding Code Agent Behaviour (arXiv 2511.00197)](https://arxiv.org/abs/2511.00197v1)
