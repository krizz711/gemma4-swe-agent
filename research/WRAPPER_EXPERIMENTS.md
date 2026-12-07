# Wrapper experiments

Benchmark: research/HARD_MEDIUM_BENCHMARK.md (57 design tasks; 32 held-out tasks locked). Champion: cf
(research/CHAMPION.md). Every candidate is cf plus exactly one change, run paired with cf in the same session.

## W1-pilot: cf vs cf + check skill, mechanics (parked 31 Oct)

- **Notebook:** `munalsingh/g4-w1-pilot`.
- **Tasks:** 16 design tasks (8 hard, 8 medium, seeded random sample: research/splits/w1_pilot.txt), 1 try. About
  2 quota-h, the initial budget.
- **Questions:**
  - Does Gemma call the check skill?
  - How long does the call take on real repositories?
  - Do runs crash, time out more, or lose patches?
  - Does the skill's output change the next action (a repair after a reported failure or completeness hint)?
- **Not a solve-rate test:** 16 tasks cannot show a gain.
- **Stop rule:** if the skill call breaks runs (crashes, lost patches) or costs more than about 20 s on median, fix it
  before W1.

## W1: cf vs cf + check skill, efficacy (needs approval: about 6.2 quota-h per try)

- **Tasks:** all 57 design tasks, 2 tries (the second only if the first try's gate direction holds).
- **Hypothesis:** an independent post-edit check (existing tests plus completeness hints) turns some wrong and
  incomplete patches into correct ones without costing time.
- **Gate (fixed now):** combined +4 or more over 2 tries, more task wins than losses, neither band below cf, timeouts
  no higher than cf's + 2.
- **If it passes:** held-out confirmation (32 tasks, 1 try per arm), then the leaderboard rotation.
- **Diagnosis either way:**
  - failure categories before and after (tools/research_loop/classify.py);
  - newly solved and newly broken tasks, read one by one;
  - how often the check reported a FAILED test or a completeness hint, and what Gemma did next.

## Results

None yet. Nothing here is claimed until a notebook has run and been read.
