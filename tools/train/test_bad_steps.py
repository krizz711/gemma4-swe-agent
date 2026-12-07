"""bad_step_indices masks every failed step and nothing else (audit 28 Oct).

Masked: harness errors, the skill runner's argument errors (INVALID_ARGUMENTS / SKILL_NOT_FOUND), and edits edit-lines
refused while exiting 0 (NOT APPLIED, REFUSED, Bad range ...). Kept: a command that ran and failed (CommandError: a repro
showing the bug), an applied edit, an edit-lines show request, and run_command output that happens to contain a refusal
word (only skill results are checked for those).
Run: python tools/train/test_bad_steps.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_sft import bad_step_indices  # noqa: E402


def step(i, name, result):
    call = {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": {}}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(result) if isinstance(result, dict) else result}]


conv = [{"role": "system", "content": "s"}, {"role": "user", "content": "issue"}]
cases = [  # (tool, result, should be masked)
    ("run_skill_script", {"error": "Argument 'skill_name' is required.", "error_code": "INVALID_ARGUMENTS"}, True),
    ("run_skill_script", {"skill_name": "edit-lines", "stdout": "NOT APPLIED: the file would no longer compile (x)."}, True),
    ("run_skill_script", {"skill_name": "edit-lines", "stdout": "REFUSED: tests/test_a.py is a test file."}, True),
    ("run_skill_script", {"skill_name": "edit-lines", "stdout": "Bad range 5-3: a.py has 2 lines."}, True),
    ("run_command", {"status": "error", "error_type": "CommandError", "stdout": "AssertionError"}, False),
    ("run_command", {"status": "error", "error_type": "TimeoutError"}, True),
    ("run_skill_script", {"skill_name": "edit-lines", "stdout": "Replaced lines 3-4 of a.py (2 old -> 2 new lines)."}, False),
    ("run_skill_script", {"skill_name": "edit-lines", "stdout": "a.py lines 1-20 of 80:\n 1 import os"}, False),
    ("run_command", {"status": "ok", "stdout": "grep found: NOT APPLIED in docs/changelog.md"}, False),
    ("run_skill_script", {"error": "Skill 'swe_agent' not found.", "error_code": "SKILL_NOT_FOUND"}, True),
]
for i, (name, result, _) in enumerate(cases):
    conv += step(i, name, result)
bad = bad_step_indices(conv)
want = {i for i, (_, _, m) in enumerate(cases) if m}
for i, (name, result, m) in enumerate(cases):
    flag = "masked" if i in bad else "kept"
    print(f"{'ok ' if (i in bad) == m else 'BAD'} step {i} {name:16s} {flag:6s} {str(result)[:70]}")
print("PASS" if bad == want else f"FAIL: masked {sorted(bad)}, want {sorted(want)}")
