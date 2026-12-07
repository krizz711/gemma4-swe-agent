"""Unit tests for the failure classifier's rules (python tools/research_loop/test_classify.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from classify import classify  # noqa: E402

GOLD = {"pkg/mod.py": [(100, 110, "def f")], "pkg/other.py": [(5, 8, "def g")]}


def run(**kw):
    base = dict(err="None", exit=1, patch_chars=300, tool_calls=12, crash=False, gold=GOLD, edits=[], reads=[],
                checks_after_last_edit=1, last_check_failed=False, summaries=0, max_broken_streak=0, vague=False)
    base.update(kw)
    return base


def edit(f, s=None, e=None, status="applied"):
    return dict(step=1, tool="edit-lines", file=f, start=s, end=e, status=status)


def read(f, s, e):
    return dict(step=1, file=f, start=s, end=e)


CASES = [
    ("sandbox failure", run(exit=-1, tool_calls=0), "F0"),
    ("saw region, no edit, timed out", run(patch_chars=0, reads=[read("pkg/mod.py", 90, 120)], err="Agent exceeded session timeout"), "C1"),
    ("broken edit attempt at the region counts as seen", run(patch_chars=0, edits=[edit("pkg/mod.py", 101, 102, "broken")]), "C1"),
    ("opened gold file, far from region, no edit", run(patch_chars=0, reads=[read("pkg/mod.py", 400, 450)]), "B2"),
    ("never opened a gold file", run(patch_chars=0, reads=[read("pkg/x.py", 1, 50)]), "B1"),
    ("edited only a wrong file", run(edits=[edit("pkg/x.py", 3, 4)]), "B3"),
    ("right file, wrong region", run(edits=[edit("pkg/mod.py", 300, 305), edit("pkg/other.py", 300, 301)]), "B4"),
    ("collection error", run(exit=2, edits=[edit("pkg/mod.py", 104, 105), edit("pkg/other.py", 6, 6)]), "D1"),
    ("missed a gold file", run(edits=[edit("pkg/mod.py", 104, 105)]), "D2"),
    ("right region, wrong fix", run(edits=[edit("pkg/mod.py", 104, 105), edit("pkg/other.py", 6, 6)]), "D3"),
    ("file-level edit tool", run(edits=[dict(step=1, tool="edit_file", file="pkg/mod.py", start=None, end=None, status="applied"),
                                         dict(step=2, tool="edit_file", file="pkg/other.py", start=None, end=None, status="applied")]), "DX"),
]

fails = 0
for name, r, want in CASES:
    got, flags = classify(r)
    ok = got == want
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got} (want {want}) {flags}")
_, fl = classify(run(edits=[edit("pkg/mod.py", 104, 105), edit("pkg/other.py", 6, 6)], checks_after_last_edit=0, vague=True))
assert "no check after last edit" in fl and "title-like issue" in fl, fl
print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
