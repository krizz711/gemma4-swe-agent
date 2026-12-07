"""Unit tests for consistency.consistent(): positives AND negatives for every kind. Usage: python tools/teacher/test_consistency.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import consistent, kind  # noqa: E402


def rc(cmd):
    return {"name": "run_command", "arguments": {"command": cmd}}


def ed(f, s, e, t):
    return {"name": "run_skill_script", "arguments": {"skill_name": "edit-lines", "file_path": "scripts/edit_lines.py",
                                                      "args": {"file": f, "start": s, "end": e, "text": t}}}


SUB = {"name": "submit_patch", "arguments": {}}
W1 = "cat > /tmp/repro.py << 'EOF'\nfrom pkg import parse\nprint(parse('a,b'))\nEOF"
CASES = [
    # search
    (rc("grep -rn 'def parse_header' ."), rc("git grep -n \"parse_header\" -- '*.py' | head -20"), True, "search: same pattern"),
    (rc("grep -rn 'def parse_header' ."), rc("git grep -n \"render\" -- '*.py'"), False, "search: different pattern"),
    (rc("grep -rn 'def parse_header' ."), rc("grep -rn 'header' ."), False, "search: only a weaker shared word"),
    (rc("grep -rn 'def parse_header' ."), rc("grep -rn 'parse_header' tests/"), False, "search: different scope"),
    (rc("grep -rn 'def parse_header' ."), rc("grep -rn 'parse_header' ./"), True, "search: . and ./ are the same scope"),
    (rc('grep -r "parse_header" --include="*.py" src/'), rc("git grep -n parse_header -- src/"), True, "search: same src/ scope"),
    (rc("grep -rn 'parse_header' src"), rc("grep -rn 'parse_header' tests"), False, "search: bare src vs tests (review case)"),
    (rc("grep -rn 'parse_header' src"), rc("grep -rn 'parse_header' src/"), True, "search: src and src/ are one scope"),
    (rc("grep -rn parse_header src"), rc("grep -rn 'parse_header' src/"), True, "search: unquoted pattern is not a path"),
    (rc("grep -A 3 -rn parse_header src"), rc("grep -rn parse_header src"), True, "search: -A value is not the pattern"),
    (rc("grep -e parse_header src"), rc("grep -rn parse_header src"), True, "search: -e gives the pattern"),
    (rc("grep -e parse_header src"), rc("grep -rn parse_header tests"), False, "search: -e form, other dir"),
    (rc("find src -name '*.py' | xargs grep -l parse_header"), rc("find tests -name '*.py' | xargs grep -l parse_header"),
     False, "search: find roots differ"),
    (rc("find . -name *.py -exec grep -l parse_header {} +"), rc("grep -rln parse_header ."), True,
     "search: unquoted glob is a filter, both whole repo"),
    (rc("git grep -n parse_header -- '*.py'"), rc("git grep -n parse_header"), True, "search: pathspec glob is a filter"),
    (rc("git grep -n parse_header -- src"), rc("git grep -n parse_header -- tests"), False, "search: git grep dirs differ"),
    (rc("ls src"), rc("ls tests"), False, "search: ls of different dirs"),
    (rc("grep -n 'parse_header|test' src"), rc("grep -n 'parse_header|test' tests"), False,
     "search: | inside a quoted pattern (review case)"),
    (rc("grep -n 'parse_header|test' src"), rc('grep -n "parse_header|test" src/'), True, "search: quoted | same dir"),
    (rc("grep -n 'a;b_token' src"), rc("grep -n 'a;b_token' tests"), False, "search: ; inside a quoted pattern"),
    (rc("grep -rn 'parse_header' src | head -5"), rc("grep -rn 'parse_header' src"), True, "search: a real pipe after the quote"),
    (rc('grep -rn "P0" --include="*.py" .'), rc('git grep -n "P0" -- "*.py"'), True, "search: short pattern kept"),
    (rc('grep -rn "P0" --include="*.py" .'), rc('git grep -n "P1" -- "*.py"'), False, "search: other short pattern"),
    (rc("ls -la"), rc("ls -la"), True, "search: identical listing"),
    (rc('find . -name "*.py" | head -20'), rc("ls -la"), False, "search: different listing"),
    # read
    (rc("nl -ba pkg/a.py | sed -n '40,80p'"), rc("nl -ba pkg/a.py | sed -n '30,90p'"), True, "read: covering range"),
    (rc("nl -ba pkg/a.py | sed -n '40,80p'"), rc("nl -ba pkg/a.py | sed -n '1,45p'"), False, "read: barely overlapping"),
    (rc("nl -ba pkg/a.py | sed -n '40,80p'"), rc("nl -ba pkg/b.py | sed -n '40,80p'"), False, "read: other file"),
    (rc("nl -ba pkg/a.py | sed -n '40,80p'"), rc("cat pkg/a.py"), False, "read: whole-file read is a different call"),
    (rc("cat pkg/a.py"), rc("nl -ba pkg/a.py"), True, "read: both whole file"),
    # edit
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 41, 41, "    return x + 1"), True, "edit: same region+text"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 41, 41, "    raise ValueError('bad input here')"), False,
     "edit: same region, different fix"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 200, 201, "    return x + 1"), False, "edit: far region"),
    # scripts
    (rc(W1), rc(W1.replace("a,b", "a, b")), True, "script_write: same path, near-same content"),
    (rc(W1), rc("cat > /tmp/check.py << 'EOF'\nimport os\nprint(os.getcwd())\nEOF"), False,
     "script_write: different script"),
    (rc("timeout 60 python /tmp/repro.py"), rc("python /tmp/repro.py"), True, "script_run: same script"),
    (rc("timeout 60 python /tmp/repro.py"), rc("python /tmp/repro.py --verbose"), False, "script_run: different arguments"),
    (rc("timeout 60 python /tmp/repro.py"), rc("python /tmp/repro.py 2>&1 | head -50"), True, "script_run: output plumbing only"),
    (rc("python /tmp/repro.py 'a|b'"), rc("python /tmp/repro.py 'a|c'"), False, "script_run: quoted args with | differ"),
    (rc("python /tmp/repro.py 'a|b'"), rc("python /tmp/repro.py 'a|b' > /tmp/out.txt"), True, "script_run: redirect only"),
    (rc("timeout 60 python /tmp/repro.py"), rc("python /tmp/check.py"), False, "script_run: different script"),
    # compile / diff / submit
    (rc("python -m py_compile pkg/a.py"), rc("python -m py_compile pkg/a.py"), True, "compile: same target"),
    (rc("python -m py_compile pkg/a.py"), rc("python -m py_compile pkg/b.py"), False, "compile: different target"),
    (rc("git diff"), rc("git diff"), True, "diff: plain"),
    (rc("git diff -- src/file_a.py"), rc("git diff -- src/file_b.py"), False, "diff: different file targets (review case)"),
    (rc("git diff"), rc("git diff -- src/a.py"), False, "diff: whole tree vs one file"),
    (rc("git diff -- src/a.py"), rc("git diff src/a.py"), True, "diff: same target, with or without --"),
    (rc("git diff"), rc("git diff HEAD"), True, "diff: HEAD is the same working-tree diff here"),
    (rc("git diff"), rc("git diff --cached"), False, "diff: --cached shows staged only"),
    (rc("git diff -- src/a.py"), rc("git diff -- src/a.py | head -40"), True, "diff: real pipe after the target"),
    (rc("python -m py_compile pkg/a.py"), rc("python -m py_compile pkg/a.py && python /tmp/x.py"), False,
     "compound: a chained second action is a different call"),
    (rc("grep -rn 'parse_header' ."), rc("grep -rn 'parse_header' . ; ls"), False, "compound: ; chains two actions"),
    (rc("grep -rn 'a&&b_token' ."), rc("grep -rn 'a&&b_token' ."), True, "compound: && inside quotes is not chaining"),
    (rc('grep -rn "parse_header" . || echo "No match"'), rc("grep -rn 'parse_header' ."), True,
     "|| echo on no match is the same search"),
    (rc("grep -rn 'parse_header' . || ls"), rc("grep -rn 'parse_header' ."), False, "|| ls is a second action"),
    (rc("grep -rn 'parse_header' . || echo none && ls"), rc("grep -rn 'parse_header' ."), False,
     "|| echo followed by another command is compound"),
    (rc("timeout 60 python /tmp/repro.py"), rc("python /tmp/repro.py 2>&1"), True, "compound: 2>&1 is not a background &"),
    (rc(r'find . -name "*.py" -exec grep -l "parse_header" {} \;'), rc('find . -name "*.py" -exec grep -l "parse_header" {} +'),
     True, r"find -exec ... \; is one command, not two"),
    (rc(r'find src -name "*.py" -exec grep -l "parse_header" {} \;'), rc(r'find tests -name "*.py" -exec grep -l "parse_header" {} \;'),
     False, r"find -exec \; with different roots"),
    (rc("git diff"), rc("git diff --stat"), False, "diff: --stat does not show the change"),
    (rc("git diff"), rc("git status"), False, "diff vs status"),
    (SUB, {"name": "submit_patch", "arguments": "{}"}, True, "submit"),
    # other: fail closed
    (rc("echo hello"), rc("rm -rf /tmp/example"), False, "other: unrelated commands"),
    (rc("echo hello"), rc("echo hello"), False, "other: even identical unknown commands fail closed"),
    (rc("git diff"), SUB, False, "different kinds"),
    ({"name": "run_skill_script", "arguments": {"skill_name": "verify", "file_path": "scripts/verify.py"}},
     rc("python -m py_compile pkg/a.py"), False, "verify skill is not the teacher's compile step"),
]


# region_only (stage B edits): the same file and an overlapping region match whatever the text; nothing else changes
REGION_CASES = [
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 41, 41, "    raise ValueError('bad input here')"), True,
     "region_only: same region, different fix"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 46, 47, "    y = 2"), True, "region_only: within 5 lines"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/a.py", 49, 50, "    y = 2"), False, "region_only: 7 lines away"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), ed("pkg/b.py", 40, 42, "    return x + 1"), False, "region_only: other file"),
    (ed("pkg/a.py", 40, 42, "    return x + 1"), rc("nl -ba pkg/a.py | sed -n '35,50p'"), False,
     "region_only: a read of the region is not an edit"),
    (rc("nl -ba pkg/a.py | sed -n '40,80p'"), rc("nl -ba pkg/a.py | sed -n '1,45p'"), False,
     "region_only: reads stay strict"),
    (rc(W1), rc("cat > /tmp/check.py << 'EOF'\nimport os\nprint(os.getcwd())\nEOF"), False,
     "region_only: scripts stay strict"),
]


def main() -> int:
    bad = 0
    for cases, kw in ((CASES, {}), (REGION_CASES, {"region_only": True})):
        for t, m, want, why in cases:
            got = consistent(t, m, **kw)
            if got != want:
                bad += 1
                print(f"FAIL {why}: got {got}, kinds {kind(t)[0]} / {kind(m)[0]}")
    n = len(CASES) + len(REGION_CASES)
    print(f"{n - bad}/{n} pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
