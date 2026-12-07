"""Replace a range of lines in one file, addressed by line numbers instead of an old_string.

Stdlib only (runs as python3 inside the task sandbox). Why: in our runs every malformed edit_file call lost its
old_string (copying quote-heavy file text into a tool argument breaks the call), while the new text came through.

  --file PATH --start N --end M --text NEW   replace lines N..M (1-indexed, inclusive) with NEW
  --file PATH --start N --end M --delete true  delete lines N..M
  --file PATH --start N --end M              show lines N..M numbered, change nothing
  --file NEW_PATH --start 1 --end 0 --text T  create a new file (parent folders too) with content T

A .py file that compiled before the edit must still compile after it; otherwise nothing is written and the
error is shown. After a write it prints the edited region with line numbers so a miscounted range is visible.
Test files (tests/, test_*.py, *_test.py, conftest.py) are refused: the hidden grader fails a patch that edits them.
Deleting goes through --delete, not an empty --text: in the v11 medium test 26 of 31 calls with text "" reached the harness
garbled (the closing quote of file_path came out as a backtick and swallowed skill_name), against 16 of 192 with text.
"""
from __future__ import annotations

import argparse
import os
import sys

CONTEXT = 3
MAX_SHOW = 80


def _has_py(path: str) -> bool:
    try:
        for entry in os.scandir(path):
            if entry.name.endswith(".py") or (entry.is_dir() and not entry.name.startswith(".")
                                              and any(f.endswith(".py") for f in os.listdir(entry.path))):
                return True
    except OSError:
        pass
    return False


def find_root() -> str:
    # Same discovery as locate/verify: /workspace on the scorer, PWD/PYTHONPATH under the subprocess sandbox.
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    for c in ["/workspace"] + env_dirs:
        if c and os.path.isdir(os.path.join(c, ".git")) and _has_py(c):
            return c
    for c in env_dirs + ["/workspace"]:
        if c and os.path.isdir(c) and _has_py(c):
            return c
    return os.getcwd()


def resolve(root: str, path: str) -> str:
    path = path.strip()
    if path.startswith("/workspace/"):
        path = path[len("/workspace/"):]
    return path if os.path.isabs(path) else os.path.join(root, path)


def numbered(lines: list[str], first: int, last: int) -> str:
    first, last = max(first, 1), min(last, len(lines))
    if last - first + 1 > MAX_SHOW:
        last = first + MAX_SHOW - 1
    return "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(first, last + 1))


def is_test_path(rel: str) -> bool:
    parts = rel.replace("\\", "/").strip("/").split("/")
    base = parts[-1]
    return ("tests" in parts[:-1] or "test" in parts[:-1] or base == "conftest.py" or base == "pytest.ini"
            or (base.startswith("test_") and base.endswith(".py")) or base.endswith("_test.py"))


def compiles(src: str, name: str) -> str | None:
    try:
        compile(src, name, "exec")
        return None
    except SyntaxError as e:
        return f"line {e.lineno}: {e.msg}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", required=False)
    ap.add_argument("--start", required=False)
    ap.add_argument("--end", required=False)
    ap.add_argument("--text", default=None)
    ap.add_argument("--delete", default=None)              # ADK passes a JSON true as "--delete True"
    a, extra = ap.parse_known_args()
    if not a.file or a.start is None:
        print("edit_lines needs args with keys file, start, end and text, for example file set to pkg/mod.py, "
              "start 40, end 42, text set to the new code for lines 40-42. To delete lines 40-42 give delete true "
              "instead of text. Leave out text to only show lines.")
        return 0
    if a.delete is not None and str(a.delete).strip().lower() not in ("", "false", "0", "no", "none"):
        if a.text:
            print("Give either text (to replace the lines) or delete true (to remove them), not both.")
            return 0
        a.text = ""
    try:
        start = int(str(a.start).strip())
        end = int(str(a.end).strip()) if a.end is not None else start
    except ValueError:
        print(f"start and end must be line numbers, got start={a.start!r} end={a.end!r}.")
        return 0
    root = find_root()
    path = resolve(root, a.file)
    if a.text is not None and is_test_path(os.path.relpath(path, root)):
        print(f"REFUSED: {a.file} is a test file. The hidden grader fails any patch that changes tests. "
              "Edit the source code instead.")
        return 0
    if not os.path.isfile(path):
        if a.text is None or start != 1 or end != 0:
            print(f"No such file: {a.file}. To create a new source file use start 1, end 0 and its full text.")
            return 0
        if not os.path.abspath(path).startswith(os.path.abspath(root) + os.sep):
            print(f"REFUSED: {a.file} is outside the repository. Put scratch files in /tmp with run_command.")
            return 0
        text = a.text if a.text.endswith("\n") else a.text + "\n"
        if path.endswith(".py") and compiles(text, a.file):
            print(f"NOT CREATED: the new file would not compile ({compiles(text, a.file)}).")
            return 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        body = text.split("\n")[:-1]
        print(f"Created {a.file} ({len(body)} lines):\n{numbered(body, 1, len(body))}\n"
              "Next: check the change (py_compile, your repro, git diff).")
        return 0
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        raw = fh.read()
    nl = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(nl)
    trailing = raw.endswith(nl)
    if trailing:
        lines = lines[:-1]
    n = len(lines)
    if start < 1 or end < start - 1 or start > n + 1:
        print(f"Bad range {start}-{end}: {a.file} has {n} lines. end may be start-1 to insert before line start.")
        return 0
    end = min(end, n)

    if a.text is None:                                      # show mode
        print(f"{a.file} lines {start}-{end} of {n}:\n{numbered(lines, start, end)}")
        return 0

    text = a.text[:-1] if a.text.endswith("\n") else a.text
    new_block = text.split("\n") if text != "" else []
    new_block = [ln.rstrip("\r") for ln in new_block]
    new_lines = lines[: start - 1] + new_block + lines[end:]
    new_raw = nl.join(new_lines) + (nl if trailing or not new_lines else "")

    if path.endswith(".py"):
        before = compiles(raw, a.file)
        after = compiles(new_raw, a.file)
        if before is None and after is not None:
            last_new = start + len(new_block) - 1
            print(f"NOT APPLIED: the file would no longer compile ({after}). Lines {start}-{end} are unchanged.\n"
                  f"Your new text as it would land:\n"
                  f"{numbered(new_lines, start - CONTEXT, max(last_new, start) + CONTEXT)}\n"
                  "Check the range and the indentation, then call edit_lines again.")
            return 0

    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(new_raw)
    old_shown = "\n".join(f"  - {ln}" for ln in lines[start - 1: end][:MAX_SHOW]) or "  (nothing: inserted)"
    last_new = start + len(new_block) - 1
    warn = ""
    if new_block and start <= end:
        old_first, new_first = lines[start - 1], new_block[0]
        ind_old = len(old_first) - len(old_first.lstrip())
        ind_new = len(new_first) - len(new_first.lstrip())
        if old_first.strip() and new_first.strip() and ind_old != ind_new:
            warn = (f"\nNote: the first new line is indented {ind_new} spaces, the line it replaced had {ind_old}. "
                    "Make sure that is intended.")
    print(f"Replaced lines {start}-{end} of {a.file} ({end - start + 1} old -> {len(new_block)} new lines).\n"
          f"Removed:\n{old_shown}\nNow:\n{numbered(new_lines, start - CONTEXT, max(last_new, start - 1) + CONTEXT)}"
          f"{warn}\nNext: check the change (py_compile, your repro, git diff).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
