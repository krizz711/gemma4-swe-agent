"""Run one shell command in the repository, and supervise: notice when the run keeps reading without editing.

Stdlib only (runs as python3 inside the task sandbox). It replaces the run_command tool, so every command's output
passes through here and can carry a supervisor line. Why: in 485 recorded runs, once Gemma edited at all it solved
40-55% of tasks whatever the call number, while the 37% of runs that never edited solved none; and the harness's
own budget warning in tool outputs did not change when it first edited (about 6% per call before and after).

  --cmd "COMMAND"   run COMMAND with bash in the repository root (240 s limit), print stdout, exit code and stderr

State lives in $TMPDIR/.supervisor.json and is shared with edit-lines and verify, which count their own calls.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile

MAX_OUT = 5000            # the harness's run_command limit
MAX_ERR = 2000
TIMEOUT = 220             # below the 240 s script limit, so a hang still returns our own message
NUDGE_READS = 4           # reads/searches with an empty diff before every read output carries the nudge
GATE_CALL = 16            # from this counted call on, with an empty diff, reading is closed until a file changes
SHOW_MAX = 60             # lines of the most-read region shown when the gate closes
BUDGET = 28


def tmpdir() -> str:
    return os.environ.get("TMPDIR") or tempfile.gettempdir()


STATE = os.path.join(tmpdir(), ".supervisor.json")


def load() -> dict:
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"calls": 0, "reads": 0, "searches": 0, "exps": 0, "edited": False, "regions": {}, "order": []}


def save(st: dict) -> None:
    try:
        with open(STATE, "w") as f:
            json.dump(st, f)
    except OSError:
        pass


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
    # Same discovery as edit-lines/verify: /workspace on the scorer, PWD/PYTHONPATH under the subprocess sandbox.
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    for c in ["/workspace"] + env_dirs:
        if c and os.path.isdir(os.path.join(c, ".git")) and _has_py(c):
            return c
    for c in env_dirs + ["/workspace"]:
        if c and os.path.isdir(c) and _has_py(c):
            return c
    return os.getcwd()


def translate(cmd: str, root: str) -> str:
    """The subprocess sandbox rewrites /workspace and /tmp inside run_command; a script's own bash does not."""
    if root != "/workspace":
        cmd = re.sub(r"(?<![\w.-])/workspace(?![\w.-])", lambda m: root, cmd)
    t = tmpdir()
    if t != "/tmp":
        cmd = re.sub(r"(?<![\w.-])/tmp(?![\w.-])", lambda m: t, cmd)
    return cmd


def is_test(path: str) -> bool:
    return bool(re.search(r"(^|/)(tests?/|testing/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)", path))


def kind_of(cmd: str):
    """-> (kind, file, start, end); kind in read/search/exp/test/diff/notes/other."""
    if "/tmp/notes" in cmd or ".supervisor" in cmd:
        return "notes", None, None, None
    m = re.search(r"nl -ba\s+(\S+\.py)\s*\|\s*sed -n\s+['\"]?(\d+),(\d+)p", cmd)
    if m:
        return "read", m.group(1), int(m.group(2)), int(m.group(3))
    m = re.search(r"sed -n\s+['\"]?(\d+),(\d+)p['\"]?\s+(\S+\.py)", cmd)
    if m:
        return "read", m.group(3), int(m.group(1)), int(m.group(2))
    m = re.search(r"(?:^|[\s;&|(])(?:cat|nl|head|tail)\s+(?:-\S+\s+)*(\S+\.py)\b", cmd)
    if m and "<<" not in cmd:
        return "read", m.group(1), None, None
    if re.search(r"\bgit (diff|status)\b", cmd):
        return "diff", None, None, None
    if re.search(r"\bpytest\b|-m unittest", cmd):
        return "test", None, None, None
    if re.search(r"\bpython3?\b", cmd):
        return "exp", None, None, None
    if re.search(r"\b(grep|rg|find|ls|tree)\b", cmd):
        return "search", None, None, None
    return "other", None, None, None


def norm(path: str, root: str) -> str:
    path = path.strip("'\"")
    for pre in (root.rstrip("/") + "/", "/workspace/"):
        if path.startswith(pre):
            path = path[len(pre):]
    return re.sub(r"^(\./)+", "", path)


def tree_changed(root: str, st: dict) -> bool:
    if st.get("edited"):
        return True
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", ".", ":(exclude)*test*"], cwd=root,
                       capture_output=True)
    return r.returncode == 1


def most_read(st: dict):
    """The source region the run has read most (ties go to the most recent): (file, start, end) or None."""
    best, best_key = None, None
    for i, key in enumerate(st.get("order", [])):
        n = st["regions"].get(key, 0)
        if best is None or (n, i) >= best:
            best, best_key = (n, i), key
    if not best_key:
        return None
    f, a, b = best_key.split("|")
    return f, (int(a) if a else None), (int(b) if b else None)


def show_region(root: str, region) -> str:
    f, a, b = region
    try:
        with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
            lines = fh.read().split("\n")
    except OSError:
        return ""
    a = a or 1
    b = min(b or a + SHOW_MAX - 1, len(lines), a + SHOW_MAX - 1)
    return f"{f} lines {a}-{b}:\n" + "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(a, b + 1))


def run(cmd: str, root: str):
    p = subprocess.Popen([os.environ.get("SH_BASH", "bash"), "-c", cmd], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", start_new_session=True)
    try:
        out, err = p.communicate(timeout=TIMEOUT)
        return p.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            p.kill()
        out, err = p.communicate()
        return -9, out, err, True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--command", default=None)
    a, rest = ap.parse_known_args()
    cmd = a.cmd or a.command or " ".join(rest)
    if not cmd or not cmd.strip():
        print('sh needs args with the key cmd, for example {"cmd": "git grep -n \\"def main\\" -- \'*.py\'"}.')
        return 0
    root = find_root()
    st = load()
    # Each task has its own sandbox tmp; still, never carry counts into another task's repository.
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    key = f"{root}@{head}"
    if st.get("key") not in (None, key):
        st = {"calls": 0, "reads": 0, "searches": 0, "exps": 0, "edited": False, "regions": {}, "order": []}
    st["key"] = key
    st["calls"] = st.get("calls", 0) + 1
    kind, f, s, e = kind_of(cmd)
    changed = tree_changed(root, st)

    if not changed and st["calls"] >= GATE_CALL and kind in ("read", "search", "exp", "test", "other"):
        save(st)
        region = most_read(st)
        msg = (f"SUPERVISOR: {st['calls']} of {BUDGET} calls used and no source file is changed yet. This command was "
               "NOT run. Runs that end without an edit score zero; runs that edit score about half the time. "
               "Commands are closed until a source file changes. Make your best fix now with edit-lines "
               "(args file, start, end, text); after that every command works again and you can refine it.")
        if region:
            msg += "\nThe code you read most, with the line numbers edit-lines needs:\n" + show_region(root, region)
        print(msg)
        return 0

    if kind == "read" and f:
        rel = norm(f, root)
        if not is_test(rel):
            key = f"{rel}|{s or ''}|{e or ''}"
            st["regions"][key] = st["regions"].get(key, 0) + 1
            st["order"] = [k for k in st.get("order", []) if k != key] + [key]
        st["reads"] = st.get("reads", 0) + 1
    elif kind == "search":
        st["searches"] = st.get("searches", 0) + 1
    elif kind == "exp":
        st["exps"] = st.get("exps", 0) + 1
    save(st)

    rc, out, err, timed_out = run(translate(cmd, root), root)
    text = out[:MAX_OUT] + (f"\n[output cut at {MAX_OUT} characters]" if len(out) > MAX_OUT else "")
    if timed_out:
        text += f"\n[timed out after {TIMEOUT}s and was killed]"
    if rc != 0 and not timed_out:
        text += f"\n[exit code {rc}]"
    if err.strip():
        text += "\n[stderr]\n" + err[-MAX_ERR:]
    text = text if text.strip() else "(no output)"
    # The nudge goes ABOVE the output: in the replay, a line appended after the output was mentioned in the
    # model's thinking in 9 of 438 ignored cases, so it is mostly not seen at the end.
    if not changed and kind in ("read", "search") and st["reads"] + st["searches"] >= NUDGE_READS:
        region = most_read(st)
        where = ""
        if region:
            where = f" ({region[0]}" + (f" lines {region[1]}-{region[2]}" if region[1] else "") + ")"
        text = (f"SUPERVISOR: {st['reads']} reads and {st['searches']} searches, and the diff is still empty "
                f"(call {st['calls']} of {BUDGET}; from call {GATE_CALL} commands are closed until a source file "
                f"changes). You have already read the code that matters{where}: make your best fix now with "
                "edit-lines. You can refine it afterwards.\n\n" + text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
