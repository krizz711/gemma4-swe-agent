"""Check the current edit in one call: compile the changed files, then run the nearest existing tests.

Stdlib only (runs as python3 inside the task sandbox). Steps:
  1. `git diff` against HEAD: changed non-test .py files and the function names around each hunk.
  2. `py_compile` every changed file; a syntax error stops here with file:line.
  3. Pick the existing test files most related to the change (file name and content mentions of the
     changed module and functions), or the files given with --tests, and run pytest on them with the
     grader's own flags, stopping at the first failure.
  4. Cache the result by diff + test selection in /tmp, so re-running on unchanged code costs nothing.

Options: --tests "a.py b.py" (explicit test files), --k N (number of test files, default 3), --root DIR
"""
from __future__ import annotations

import argparse
import hashlib
import os
import py_compile
import re
import subprocess
import sys
import time

TEST_DIRS = {"tests", "test", "testing"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist", ".tox", ".nox"}
GENERIC = {"utils", "util", "core", "base", "main", "init", "__init__", "helpers", "common", "types", "models"}
MAX_OUT = 3000
PYTEST_TIMEOUT = int(os.environ.get("VERIFY_PYTEST_TIMEOUT", "150"))
CACHE_DIR = "/tmp/verify_cache"
HUNK_FN_RE = re.compile(r"^@@ .*? @@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
DEF_RE = re.compile(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")


def _has_py(path: str) -> bool:
    try:
        for entry in os.scandir(path):
            if entry.name.endswith(".py") or (entry.is_dir() and not entry.name.startswith(".")
                                              and any(f.endswith(".py") for f in os.listdir(entry.path))):
                return True
    except OSError:
        pass
    return False


def find_root(explicit: str | None) -> str:
    if explicit:
        return explicit
    # Same discovery as locate: /workspace on the scorer, PWD/PYTHONPATH under the subprocess sandbox.
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    for c in ["/workspace"] + env_dirs:
        if c and os.path.isdir(os.path.join(c, ".git")) and _has_py(c):
            return c
    for c in env_dirs + ["/workspace"]:
        if c and os.path.isdir(c) and _has_py(c):
            return c
    return os.getcwd()


def git(root: str, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60)
    return r.stdout


def is_test_path(p: str) -> bool:
    parts = p.split("/")
    name = parts[-1]
    return bool(set(parts[:-1]) & TEST_DIRS) or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def changed(root: str):
    """Changed and new non-test .py files, plus function/class names touched by the diff."""
    tracked = [p for p in git(root, "diff", "--name-only", "HEAD").split() if p.endswith(".py")]
    untracked = [p for p in git(root, "ls-files", "--others", "--exclude-standard").split()
                 if p.endswith(".py") and not os.path.basename(p).startswith(".")]
    files = [p for p in dict.fromkeys(tracked + untracked) if not is_test_path(p) and os.path.exists(os.path.join(root, p))]
    names = []
    for line in git(root, "diff", "-U0", "HEAD", "--", *files).splitlines() if files else []:
        m = HUNK_FN_RE.match(line) or DEF_RE.match(line)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return files, names


def test_files(root: str):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
        for f in filenames:
            p = f if rel == "." else f"{rel}/{f}"
            if f.endswith(".py") and f != "conftest.py" and is_test_path(p) and (f.startswith("test") or f.endswith("_test.py")):
                out.append(p)
    return out


def pick_tests(root: str, files: list[str], names: list[str], k: int) -> list[str]:
    stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    mods = [f[:-3].replace("/", ".") for f in files]
    scored = []
    for t in test_files(root):
        base = os.path.basename(t)[:-3].lower()
        s = 0.0
        for st in stems:
            if st.lower() in GENERIC:
                continue
            if base in (f"test_{st.lower()}", f"{st.lower()}_test"):
                s += 10
            elif st.lower() in base:
                s += 4
        try:
            text = open(os.path.join(root, t), encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for m in mods:
            if m in text:
                s += 3
        for n in names:
            c = len(re.findall(rf"\b{re.escape(n)}\b", text))
            if c:
                s += 2 + min(c, 10) * 0.3
        if s > 0:
            scored.append((s, -len(text), t))
    scored.sort(reverse=True)
    return [t for _, _, t in scored[:k]]


def clip(text: str) -> str:
    """Keep the head (what changed) and the tail (the failure) when output is long."""
    if len(text) <= MAX_OUT:
        return text
    return text[:700] + "\n...\n" + text[-(MAX_OUT - 710):]


def tail(text: str, n: int) -> str:
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines[-n:])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--root")
    a, unknown = ap.parse_known_args(argv)
    if not a.tests:
        loose = [t for t in unknown if t.endswith(".py")]
        a.tests = " ".join(loose) or None
    root = find_root(a.root)
    files, names = changed(root)
    out = []
    if not files:
        print("verify: no changed source files yet (git diff is empty). Edit the fix first.")
        return 0
    out.append(f"Changed: {', '.join(files)}" + (f"  (functions: {', '.join(names[:8])})" if names else ""))

    for f in files:
        try:
            py_compile.compile(os.path.join(root, f), doraise=True)
        except py_compile.PyCompileError as e:
            out.append(f"SYNTAX ERROR in {f}:\n{tail(str(e.msg), 6)}")
            out.append("Fix the syntax error before anything else.")
            print(clip("\n".join(out)))
            return 0
    out.append("Compile: OK")

    tests = a.tests.split() if a.tests else pick_tests(root, files, names, a.k)
    if not tests:
        out.append("No related existing test file found. Re-read your change against the issue, then submit.")
        print(clip("\n".join(out)))
        return 0

    key = hashlib.sha1((git(root, "diff", "HEAD") + "|".join(tests)).encode()).hexdigest()[:16]
    cache = os.path.join(CACHE_DIR, key)
    if os.path.exists(cache):
        out.append("(Same code and tests as a previous verify run; cached result below. Change the code before re-running.)")
        out.append(open(cache).read())
        print(clip("\n".join(out)))
        return 0

    # The grader's own flags (swegemma/harness/verification.py), plus -x to stop at the first failure.
    cmd = [sys.executable, "-s", "-m", "pytest", *tests, "-x", "-q", "-p", "no:anyio", "-p", "no:cacheprovider",
           "-o", "timeout=0", "-o", "python_classes=Test* *Test"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=PYTEST_TIMEOUT,
                           env=dict(os.environ, PYTHONNOUSERSITE="1"))
        body = r.stdout + "\n" + r.stderr
        status = "PASSED" if r.returncode == 0 else ("NO TESTS RAN" if r.returncode == 5 else "FAILED")
        res = [f"Tests: {status} in {time.time() - t0:.0f}s: {' '.join(tests)}"]
        if status == "FAILED":
            res.append(tail(body, 25))
            res.append("If a failure is caused by your change, fix the code (never the tests). "
                       "If it is unrelated to the issue (for example a missing fixture or network), you may submit.")
        else:
            res.append(tail(body, 3))
    except subprocess.TimeoutExpired:
        res = [f"Tests: TIMED OUT after {PYTEST_TIMEOUT}s on {' '.join(tests)}; pass a smaller file with --tests."]
    text = "\n".join(res)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cache, "w") as fh:
            fh.write(text)
    except OSError:
        pass
    out.append(text)
    print(clip("\n".join(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
