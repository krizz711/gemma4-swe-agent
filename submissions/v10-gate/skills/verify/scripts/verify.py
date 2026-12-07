"""Check the current edit in one call: compile the changed files, then run the nearest existing tests.

Stdlib only (runs as python3 inside the task sandbox). Steps:
  1. `git diff` against HEAD: changed non-test .py files and the function names around each hunk.
  2. `py_compile` every changed file; a syntax error stops here with file:line.
  3. Pick the existing test files most related to the change (file name and content mentions of the
     changed module and functions), or the files given with --tests, and run pytest on them with the
     grader's own flags.
  4. Re-run only the failing tests on the unchanged code (a git worktree of HEAD under /tmp) and report
     which failures the change introduced and which already existed.
  5. Cache the result by diff + test selection in /tmp, so re-running on unchanged code costs nothing.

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
    if not scored:
        # Fallback: the changed files' folder names (fastapi/security/utils.py -> test files named *security*).
        dirs = {p.lower() for f in files for p in f.split("/")[1:-1] if p.lower() not in GENERIC}
        for t in test_files(root):
            base = os.path.basename(t)[:-3].lower()
            hits = sum(1 for d in dirs if d in base)
            if hits:
                scored.append((hits, -len(base), t))
    scored.sort(reverse=True)
    return [t for _, _, t in scored[:k]]


# The grader's own flags (swegemma/harness/verification.py); keep going past the first failure so
# every failing test can be checked against the unchanged code.
PYTEST_FLAGS = ["-q", "-p", "no:anyio", "-p", "no:cacheprovider", "-o", "timeout=0",
                "-o", "python_classes=Test* *Test", "--maxfail=25", "--continue-on-collection-errors"]
FAIL_RE = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.M)
BASE_TIMEOUT = int(os.environ.get("VERIFY_BASE_TIMEOUT", "90"))


def run_pytest(cwd: str, targets: list[str], timeout: int):
    cmd = [sys.executable, "-s", "-m", "pytest", *targets, *PYTEST_FLAGS]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONNOUSERSITE="1"))
    body = r.stdout + "\n" + r.stderr
    return r.returncode, body, list(dict.fromkeys(m.group(1) for m in FAIL_RE.finditer(body)))


def base_failures(root: str, failed: list[str]):
    """Which of `failed` also fail on the unchanged code (HEAD)? None if that cannot be determined.

    Runs in a separate `git worktree` under /tmp, so the working tree with the agent's patch is never touched.
    """
    head = git(root, "rev-parse", "HEAD").strip()[:12]
    if not head:
        return None
    wt = f"/tmp/verify_base/{head}"
    if not os.path.isdir(wt):
        os.makedirs("/tmp/verify_base", exist_ok=True)
        subprocess.run(["git", "worktree", "add", "--detach", "-f", wt, "HEAD"], cwd=root,
                       capture_output=True, text=True, timeout=120)
    if not os.path.isdir(wt):
        return None
    try:
        rc, _body, base_failed = run_pytest(wt, failed, BASE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None
    # 0/1 = tests ran; 2 with listed errors = collection errors (e.g. a missing test dependency), which
    # still tells us the file is broken without the change too. Anything else: no reliable comparison.
    if rc not in (0, 1) and not (rc == 2 and base_failed):
        return None
    return set(base_failed)


def clip(text: str) -> str:
    """Keep the head (what changed) and the tail (the failure) when output is long."""
    if len(text) <= MAX_OUT:
        return text
    return text[:700] + "\n...\n" + text[-(MAX_OUT - 710):]


def tail(text: str, n: int) -> str:
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines[-n:])


def _sup() -> None:
    """Count this call for the sh skill's supervisor."""
    import json, tempfile
    p = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(), ".supervisor.json")
    try:
        with open(p) as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {"calls": 0, "reads": 0, "searches": 0, "exps": 0, "edited": False, "regions": {}, "order": []}
    st["calls"] = st.get("calls", 0) + 1
    try:
        with open(p, "w") as f:
            json.dump(st, f)
    except OSError:
        pass


def main(argv=None) -> int:
    _sup()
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

    t0 = time.time()
    try:
        rc, body, failed = run_pytest(root, tests, PYTEST_TIMEOUT)
        took = f"{time.time() - t0:.0f}s"
        passed = re.search(r"(\d+) passed", body)
        n_pass = passed.group(1) if passed else "0"
        if rc == 0:
            res = [f"Tests: PASSED ({n_pass} passed) in {took}: {' '.join(tests)}"]
        elif rc == 5:
            res = [f"Tests: NO TESTS RAN in {took}: {' '.join(tests)}"]
        else:
            # A failure is only evidence against the change if the same test passes without it.
            pre = base_failures(root, failed) if failed else None
            if pre is None:
                res = [f"Tests: FAILED in {took}: {' '.join(tests)}", tail(body, 20),
                       "Could not check whether these failures already exist without your change. Fix the code if the "
                       "failure shows a bug in your change; never edit tests."]
            else:
                new = [f for f in failed if f not in pre]
                old = [f for f in failed if f in pre]
                if not new:
                    res = [f"Tests: OK for your change ({n_pass} passed) in {took}: {' '.join(tests)}. "
                           f"The {len(old)} failing test(s) fail the same way without your change (pre-existing; ignore): "
                           + ", ".join(old[:5])]
                else:
                    res = [f"Tests: FAILED in {took}: {len(new)} test(s) fail only with your change: " + ", ".join(new[:6])]
                    if old:
                        res.append(f"({len(old)} other failing test(s) also fail without your change; ignore those.)")
                    res.append(tail(body, 20))
                    res.append("Fix the code if this shows a bug in your change (never edit tests). If the test asserts "
                               "the old behaviour that the issue asks to change, the failure is expected and you may submit.")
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
