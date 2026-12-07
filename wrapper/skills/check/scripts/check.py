"""check: deterministic patch inspection, called once by the agent after it edits (no arguments).

Stdlib only; runs as python3 in the task sandbox and never modifies the working tree. It reports, in under ~60 lines:
  1. DIFF      the source files and functions the patch changes; a warning if a test file is edited (the grader resets
               test files, so such edits are lost).
  2. COMPLETE  other definitions of each changed function elsewhere in the package (parallel implementations such as
               compat copies), call sites that no longer match a changed signature, and new public names a package
               __init__ or __all__ may need to export. These are hints, not rules: the agent decides.
  3. REGRESS   the existing tests that import a changed module, run once with a time cap; failures are printed with their
               first assertion or error line. Pre-existing failures are possible and are labelled as such when the test
               does not touch changed code.
Each part can be switched off below, so ablations are separate bundles that differ in one constant.
Why (research/ROOT_CAUSE_ANALYSIS.md, E1): part of our wrong patches are incomplete multi-file changes or regressions
that a deterministic check can see, while a check the agent writes itself tests its own reading of the issue.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time

DIFF, COMPLETE, REGRESS = True, True, True
TEST_SECONDS, MAX_TEST_FILES, MAX_HINTS = 45, 3, 6     # 27 Nov: 60 s / 4 files -> 45 s / 3 files (12-hour runtime margin)
INDEX_SECONDS, MAX_FILES = 8, 2500                     # cap the COMPLETE scan on large repositories
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".tox", ".nox", ".venv", "venv", "env", "build", "dist", "site-packages",
             ".mypy_cache", ".pytest_cache", ".eggs", "docs", "doc", "examples"}
COMMON = {"get", "set", "run", "main", "call", "update", "close", "open", "read", "write", "items", "keys", "values", "copy",
          "parse", "load", "dump", "save", "init", "setup", "start", "stop", "reset", "build", "render", "apply"}


def has_py(path):
    try:
        return any(e.name.endswith(".py") or (e.is_dir() and not e.name.startswith(".")) for e in os.scandir(path))
    except OSError:
        return False


def find_root():
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    for c in ["/workspace"] + env_dirs:
        if c and os.path.isdir(os.path.join(c, ".git")) and has_py(c):
            return c
    return os.getcwd()


def git(root, *args, timeout=20):
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def is_test(rel):
    parts = rel.replace("\\", "/").split("/")
    base = parts[-1]
    return ("tests" in parts[:-1] or "test" in parts[:-1] or "testing" in parts[:-1] or base == "conftest.py"
            or (base.startswith("test_") and base.endswith(".py")) or base.endswith("_test.py"))


def changed_files(root):
    names = set(git(root, "diff", "--name-only", "HEAD").split())
    for line in git(root, "status", "--porcelain").splitlines():
        if line.startswith("??") and line.rstrip().endswith(".py"):
            names.add(line[3:].strip())
    return sorted(n for n in names if n and not n.startswith((".adk_exec", "pytest.ini", "conftest.py")))


def changed_lines(root, rel):
    out, lines = git(root, "diff", "-U0", "HEAD", "--", rel), set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, n = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + max(n, 1)))
    if not out and os.path.isfile(os.path.join(root, rel)):   # untracked new file: every line is new
        lines.update(range(1, 10 ** 6))
    return lines


def defs_of(src):
    """{qualname: (lineno, end_lineno, signature)} for functions and classes."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return {}
    out = {}

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{ch.name}" if prefix else ch.name
                sig = ""
                if not isinstance(ch, ast.ClassDef):
                    a = ch.args
                    names = [x.arg for x in a.posonlyargs + a.args] + (["*" + a.vararg.arg] if a.vararg else []) + \
                            [x.arg for x in a.kwonlyargs] + (["**" + a.kwarg.arg] if a.kwarg else [])
                    sig = f"({', '.join(names)})"
                out[q] = (ch.lineno, getattr(ch, "end_lineno", ch.lineno), sig)
                visit(ch, q)
            else:
                visit(ch, prefix)
    visit(tree, "")
    return out


def module_of(rel):
    p = rel[:-3] if rel.endswith(".py") else rel
    for pre in ("src/", "lib/"):
        if p.startswith(pre):
            p = p[len(pre):]
    p = p.replace("/", ".")
    return p[:-9] if p.endswith(".__init__") else p


def py_files(root, limit=MAX_FILES):
    n = 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for f in sorted(files):
            if f.endswith(".py") and not f.startswith(".adk_exec"):
                yield os.path.relpath(os.path.join(d, f), root).replace("\\", "/")
                n += 1
                if n >= limit:
                    return


def read(root, rel):
    try:
        return open(os.path.join(root, rel), encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def main():
    t0 = time.time()
    root = find_root()
    files = changed_files(root)
    if not files:
        print("check: the working tree has no changes yet, so there is nothing to check. Edit the source first.")
        return 0
    src_files = [f for f in files if f.endswith(".py") and not is_test(f)]
    test_edits = [f for f in files if is_test(f)]
    changed = {}                      # rel -> [(qualname, old_sig, new_sig)]
    for rel in src_files:
        new_defs = defs_of(read(root, rel))
        old_defs = defs_of(git(root, "show", f"HEAD:{rel}"))
        lines = changed_lines(root, rel)
        hits = []
        for q, (s, e, sig) in new_defs.items():
            if any(s <= ln <= e for ln in lines):
                inner = [q2 for q2 in new_defs if q2.startswith(q + ".") and any(new_defs[q2][0] <= ln <= new_defs[q2][1] for ln in lines)]
                if not inner:             # report the innermost changed definition only
                    hits.append((q, old_defs.get(q, (0, 0, None))[2], sig))
        changed[rel] = hits
    out = []
    if DIFF:
        out.append("DIFF")
        for rel in src_files:
            names = ", ".join(q + ("" if o is None or o == n else f" (signature {o} -> {n})") + (" (new)" if o is None else "")
                              for q, o, n in changed[rel][:8]) or "module-level lines"
            out.append(f"  {rel}: {names}")
        for f in test_edits:
            out.append(f"  WARNING {f} is a test file: the grader resets test files, so this edit will be lost.")
        other = [f for f in files if not f.endswith(".py")]
        if other:
            out.append("  also changed: " + ", ".join(other[:6]))
    if COMPLETE and src_files:
        hints = []
        index = {}
        all_files = [f for f in py_files(root) if not is_test(f)]
        t_index = time.time()
        for rel in all_files:
            if time.time() - t_index > INDEX_SECONDS:      # large repository: report what was indexed so far
                break
            if rel in src_files:
                continue
            for q, (s, _, sig) in defs_of(read(root, rel)).items():
                index.setdefault(q.split(".")[-1], []).append((rel, s, sig))
        for rel in src_files:
            for q, old_sig, new_sig in changed[rel]:
                name = q.split(".")[-1]
                if name.startswith("__") or name in COMMON or len(name) < 3:
                    continue
                for orel, line, osig in index.get(name, [])[:3]:
                    hints.append(f"  {name} is also defined in {orel}:{line}{osig}; check whether it needs the same change.")
                if old_sig is not None and new_sig != old_sig:
                    calls = []
                    for orel in all_files:
                        if time.time() - t_index > 2 * INDEX_SECONDS:
                            break
                        for i, l in enumerate(read(root, orel).splitlines(), 1):
                            if re.search(rf"\b{re.escape(name)}\(", l) and not re.match(r"\s*(async\s+)?def\s", l):
                                calls.append(f"{orel}:{i}: {l.strip()[:100]}")
                    if calls:
                        hints.append(f"  {name} changed signature {old_sig} -> {new_sig}; call sites: " + " | ".join(calls[:4]))
                if old_sig is None and "." not in q and not name.startswith("_"):
                    pkg_init = os.path.join(os.path.dirname(rel), "__init__.py").replace("\\", "/")
                    init = read(root, pkg_init)
                    if init and "__all__" in init and name not in init:
                        hints.append(f"  new public {name} in {rel} is not listed in {pkg_init} (__all__).")
        out.append("COMPLETE" + ("" if hints else ": no other definitions, call sites or exports to check."))
        out += hints[:MAX_HINTS]
    if REGRESS and src_files:
        mods = {module_of(r) for r in src_files}
        names = {q.split(".")[-1] for r in src_files for q, _, _ in changed[r] if len(q.split(".")[-1]) >= 3}
        tests = []
        for rel in py_files(root):
            if not is_test(rel) or not os.path.basename(rel).startswith("test"):
                continue
            src = read(root, rel)
            score = sum(2 for m in mods if re.search(rf"(from|import)\s+{re.escape(m)}\b", src)) + \
                sum(1 for n in names if re.search(rf"\b{re.escape(n)}\b", src))
            if score:
                tests.append((score, rel))
        tests = [r for _, r in sorted(tests, reverse=True)[:MAX_TEST_FILES]]
        if not tests:
            out.append("REGRESS: no existing test file imports the changed modules.")
        else:
            budget = max(10, min(TEST_SECONDS, 200 - (time.time() - t0)))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (root, os.path.join(root, "src"), os.environ.get("PYTHONPATH", "")) if x))
            try:
                r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--no-header", *tests],
                                   cwd=root, capture_output=True, text=True, timeout=budget, env=env)
                text = r.stdout + r.stderr
                fails = re.findall(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", text, re.M)
                summary = (re.findall(r"^=+ (.*) in [\d.]+s", text, re.M) or [text.strip().splitlines()[-1] if text.strip() else "no output"])[-1]
                out.append(f"REGRESS ran {', '.join(tests)}: {summary}")
                for kind, node, msg in fails[:5]:
                    what = ("an assertion failed in a test of a module you changed" if kind == "FAILED"
                            else "a test setup or collection error, usually not caused by your change")
                    out.append(f"  {kind} {node}{' - ' + msg[:160] if msg else ''}  ({what})")
                if r.returncode in (2, 4) and not fails:
                    out.append("  pytest could not collect these tests: " + text.strip().splitlines()[-1][:200] if text.strip() else "")
            except subprocess.TimeoutExpired:
                out.append(f"REGRESS: {', '.join(tests)} did not finish in {budget:.0f}s (stopped; not a failure).")
            except OSError as exc:
                out.append(f"REGRESS: pytest could not start ({exc}); skipped.")
    out.append(f"(check took {time.time() - t0:.1f}s; it changed nothing)")
    print("\n".join(line for line in out if line))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # never derail the episode: report and exit 0
        print(f"check: internal error ({type(exc).__name__}: {exc}); continue without it and submit your patch.")
        sys.exit(0)
