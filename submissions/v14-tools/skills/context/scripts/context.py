"""Everything about one function or class in one call: its definition, what it calls, where it is called, which tests use it.

Stdlib only (runs as python3 inside the task sandbox). Why: in the runs that hit the 8-minute cap the agent spent ~400 s
before its first edit, mostly reading and searching around the code one call at a time (15.5 reads/searches vs 11.7 in
solved runs). This answers those questions in one call.

  --symbol NAME [--file PATH]   NAME: a function or class (parse_header), a method (Console.print) or a dotted path
                                (rich.console.Console.print); --file limits the definition search to one file.

Prints, with the line numbers edit-lines needs: the definition (whole body, long ones cut), the repository functions it
calls with their signatures and line ranges, the call sites in source files, and the test lines that mention it.
A per-file parse cache in $TMPDIR keeps repeated calls fast.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".tox", ".nox", ".venv", "venv", "env", "build", "dist", "site-packages",
             ".mypy_cache", ".pytest_cache", ".eggs"}
MAX_FILES, MAX_BYTES = 4000, 1_000_000
MAX_DEF_LINES, MAX_CALLEES, MAX_SITES, MAX_TESTS = 80, 12, 15, 10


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
    # Same discovery as edit-lines: /workspace on the scorer, PWD/PYTHONPATH under the subprocess sandbox.
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    for c in ["/workspace"] + env_dirs:
        if c and os.path.isdir(os.path.join(c, ".git")) and _has_py(c):
            return c
    for c in env_dirs + ["/workspace"]:
        if c and os.path.isdir(c) and _has_py(c):
            return c
    return os.getcwd()


def is_test_path(rel: str) -> bool:
    parts = rel.replace("\\", "/").strip("/").split("/")
    base = parts[-1]
    return ("tests" in parts[:-1] or "test" in parts[:-1] or base == "conftest.py"
            or (base.startswith("test_") and base.endswith(".py")) or base.endswith("_test.py"))


def py_files(root: str):
    n = 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for f in sorted(files):
            if f.endswith(".py") and not f.startswith(".adk_exec"):
                p = os.path.join(d, f)
                try:
                    if os.path.getsize(p) > MAX_BYTES:
                        continue
                except OSError:
                    continue
                yield p
                n += 1
                if n >= MAX_FILES:
                    return


def call_name(node: ast.Call):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def summarize(path: str, src: str):
    """Per-file facts: definitions (qualname, line range, signature line) and calls (name, line)."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return {"defs": [], "calls": []}
    defs, calls = [], []

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{ch.name}" if prefix else ch.name
                start = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                defs.append([q, start, ch.lineno, getattr(ch, "end_lineno", ch.lineno)])
                visit(ch, q)
            else:
                visit(ch, prefix)
    visit(tree, "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            nm = call_name(node)
            if nm:
                calls.append([nm, node.lineno])
    return {"defs": defs, "calls": calls}


def load_index(root: str):
    cache_path = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(), ".context_index.json")
    try:
        cache = json.load(open(cache_path, encoding="utf-8"))
        if cache.get("root") != root:
            cache = {"root": root, "files": {}}
    except (OSError, ValueError):
        cache = {"root": root, "files": {}}
    files, changed = {}, False
    for p in py_files(root):
        rel = os.path.relpath(p, root).replace("\\", "/")
        try:
            st = os.stat(p)
        except OSError:
            continue
        key = f"{st.st_mtime_ns}:{st.st_size}"
        hit = cache["files"].get(rel)
        if hit and hit.get("key") == key:
            files[rel] = hit
            continue
        try:
            src = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        files[rel] = dict(summarize(p, src), key=key)
        changed = True
    if changed:
        try:
            json.dump({"root": root, "files": files}, open(cache_path, "w", encoding="utf-8"))
        except OSError:
            pass
    return files


def read_lines(root: str, rel: str):
    try:
        return open(os.path.join(root, rel), encoding="utf-8", errors="replace").read().split("\n")
    except OSError:
        return []


def numbered(lines, first, last):
    return "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(max(first, 1), min(last, len(lines)) + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--file", default=None)
    a, _ = ap.parse_known_args()
    if not a.symbol or not a.symbol.strip():
        print("context needs args with key symbol: a function or class name (parse_header), a method "
              "(Console.print) or a dotted path (rich.console.Console.print). Optional key file limits the search.")
        return 0
    root = find_root()
    files = load_index(root)
    sym = a.symbol.strip().strip("`").rstrip("()")
    parts = [p for p in sym.split(".") if p]
    name = parts[-1]
    want_file = a.file.strip().replace("\\", "/").lstrip("./") if a.file else None
    if want_file and want_file.startswith("workspace/"):
        want_file = want_file[len("workspace/"):]

    def matched(rel, q):
        """How many trailing parts of the request this definition matches (0 = no match)."""
        if (want_file and not rel.endswith(want_file)) or q.split(".")[-1] != name:
            return 0
        full = rel[:-3].replace("/", ".") + "." + q
        return max((len(parts) - i for i in range(len(parts))
                    if full.endswith("." + ".".join(parts[i:])) or q == ".".join(parts[i:])), default=0)

    scored = [(matched(rel, d[0]), rel, d) for rel, f in files.items() for d in f["defs"]]
    best = max((s for s, _, _ in scored), default=0)
    # Console.print_json shows the method, not a module-level print_json; a bare name shows every match
    hits = [(rel, d) for s, rel, d in scored if s and s == best]
    hits.sort(key=lambda h: (is_test_path(h[0]), h[0], h[1][1]))
    if not hits:
        near = sorted({d[0] for f in files.values() for d in f["defs"] if name.lower() in d[0].lower()})[:15]
        print(f"No definition of {sym} found in {len(files)} Python files."
              + (f" Similar names: {', '.join(near)}." if near else " Try git grep -n with a distinctive string."))
        return 0
    out = []
    shown = hits[:2]
    defs_by_name = {}
    for rel, f in files.items():
        if is_test_path(rel):
            continue
        for q, s, ln, e in f["defs"]:
            defs_by_name.setdefault(q.split(".")[-1], []).append((rel, q, s, e, ln))
    for rel, (q, s, line, e) in shown:
        lines = read_lines(root, rel)
        cut = e - s + 1 > MAX_DEF_LINES
        out.append(f"== {q} in {rel} lines {s}-{e}" + (f" (first {MAX_DEF_LINES} shown)" if cut else ""))
        out.append(numbered(lines, s, min(e, s + MAX_DEF_LINES - 1)))
        called = []
        for nm, ln in files[rel]["calls"]:
            if s <= ln <= e and nm != name and nm in defs_by_name and nm not in called:
                called.append(nm)
        if called:
            out.append(f"-- repository functions it calls ({min(len(called), MAX_CALLEES)} of {len(called)}):")
            for nm in called[:MAX_CALLEES]:
                for crel, cq, cs, ce, cl in defs_by_name[nm][:2]:
                    clines = read_lines(root, crel)
                    sig = clines[cl - 1].strip() if 0 < cl <= len(clines) else ""   # the def line, not a decorator
                    out.append(f"   {cq}  {crel}:{cs}-{ce}  {sig[:150]}")
    sites, tests = [], []
    for rel, f in files.items():
        test = is_test_path(rel)
        for nm, ln in f["calls"]:
            if nm != name or any(rel == r and s <= ln <= e for r, (_, s, _, e) in shown):
                continue
            (tests if test else sites).append((rel, ln))
    for kind, items, cap in (("call sites in source", sites, MAX_SITES), ("test lines that call it", tests, MAX_TESTS)):
        if not items:
            out.append(f"-- {kind}: none found")
            continue
        out.append(f"-- {kind} ({min(len(items), cap)} of {len(items)}):")
        cache = {}
        for rel, ln in items[:cap]:
            lines = cache.setdefault(rel, read_lines(root, rel))
            out.append(f"   {rel}:{ln}: {lines[ln - 1].strip()[:160] if 0 < ln <= len(lines) else ''}")
    if len(hits) > 2:
        out.append("-- other definitions with this name: " + ", ".join(f"{r}:{d[1]} {d[0]}" for r, d in hits[2:8]))
    out.append("Line numbers are current: edit with edit-lines using them, or call context on a function listed above.")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
