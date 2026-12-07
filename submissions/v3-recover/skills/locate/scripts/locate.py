"""Rank the code locations most likely to need editing for an issue.

Stdlib only (runs as python3 inside the task sandbox). Parses every non-test .py file
with `ast` (async defs, methods and nested defs included), then scores each
function/class/module block against the issue text with BM25 plus exact-match
evidence: identifiers named in the issue, quoted error strings, traceback frames and
file paths.

Modes (pass exactly one):
  --query "<issue text: title, error message, identifiers>"   ranked locations
  --callers NAME     call sites of NAME (plain, attribute and self./cls. calls)
  --symbol NAME      where NAME is defined
Options: --k N (default 8), --root DIR (default: auto-detect /workspace)
"""
from __future__ import annotations

import argparse
import ast
import math
import os
import re
import sys
from collections import Counter, defaultdict

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "build", "dist",
             ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".eggs", "site-packages", ".idea"}
TEST_DIRS = {"tests", "test", "testing"}
LOW_PRIORITY_DIRS = {"docs", "docs_src", "examples", "example", "benchmarks", "scripts", "tools"}
MAX_OUT = 3500
# Package prior: blocks outside the repo's real packages (dirs with __init__.py, or src/) score x0.6.
PACKAGE_PRIOR = os.environ.get("LOCATE_PACKAGE_PRIOR", "1") == "1"
PACKAGE_DIRS = None
STOP = set("""
a an the and or not no of to in on at by for from with without into onto as is are was were be been being
it its this that these those there here we you i he she they them our your my me us if then else elif when
while do does did done can could should would will shall may might must have has had having get gets got
use used uses using make made add added new old fix fixed bug issue error errors problem expected actual
following example see also like just only also but so than too very more most some any all each every
which what who whom why how where self cls none true false return returns def class import pass raise
try except finally with yield lambda global nonlocal assert del print str int float bool dict list set
tuple object type value values default args kwargs param params function method file line code run python
work works working version versions currently instead want need able please thanks thank would like
""".split())

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
SUBTOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|\b)|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
QUOTED_RE = re.compile(r"`([^`\n]{3,120})`|\"([^\"\n]{6,160})\"|'([^'\n]{6,160})'")
FRAME_RE = re.compile(r'File "([^"]+\.py)", line (\d+), in ([A-Za-z_][A-Za-z0-9_<>]*)')
PATH_RE = re.compile(r"([A-Za-z0-9_\-./]+\.py)\b")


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
    # Skill scripts run from a temp dir, so the repo must be found: /workspace on the scorer,
    # PWD/PYTHONPATH under the subprocess sandbox.
    env_dirs = [os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    cands = ["/workspace"] + env_dirs
    for c in cands:
        if c and os.path.isdir(os.path.join(c, ".git")) and _has_py(c):
            return c
    for c in env_dirs + ["/workspace"]:
        if c and os.path.isdir(c) and _has_py(c):
            return c
    return os.getcwd()


def subtokens(word: str) -> list[str]:
    out = []
    for part in word.replace(".", "_").split("_"):
        out += [p.lower() for p in SUBTOKEN_RE.findall(part) if len(p) > 1]
    return out


def text_tokens(text: str) -> list[str]:
    toks = []
    for m in IDENT_RE.findall(text):
        for w in m.split("."):
            lw = w.lower()
            if len(lw) > 1 and lw not in STOP:
                toks.append(lw)
            if "_" in w or re.search(r"[a-z][A-Z]", w):
                toks += [t for t in subtokens(w) if t not in STOP]
    return toks


class Block:
    __slots__ = ("path", "qual", "kind", "start", "end", "sig", "tf", "length", "names", "literals")

    def __init__(self, path, qual, kind, start, end, sig):
        self.path, self.qual, self.kind, self.start, self.end, self.sig = path, qual, kind, start, end, sig
        self.tf: Counter = Counter()
        self.length = 0
        self.names: set[str] = set()
        self.literals: list[str] = []


def _identifiers(node) -> list[str]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.append(n.id)
        elif isinstance(n, ast.Attribute):
            out.append(n.attr)
        elif isinstance(n, ast.arg):
            out.append(n.arg)
        elif isinstance(n, ast.keyword) and n.arg:
            out.append(n.arg)
    return out


def _literals(node) -> list[str]:
    return [n.value for n in ast.walk(node)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and 4 <= len(n.value) <= 300]


def _fill(block: Block, name_words: list[str], body_nodes: list, lines: list[str]):
    for w in name_words:
        for t in [w.lower()] + subtokens(w):
            block.tf[t] += 4  # names weigh more than body mentions
    for ident in _identifiers_list(body_nodes):
        for t in [ident.lower()] + subtokens(ident):
            if t not in STOP and len(t) > 1:
                block.tf[t] += 1
    for lit in _literals_list(body_nodes):
        block.literals.append(lit.lower())
        for t in text_tokens(lit):
            block.tf[t] += 2
    block.length = sum(block.tf.values())


def _identifiers_list(nodes):
    out = []
    for n in nodes:
        out += _identifiers(n)
    return out


def _literals_list(nodes):
    out = []
    for n in nodes:
        out += _literals(n)
    return out


def index_file(root: str, rel: str) -> list[Block]:
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
            src = fh.read()
        tree = ast.parse(src)
    except (SyntaxError, ValueError, OSError, RecursionError):
        return []
    lines = src.splitlines()
    blocks: list[Block] = []
    module_parts = rel[:-3].replace(os.sep, "/").split("/")
    if module_parts[-1] == "__init__":
        module_parts = module_parts[:-1]

    def visit(body, prefix: str):
        top_level = []
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = f"{prefix}{node.name}"
                kind = "class" if isinstance(node, ast.ClassDef) else ("async def" if isinstance(node, ast.AsyncFunctionDef) else "def")
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                end = getattr(node, "end_lineno", node.lineno) or node.lineno
                sig = lines[node.lineno - 1].strip() if node.lineno - 1 < len(lines) else node.name
                b = Block(rel, qual, kind, start, end, sig[:160])
                b.names.add(node.name.lower())
                if isinstance(node, ast.ClassDef):
                    own = [n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                    _fill(b, [node.name] + [getattr(x, "id", getattr(x, "attr", "")) for x in node.bases], own, lines)
                    blocks.append(b)
                    visit(node.body, qual + ".")
                else:
                    inner = [n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                    args = [a.arg for a in node.args.args + node.args.kwonlyargs]
                    _fill(b, [node.name] + module_parts[-1:], inner + node.decorator_list, lines)
                    for a in args:
                        b.tf[a.lower()] += 1
                    blocks.append(b)
                    visit(node.body, qual + ".")
            else:
                top_level.append(node)
        return top_level

    top = visit(tree.body, "")
    if top:
        b = Block(rel, "<module>", "module", 1, len(lines), f"module {'.'.join(module_parts)}")
        _fill(b, module_parts[-1:], top, lines)
        blocks.append(b)
    return blocks


def walk_py(root: str, include_tests: bool):
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        parts = set() if rel_dir == "." else set(rel_dir.replace(os.sep, "/").split("/"))
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        if not include_tests and parts & TEST_DIRS:
            continue
        for f in filenames:
            # Hidden files include the harness's own `.adk_exec_*.py` wrapper, written into the repo
            # root while this skill runs (it was the top hit on 86/129 tasks in the L1 audit).
            if not f.endswith(".py") or f.startswith("."):
                continue
            if not include_tests and (f.startswith("test_") or f.endswith("_test.py") or f == "conftest.py"):
                continue
            yield os.path.normpath(os.path.join(rel_dir, f)) if rel_dir != "." else f


def package_dirs(root: str) -> set[str]:
    out = set()
    try:
        for e in os.scandir(root):
            if e.is_dir() and not e.name.startswith(".") and e.name not in TEST_DIRS | LOW_PRIORITY_DIRS:
                if os.path.isfile(os.path.join(e.path, "__init__.py")) or e.name == "src":
                    out.add(e.name)
    except OSError:
        pass
    return out


def build_index(root: str, include_tests=False) -> list[Block]:
    global PACKAGE_DIRS
    PACKAGE_DIRS = package_dirs(root) or None
    blocks = []
    for rel in walk_py(root, include_tests):
        blocks += index_file(root, rel)
    return blocks


def rank(blocks: list[Block], query: str, k: int):
    q_terms = Counter(text_tokens(query))
    q_idents = {m.split(".")[-1].lower() for m in IDENT_RE.findall(query)
                if ("_" in m or re.search(r"[a-z][A-Z]", m) or "." in m) and len(m) > 3}
    q_quoted = [next(g for g in m if g).strip().lower() for m in QUOTED_RE.findall(query)]
    q_quoted = [s for s in q_quoted if len(s) >= 6 and " " in s or len(s) >= 12]
    frames = [(p.replace("\\", "/"), int(n), fn) for p, n, fn in FRAME_RE.findall(query)]
    paths = {p.replace("\\", "/").lstrip("./") for p in PATH_RE.findall(query)}

    n = len(blocks) or 1
    df = Counter()
    for b in blocks:
        for t in q_terms:
            if t in b.tf:
                df[t] += 1
    avg = sum(b.length for b in blocks) / n
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_terms}
    k1, bb = 1.2, 0.75

    scored = []
    for b in blocks:
        s = 0.0
        why = []
        for t, qf in q_terms.items():
            f = b.tf.get(t)
            if f:
                s += idf[t] * (f * (k1 + 1)) / (f + k1 * (1 - bb + bb * b.length / (avg or 1))) * min(qf, 3)
        name = b.qual.split(".")[-1].lower()
        if name in q_idents:
            s += 6.0
            why.append(f"name={name}")
        elif any(p in q_idents for p in b.qual.lower().split(".")[:-1]):
            s += 1.5
        for lit_q in q_quoted:
            if any(lit_q in lit or (len(lit) >= 12 and lit in lit_q) for lit in b.literals):
                s += 5.0
                why.append("string")
                break
        posix = b.path.replace(os.sep, "/")
        for fp, ln, fn in frames:
            if posix.endswith(fp.split("site-packages/")[-1].lstrip("/")) or fp.endswith(posix):
                if b.start <= ln <= b.end and b.kind != "module":
                    s += 8.0
                    why.append("traceback")
                elif fn.lower() == name:
                    s += 4.0
        if any(posix.endswith(p) for p in paths):
            s += 2.5
            why.append("path")
        top_dir = posix.split("/")[0]
        if PACKAGE_PRIOR and PACKAGE_DIRS is not None:
            if top_dir not in PACKAGE_DIRS:
                s *= 0.6
        elif top_dir in LOW_PRIORITY_DIRS:
            s *= 0.6
        if b.kind == "module":
            s *= 0.7
        if s > 0:
            scored.append((s, b, why))
    scored.sort(key=lambda x: -x[0])
    return scored[:k], [t for t, _ in q_terms.most_common(12)]


def callers(root: str, name: str, k: int):
    hits = []
    for rel in walk_py(root, include_tests=True):
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                tree = ast.parse(fh.read())
        except (SyntaxError, ValueError, OSError, RecursionError):
            continue
        stack = []

        class V(ast.NodeVisitor):
            def generic_visit(self, node):
                is_scope = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                if is_scope:
                    stack.append(node.name)
                if isinstance(node, ast.Call):
                    f = node.func
                    called = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                    if called == name:
                        hits.append((rel, node.lineno, ".".join(stack) or "<module>"))
                super().generic_visit(node)
                if is_scope:
                    stack.pop()
        V().visit(tree)
    tests = [h for h in hits if re.search(r"(^|[\\/])tests?[\\/]|test_", h[0])]
    src = [h for h in hits if h not in tests]
    return src[: k * 3], len(tests)


def symbol(blocks: list[Block], name: str):
    want = name.lower().split(".")[-1]
    return [b for b in blocks if b.qual.split(".")[-1].lower() == want or b.qual.lower() == name.lower()]


def clip(text: str) -> str:
    return text if len(text) <= MAX_OUT else text[: MAX_OUT - 40] + "\n... (output truncated)"


TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test\w*)")


def test_refs(root: str, name: str, limit: int = 4) -> list[str]:
    """`path:line test_name` for test functions that mention `name`, most mentions first."""
    if len(name) < 3 or name.startswith("<"):
        return []
    pat = re.compile(rf"\b{re.escape(name)}\b")
    hits = []
    for rel in walk_py(root, include_tests=True):
        parts = rel.replace(os.sep, "/").split("/")
        if not (set(parts[:-1]) & TEST_DIRS or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")):
            continue
        try:
            lines = open(os.path.join(root, rel), encoding="utf-8", errors="ignore").read().splitlines()
        except OSError:
            continue
        current, counts, first = None, {}, {}
        for i, line in enumerate(lines, 1):
            m = TEST_DEF_RE.match(line)
            if m:
                current = (m.group(1), i)
            if current and pat.search(line):
                counts[current] = counts.get(current, 0) + 1
        for (fn, ln), c in counts.items():
            hits.append((c, rel.replace(os.sep, "/"), ln, fn))
    hits.sort(key=lambda h: (-h[0], h[1], h[2]))
    return [f"{p}:{ln} {fn}" for _, p, ln, fn in hits[:limit]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query")
    ap.add_argument("--callers")
    ap.add_argument("--symbol")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--root")
    a, unknown = ap.parse_known_args(argv)
    if not (a.query or a.callers or a.symbol):
        # The model often passes the query as positional_args (4 of 21 first calls in L2 v0),
        # which arrive here as bare argv tokens. Treat them as the query instead of printing usage.
        loose = " ".join(t.lstrip("-") for t in unknown if t.strip("-"))
        if loose:
            a.query = loose
    root = find_root(a.root)
    out = []
    if a.callers:
        hits, n_tests = callers(root, a.callers.split(".")[-1], a.k)
        out.append(f"Call sites of {a.callers} (source files; {n_tests} more in tests):")
        out += [f"  {rel}:{ln}  in {where}" for rel, ln, where in hits] or ["  none found"]
    elif a.symbol:
        found = symbol(build_index(root, include_tests=False), a.symbol)
        out.append(f"Definitions of {a.symbol}:")
        out += [f"  {b.path}:{b.start}-{b.end}  {b.kind} {b.qual}" for b in found[: a.k * 2]] or ["  none found"]
    elif a.query:
        top, terms = rank(build_index(root), a.query, a.k)
        out.append(f"Likely edit locations (query terms: {', '.join(terms)}):")
        for i, (s, b, why) in enumerate(top, 1):
            tag = f" [{', '.join(why)}]" if why else ""
            out.append(f"{i}. {b.path}:{b.start}-{b.end}  {b.kind} {b.qual}  score={s:.1f}{tag}")
            out.append(f"     {b.sig}")
        if not top:
            out.append("  no match; try different identifiers or an error message")
        else:
            # Short issues resolve 10-19% vs 60-73% for detailed ones (L2 runs); the existing tests of the
            # top hit are the best available spec of the expected behaviour.
            for _s, b, _w in top[:3]:
                parts = b.qual.split(".")
                name = parts[-2] if parts[-1].startswith("__") and len(parts) > 1 else parts[-1]  # Live.__init__ -> Live
                refs = test_refs(root, name)
                if refs:
                    out.append(f"Existing tests using {name}: " + ", ".join(refs))
                    break
        out.append("Next: read_file the top 1-2 locations using these line numbers (for a short issue, also the "
                   "listed tests, to see the expected behaviour), then edit.")
    else:
        # 20 of 57 locate calls in L2 v1 came with no args at all; say exactly how to call it.
        out.append("locate needs a query. Call run_skill_script again with skill_name locate, file_path "
                   "scripts/locate.py and args containing a key named query set to the issue title plus the "
                   "identifiers and error text from the issue.")
    print(clip("\n".join(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
