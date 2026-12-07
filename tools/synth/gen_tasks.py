"""Generate SWE-smith-style synthetic bug tasks in the competition's task format.

For one repository checkout:
  1. Run its test suite once and record which tests pass.
  2. Propose procedural AST mutations inside non-test functions (one small, realistic change each),
     spliced into the source text so the rest of the file is untouched.
  3. Keep a mutation only if it makes 1..MAX_F2P previously passing tests fail, with no collection errors.
  4. Package a task:
       - snapshot  = buggy source + test files with the failing tests REMOVED, as a fresh one-commit git repo
                     (so `git log -p` cannot reveal the injected change);
       - test_patch = diff that adds those tests back (the hidden tests, as in the competition);
       - patch      = gold fix (reverse of the mutation);
       - FAIL_TO_PASS / PASS_TO_PASS node ids;
       - problem_statement left empty here: the issue text is written later by Gemma from the failure
         (without naming the tests), in the rollout notebook.

Stdlib only plus pytest. Usage:
  python gen_tasks.py --repo DIR --name more_itertools --out OUTDIR [--max-tasks 30] [--tests tests]
"""
from __future__ import annotations

import argparse
import ast
import difflib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

# `-o addopts=` drops project addopts that need plugins we lack (the harness also writes its own pytest.ini).
PYTEST_FLAGS = ["-q", "-p", "no:cacheprovider", "-p", "no:anyio", "-o", "timeout=0", "-o", "addopts=", "-W", "ignore::DeprecationWarning", "-W", "ignore::UserWarning", "-x", "--no-header", "--continue-on-collection-errors"]
MAX_F2P_FUNCS = 5   # distinct test functions (a parametrized test counts once)
MAX_F2P_NODES = 30
SKIP_DIRS = {".git", "docs", "doc", "examples", "benchmarks", "scripts", "build", "dist", ".tox", "venv", ".venv"}
TEST_DIRS = {"tests", "test", "testing"}

CMP_SWAP = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
            ast.GtE: ast.Gt, ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}
BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
            ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd}



def read_raw(path) -> str:
    with open(path, encoding="utf-8", errors="ignore", newline="") as fh:
        return fh.read()


def write_raw(path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:  # no newline translation on any OS
        fh.write(text)

# ---------------------------------------------------------------- mutations

def _segment(src_lines, node):
    """Exact source text of a node (single or multi-line)."""
    if node.lineno == node.end_lineno:
        return src_lines[node.lineno - 1][node.col_offset:node.end_col_offset]
    first = src_lines[node.lineno - 1][node.col_offset:]
    mid = src_lines[node.lineno:node.end_lineno - 1]
    last = src_lines[node.end_lineno - 1][:node.end_col_offset]
    return "\n".join([first, *mid, last])


def candidate_mutations(source: str):
    """Yield (op_name, node, replacement_text, function_qualname) for small, syntax-valid mutations."""
    tree = ast.parse(source)
    lines = source.splitlines()
    out = []

    def visit_function(fn, qual):
        for node in ast.walk(fn):
            if not hasattr(node, "lineno"):
                continue
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_SWAP:
                new = ast.Compare(left=node.left, ops=[CMP_SWAP[type(node.ops[0])]()], comparators=node.comparators)
                out.append(("compare-swap", node, ast.unparse(new), qual))
            elif isinstance(node, ast.BinOp) and type(node.op) in BIN_SWAP:
                new = ast.BinOp(left=node.left, op=BIN_SWAP[type(node.op)](), right=node.right)
                out.append(("binop-swap", node, f"({ast.unparse(new)})", qual))
            elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
                new = ast.BoolOp(op=ast.Or() if isinstance(node.op, ast.And) else ast.And(), values=node.values)
                out.append(("boolop-swap", node, f"({ast.unparse(new)})", qual))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                out.append(("drop-not", node, f"({ast.unparse(node.operand)})", qual))
            elif isinstance(node, ast.Constant) and type(node.value) is int and node.value in (0, 1, 2) \
                    and not isinstance(getattr(node, "_parent", None), ast.Subscript):
                out.append(("const-off-by-one", node, str(node.value + 1), qual))
        # Guard removal: `if cond: return/raise/continue/break` with a single-statement body -> delete the if.
        for node in ast.walk(fn):
            if isinstance(node, ast.If) and not node.orelse and len(node.body) == 1 and \
                    isinstance(node.body[0], (ast.Return, ast.Raise, ast.Continue, ast.Break)) and node.lineno != node.end_lineno:
                indent = lines[node.lineno - 1][:len(lines[node.lineno - 1]) - len(lines[node.lineno - 1].lstrip())]
                out.append(("drop-guard", node, indent + "pass", qual))

    for top in ast.walk(tree):
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and top.end_lineno - top.lineno >= 3:
            if top.name.startswith("__") and top.name not in ("__init__", "__call__", "__eq__", "__contains__",
                                                              "__getitem__", "__len__", "__iter__"):
                continue
            visit_function(top, top.name)
    return out, lines


def apply_mutation(source: str, lines, node, replacement: str, op: str) -> str:
    if op == "drop-guard":
        # Replace the whole `if` statement (full lines) with `pass` at its indentation.
        new_lines = lines[: node.lineno - 1] + [replacement] + lines[node.end_lineno:]
    else:
        start, end = node.lineno - 1, node.end_lineno - 1
        prefix = lines[start][: node.col_offset]
        suffix = lines[end][node.end_col_offset:]
        new_lines = lines[:start] + (prefix + replacement + suffix).split("\n") + lines[end + 1:]
    text = "\n".join(new_lines) + ("\n" if source.endswith("\n") else "")
    ast.parse(text)  # must stay syntactically valid
    return text


# ---------------------------------------------------------------- tests

def run_pytest(root: Path, targets: list[str], timeout: int = 300):
    fd, name = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    junit = Path(name)
    cmd = [sys.executable, "-m", "pytest", *targets, *[f for f in PYTEST_FLAGS if f != "-x"], f"--junitxml={junit}"]
    try:
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    except subprocess.TimeoutExpired:
        return None, "timeout"
    results = {}
    try:
        for tc in ET.parse(junit).getroot().iter("testcase"):
            cls, name = tc.get("classname", ""), tc.get("name", "")
            file = tc.get("file") or (cls.replace(".", "/") + ".py")
            # Build a pytest node id: path::Class::name (classname is dotted module[.Class]).
            parts = cls.split(".")
            mod_path = None
            for k in range(len(parts), 0, -1):
                cand = "/".join(parts[:k]) + ".py"
                if (root / cand).exists():
                    mod_path, klass = cand, parts[k:]
                    break
            node = "::".join([mod_path or file, *klass, name]) if mod_path else f"{file}::{name}"
            status = "pass"
            for child in tc:
                if child.tag in ("failure", "error"):
                    status = "fail"
                elif child.tag == "skipped":
                    status = "skip"
            results[node] = status
    except (ET.ParseError, FileNotFoundError):
        return None, (r.stdout + r.stderr)[-2000:]
    finally:
        junit.unlink(missing_ok=True)
    return results, (r.stdout + r.stderr)[-3000:]


def is_test_path(p: str) -> bool:
    parts = p.split("/")
    return bool(set(parts[:-1]) & TEST_DIRS) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")


def source_files(root: Path, package: str | None):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".") and d not in TEST_DIRS]
        for f in filenames:
            rel = (Path(dirpath) / f).relative_to(root).as_posix()
            if f.endswith(".py") and not is_test_path(rel) and f not in ("setup.py", "conftest.py", "noxfile.py") \
                    and (package is None or rel.startswith(package)):
                yield rel


def related_tests(root: Path, test_files: list[str], module_rel: str, fn: str, k: int = 4):
    stem = Path(module_rel).stem
    mod = module_rel[:-3].replace("/", ".").replace(".__init__", "")
    scored = []
    for t in test_files:
        text = read_raw(root / t)
        s = (5 if stem not in ("__init__", "utils", "util") and stem in Path(t).stem else 0)
        s += 3 * (mod in text) + 2 * len(re.findall(rf"\b{re.escape(fn)}\b", text))
        if s:
            scored.append((s, t))
    scored.sort(reverse=True)
    return [t for _, t in scored[:k]]


# ---------------------------------------------------------------- packaging

def remove_test_functions(source: str, node_names: set[str]) -> str:
    """Remove top-level test functions / test methods whose (Class.)name is in node_names."""
    tree = ast.parse(source)
    lines = source.splitlines()
    spans = []
    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and top.name in node_names:
            spans.append(top)
        elif isinstance(top, ast.ClassDef):
            meths = [m for m in top.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and f"{top.name}.{m.name}" in node_names]
            if meths and len(meths) == len([m for m in top.body if not isinstance(m, ast.Expr)]):
                spans.append(top)  # whole class becomes empty -> drop it
            else:
                spans.extend(meths)
    for node in sorted(spans, key=lambda n: n.lineno, reverse=True):
        start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
        del lines[start:node.end_lineno]
    return "\n".join(lines) + ("\n" if source.endswith("\n") else "")


def unified(path: str, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        fromfile=f"a/{path}", tofile=f"b/{path}"))


def make_snapshot(src_root: Path, changes: dict[str, str], out_tgz: Path) -> str:
    """Copy the checkout (minus .git), apply `changes`, make a fresh one-commit repo, tar it. Returns HEAD sha."""
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "repo"
        shutil.copytree(src_root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"))
        for rel, text in changes.items():
            write_raw(dst / rel, text)
        env = dict(os.environ, GIT_AUTHOR_NAME="dev", GIT_AUTHOR_EMAIL="dev@example.com",
                   GIT_COMMITTER_NAME="dev", GIT_COMMITTER_EMAIL="dev@example.com")
        for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "Initial commit"]):
            subprocess.run(cmd, cwd=dst, check=True, env=env, capture_output=True)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dst, capture_output=True, text=True).stdout.strip()
        with tarfile.open(out_tgz, "w:gz") as tar:
            tar.add(dst, arcname=".")
        return sha


# ---------------------------------------------------------------- main loop

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--package", default=None, help="only mutate files under this path prefix")
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--max-tasks", type=int, default=30)
    ap.add_argument("--max-tries", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.repo).resolve(), Path(a.out).resolve()
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    t0 = time.time()

    test_files = sorted(p.relative_to(root).as_posix() for p in (root / a.tests).rglob("*.py") if is_test_path(p.relative_to(root).as_posix()))
    base, log = run_pytest(root, [a.tests], timeout=900)
    if not base:
        print("baseline test run failed:", log[-800:]); return 1
    passing = {n for n, s in base.items() if s == "pass"}
    print(f"[{a.name}] baseline: {len(passing)}/{len(base)} tests pass, {len(test_files)} test files, {time.time()-t0:.0f}s")
    if len(passing) < 20:
        print(f"[{a.name}] too few passing tests; baseline output tail:")
        print(log[-1500:])
        return 2

    cands = []
    for rel in source_files(root, a.package):
        src = read_raw(root / rel)
        try:
            muts, lines = candidate_mutations(src)
        except SyntaxError:
            continue
        cands += [(rel, src, lines, m) for m in muts]
    rng.shuffle(cands)
    print(f"[{a.name}] {len(cands)} candidate mutations")

    tasks, used_fns, tries = [], set(), 0
    for rel, src, lines, (op, node, repl, fn) in cands:
        if len(tasks) >= a.max_tasks or tries >= a.max_tries:
            break
        if (rel, fn) in used_fns:
            continue  # one task per function keeps the set diverse
        try:
            buggy = apply_mutation(src, lines, node, repl, op)
        except SyntaxError:
            continue
        targets = related_tests(root, test_files, rel, fn)
        if not targets:
            continue
        tries += 1
        write_raw(root / rel, buggy)
        try:
            res, log = run_pytest(root, targets, timeout=180)
        finally:
            write_raw(root / rel, src)
        if not res:
            continue
        # Reject if the mutation broke loading of a target test file that worked at baseline
        # (its tests vanish instead of failing). Files already broken at baseline are ignored.
        ran_files = {n.split("::")[0] for n in res}
        if any(t not in ran_files and any(p.startswith(t + "::") for p in passing) for t in targets):
            continue
        f2p = sorted(n for n, s in res.items() if s == "fail" and n in passing)
        funcs = {n.split("[")[0] for n in f2p}
        if not f2p or len(funcs) > MAX_F2P_FUNCS or len(f2p) > MAX_F2P_NODES:
            continue
        p2p = sorted(n for n, s in res.items() if s == "pass" and n in passing)
        # Hide the failing tests: remove them from their files in the snapshot; test_patch adds them back.
        by_file: dict[str, set[str]] = {}
        for node_id in f2p:
            path, *rest = node_id.split("::")
            by_file.setdefault(path, set()).add(".".join(r.split("[")[0] for r in rest))
        stripped, test_patch = {}, ""
        try:
            for path, names in by_file.items():
                original = read_raw(root / path)
                stripped[path] = remove_test_functions(original, names)
                test_patch += unified(path, stripped[path], original)
        except (SyntaxError, FileNotFoundError):
            continue
        iid = f"syn_{a.name}_{len(tasks):04d}"
        sha = make_snapshot(root, {rel: buggy, **stripped}, out / "snapshots" / f"{iid}.tgz")
        tasks.append(dict(
            instance_id=iid, repo=f"synthetic/{a.name}", base_commit=sha,
            patch=unified(rel, buggy, src), test_patch=test_patch,
            problem_statement="", hints_text="", created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            # Only FAIL_TO_PASS is required by the grader. A PASS_TO_PASS list makes every listed test a hard
            # requirement, and any env difference then fails the task (81/94 gold failures in the first audit).
            FAIL_TO_PASS=json.dumps(f2p),
            meta=dict(op=op, file=rel, function=fn, line=node.lineno, failing_output=log[-1500:], pass_to_pass=p2p),
        ))
        used_fns.add((rel, fn))
        print(f"  + {iid}: {op} in {rel}:{node.lineno} ({fn}) -> {len(f2p)} F2P, {len(p2p)} P2P  [{time.time()-t0:.0f}s]")

    with open(out / "tasks.jsonl", "a", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t) + "\n")
    print(f"[{a.name}] {len(tasks)} tasks from {tries} tested mutations in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
