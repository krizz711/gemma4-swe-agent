"""Generate "PR mirror" tasks from a repository's real history: undo a past commit's source change, hide its tests.

The hard public tasks are short feature-style issues whose fix is a ~40-line change in one file. Our mutation tasks
(gen_tasks.py) are one-line bugs, so they never look like that. A real past commit that changed source code AND
added or changed tests gives exactly that shape:
  - snapshot   = the tree at the commit's parent (C^), as a fresh one-commit git repo (no history to peek at);
  - test_patch = `git diff C^ C` of the commit's test files (the hidden tests, as in the competition);
  - patch      = `git diff C^ C` of the commit's source files (the real gold fix);
  - FAIL_TO_PASS = tests in those files that pass with C's source and do not pass with C^'s source.
problem_statement is left empty; the rollout notebook writes a feature-request issue from meta.message.

Stdlib + pytest, reuses gen_tasks helpers. Usage (needs a full clone with history):
  python gen_pr_mirror.py --repo DIR --name funcy --package funcy --tests tests --out OUTDIR [--max-tasks 20]
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_tasks import is_test_path, make_snapshot, run_pytest, write_raw  # noqa: E402

MAX_F2P_NODES, MAX_F2P_FUNCS = 40, 12
DOC_EXT = (".md", ".rst", ".txt", ".cfg", ".toml", ".ini", ".yml", ".yaml", ".json", ".in")

def git(root: Path, *args: str, binary: bool = False):
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='ignore')[-300:]}")
    return r.stdout if binary else r.stdout.decode("utf-8", errors="ignore")

def classify(root: Path, sha: str, package: str, tests: str):
    """(source files, test files, source lines changed, source lines added), or None if the commit is unusable."""
    src, tst, changed, added = [], [], 0, 0
    for line in git(root, "show", "--numstat", "--format=", sha).splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or parts[0] == "-":          # binary file
            return None
        a, d, path = int(parts[0]), int(parts[1]), parts[2]
        if "=>" in path:                                 # renames are hard to mirror cleanly
            return None
        if path.endswith(".py") and (is_test_path(path) or path.startswith(tests + "/")):
            tst.append(path)
        elif path.endswith(".py") and path.startswith(package):
            src.append(path); changed += a + d; added += a
        elif path.endswith(".py") or not path.endswith(DOC_EXT):
            return None                                  # build files, other code, data: skip
    return src, tst, changed, added

def extract_tree(root: Path, sha: str, dst: Path) -> None:
    data = git(root, "archive", "--format=tar", sha, binary=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dst, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))

def file_at(root: Path, sha: str, path: str) -> str | None:
    try:
        return git(root, "show", f"{sha}:{path}")
    except RuntimeError:
        return None                                      # file did not exist at that commit

def put(tree: Path, rel: str, text: str | None) -> None:
    p = tree / rel
    if text is None:
        p.unlink(missing_ok=True)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_raw(p, text)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="8 years ago")
    ap.add_argument("--max-commits", type=int, default=1500)
    ap.add_argument("--max-tasks", type=int, default=20)
    ap.add_argument("--min-lines", type=int, default=8)
    ap.add_argument("--max-lines", type=int, default=150)
    a = ap.parse_args()
    root, out = Path(a.repo).resolve(), Path(a.out).resolve()
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shas = git(root, "log", "--no-merges", f"--since={a.since}", f"-n{a.max_commits}", "--format=%H").split()
    cands = []
    for sha in shas:
        c = classify(root, sha, a.package, a.tests)
        if c and 1 <= len(c[0]) <= 3 and c[1] and a.min_lines <= c[2] <= a.max_lines and c[3] >= 5:
            cands.append((sha, *c))
    print(f"[{a.name}] {len(shas)} commits scanned, {len(cands)} candidates  [{time.time() - t0:.0f}s]", flush=True)

    tasks, per_src = [], {}
    for sha, src, tst, changed, added in cands:
        if len(tasks) >= a.max_tasks:
            break
        key = tuple(sorted(src))
        if per_src.get(key, 0) >= 3:                 # keep the set diverse across files
            continue
        parent = git(root, "rev-parse", f"{sha}^").strip()
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td) / "tree"
            tree.mkdir()
            try:
                extract_tree(root, parent, tree)
            except (RuntimeError, tarfile.TarError):
                continue
            before = {p: file_at(root, parent, p) for p in src + tst}
            after = {p: file_at(root, sha, p) for p in src + tst}
            targets = [p for p in tst if after[p] is not None]
            if not targets:
                continue
            for p in tst:                                # C's tests on C^'s source
                put(tree, p, after[p])
            res_before, _ = run_pytest(tree, targets, timeout=240)
            for p in src:                                # C's tests on C's source
                put(tree, p, after[p])
            res_after, log_after = run_pytest(tree, targets, timeout=240)
            if not res_after:
                continue
            passed_after = {n for n, s in res_after.items() if s == "pass"}
            if len(passed_after) < 0.6 * len(res_after):  # environment trouble at this commit
                continue
            f2p = sorted(n for n in passed_after if (res_before or {}).get(n) != "pass")
            funcs = {n.split("[")[0] for n in f2p}
            if not f2p or len(f2p) > MAX_F2P_NODES or len(funcs) > MAX_F2P_FUNCS:
                continue
            for p in src + tst:                          # back to the clean C^ tree for the snapshot
                put(tree, p, before[p])
            iid = f"syn_pr_{a.name}_{len(tasks):04d}"
            snap_sha = make_snapshot(tree, {}, out / "snapshots" / f"{iid}.tgz")
        message = git(root, "log", "-1", "--format=%s%n%n%b", sha).strip()
        tasks.append(dict(
            instance_id=iid, repo=f"synthetic/{a.name}", base_commit=snap_sha,
            patch=git(root, "diff", parent, sha, "--", *src), test_patch=git(root, "diff", parent, sha, "--", *tst),
            problem_statement="", hints_text="", created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            FAIL_TO_PASS=json.dumps(f2p),
            meta=dict(kind="feature", commit=sha, message=message[:1500], files=src, lines_changed=changed,
                      failing_output=log_after[-1200:]),
        ))
        print(f"  + {iid}: {sha[:10]} {message.splitlines()[0][:70]!r} | {len(src)} src files, {changed} lines, "
              f"{len(f2p)} F2P  [{time.time() - t0:.0f}s]", flush=True)
        per_src[key] = per_src.get(key, 0) + 1

    with open(out / "tasks.jsonl", "a", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t) + "\n")
    print(f"[{a.name}] {len(tasks)} PR-mirror tasks in {time.time() - t0:.0f}s")
    return 0

if __name__ == "__main__":
    sys.exit(main())
