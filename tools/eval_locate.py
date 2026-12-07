"""Measure the locate skill on the public tasks: is a gold edit location in its top-k?

Gold = the innermost function/class/module block (in our own AST index of the base commit)
that contains each line the reference patch changes in non-test .py files.
Source trees come from local clones (C:/dev/gemma4-data/repos) via `git archive base_commit`.

Usage: python tools/eval_locate.py [--limit N] [--query-mode full|title]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submissions" / "v0-skillprobe" / "skills" / "locate" / "scripts"))
import locate  # noqa: E402

REPOS = Path("C:/dev/gemma4-data/repos")
WORK = Path("C:/dev/gemma4-data/trees")
TASKS = HERE.parent / "data" / "tasks.jsonl"
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def materialize(repo: str, commit: str) -> Path:
    dest = WORK / f"{repo}_{commit[:12]}"
    if (dest / ".done").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    raw = subprocess.run(["git", "-C", str(REPOS / repo), "archive", "--format=tar", commit],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".py")]
        tar.extractall(dest, members=members)
    (dest / ".done").write_text("ok")
    return dest


def changed_lines(patch: str) -> dict[str, set[int]]:
    """Old-file line numbers touched by the patch, per file (insertions map to the preceding line)."""
    out: dict[str, set[int]] = {}
    cur = None
    old_ln = 0
    for line in patch.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()
            cur = path[2:] if path.startswith("b/") else (None if path == "/dev/null" else path)
            if cur is not None:
                out.setdefault(cur, set())
            continue
        m = HUNK_RE.match(line)
        if m:
            old_ln = int(m.group(1))
            continue
        if cur is None or not line or line.startswith("\\"):
            continue
        if line[0] == "-":
            out[cur].add(old_ln)
            old_ln += 1
        elif line[0] == "+":
            out[cur].add(max(old_ln - 1, 1))
        else:
            old_ln += 1
    return out


def is_test_path(p: str) -> bool:
    parts = p.split("/")
    return bool(set(parts[:-1]) & locate.TEST_DIRS) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py") or parts[-1] == "conftest.py"


def gold_blocks(root: Path, edits: dict[str, set[int]]):
    gold, new_files = set(), 0
    for path, lines in edits.items():
        if not path.endswith(".py") or is_test_path(path):
            continue
        if not (root / path).exists():
            new_files += 1
            continue
        blocks = locate.index_file(str(root), path.replace("/", os.sep))
        for ln in lines:
            inside = [b for b in blocks if b.kind != "module" and b.start <= ln <= b.end]
            if inside:
                b = min(inside, key=lambda x: x.end - x.start)
                gold.add((path, b.qual))
            else:
                gold.add((path, "<module>"))
    return gold, new_files


CODEY = re.compile(r"`[^`\n]{2,80}`|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+|[A-Za-z]+_[A-Za-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z_][A-Za-z0-9_]*\(\)|\w+(?:Error|Exception|Warning)\b")


def id_query(text: str) -> str:
    """What a well-prompted agent would pass: title + error/traceback lines + code identifiers."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = lines[0] if lines else ""
    errs = [l for l in lines if re.search(r"(Error|Exception|Traceback|File \".+\", line)", l)][:6]
    idents = []
    for m in CODEY.findall(text):
        m = m.strip("`")
        if m not in idents:
            idents.append(m)
    return " ".join([title] + errs + idents[:40])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--query-mode", choices=["full", "title", "ids"], default="full")
    ap.add_argument("--out", default=str(HERE.parent / "research" / "locate_eval.jsonl"))
    a = ap.parse_args()
    tasks = [json.loads(l) for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        tasks = tasks[: a.limit]
    ks = (1, 3, 5, 10)
    agg = {f"{m}@{k}": 0 for m in ("file", "block") for k in ks}
    counted = skipped = 0
    rows = []
    t_all = time.time()
    for t in tasks:
        repo = t["repo"].split("/")[-1]
        try:
            root = materialize(repo, t["base_commit"])
        except subprocess.CalledProcessError:
            skipped += 1
            continue
        edits = changed_lines(t["patch"])
        gold, new_files = gold_blocks(root, edits)
        if not gold:
            skipped += 1
            continue
        ps = t["problem_statement"]
        query = ps if a.query_mode == "full" else (id_query(ps) if a.query_mode == "ids" else ps.splitlines()[0])
        t0 = time.time()
        top, _ = locate.rank(locate.build_index(str(root)), query, max(ks))
        dt = time.time() - t0
        ranked = [(b.path.replace(os.sep, "/"), b.qual) for _, b, _ in top]
        gold_files = {p for p, _ in gold}
        first_block = next((i for i, x in enumerate(ranked) if x in gold), None)
        first_file = next((i for i, (p, _) in enumerate(ranked) if p in gold_files), None)
        for k in ks:
            agg[f"block@{k}"] += first_block is not None and first_block < k
            agg[f"file@{k}"] += first_file is not None and first_file < k
        counted += 1
        rows.append({"id": t["instance_id"], "gold": sorted(gold), "block_rank": first_block,
                     "file_rank": first_file, "secs": round(dt, 2), "new_files": new_files})
        print(f"{t['instance_id']:18s} block_rank={first_block} file_rank={first_file} {dt:.1f}s", flush=True)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"\n{counted} tasks scored, {skipped} skipped, {time.time() - t_all:.0f}s total, query={a.query_mode}")
    for key, v in agg.items():
        print(f"  {key:9s} {v / max(counted, 1):6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
