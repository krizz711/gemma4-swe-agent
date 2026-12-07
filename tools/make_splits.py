"""Turn a gold-audit rows.jsonl into fixed task splits.

Gradable = the reference patch resolves in the Kaggle subprocess sandbox (L1 gold audit).
SELECT / CONFIRM are fixed once, interleaved per repo with a seeded shuffle so both cover every repo.
L2 picks the first N of SELECT.

Usage: python tools/make_splits.py research/l1/rows.jsonl [--l2 24]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "research" / "splits"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--l2", type=int, default=24)
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.rows).read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("resolved")]
    by_repo = defaultdict(list)
    for r in sorted(ok, key=lambda r: r["id"]):
        by_repo[r["repo"]].append(r["id"])
    rng = random.Random(20261008)
    select, confirm = [], []
    for repo, ids in sorted(by_repo.items()):
        rng.shuffle(ids)
        for i, x in enumerate(ids):
            (select if i % 2 == 0 else confirm).append(x)
    rng.shuffle(select)
    rng.shuffle(confirm)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gradable.txt").write_text("\n".join(sorted(r["id"] for r in ok)) + "\n")
    (OUT / "select.txt").write_text("\n".join(select) + "\n")
    (OUT / "confirm.txt").write_text("\n".join(confirm) + "\n")
    (OUT / f"l2_first{a.l2}.txt").write_text("\n".join(select[: a.l2]) + "\n")
    print(f"{len(rows)} audited, {len(ok)} gradable: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by_repo.items())))
    print(f"SELECT {len(select)}, CONFIRM {len(confirm)}, L2 = first {a.l2} of SELECT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
