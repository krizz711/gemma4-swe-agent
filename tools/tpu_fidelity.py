"""Does the TPU examiner behave like the GPU runs? Same tasks, same agent (v11), TPU pilot vs every archived GPU v11 run.

Per task: solve rate on TPU vs GPU. Per run: tool calls, agent seconds, first edit, timeouts, empty patches. A usable
examiner ranks tasks like the GPU does (task-level agreement) and shows the same behaviour profile; a uniform shift
(e.g. faster serving -> fewer timeouts) is fine for comparing candidates on TPU, as long as every arm runs there.
Usage: python tools/tpu_fidelity.py TPU_RUN_DIR [--archive C:/dev/g4-rollouts]
"""
import argparse
import collections
import json
import statistics as st
from pathlib import Path


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def profile(rs):
    m = lambda f: round(st.mean(f(r) for r in rs), 2) if rs else None
    return dict(runs=len(rs), solved=m(lambda r: float(bool(r.get("resolved")))), calls=m(lambda r: r.get("tool_calls") or 0),
                agent_s=m(lambda r: r.get("agent_s") or 0), timeout=m(lambda r: float("timeout" in str(r.get("err")).lower())),
                empty_patch=m(lambda r: float(not r.get("patch_chars"))),
                first_edit=m(lambda r: r.get("first_edit_at") or 29))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tpu_dir")
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    tpu = rows(Path(a.tpu_dir) / "rows.jsonl")
    ids = {r["id"] for r in tpu}
    gpu = []
    for f in Path(a.archive).glob("*/rows.jsonl"):
        for r in rows(f):
            if r.get("id") in ids and str(r.get("arm", "main")).startswith("v11"):
                gpu.append(dict(r, slug=f.parent.name))
    print("TPU", profile(tpu))
    print("GPU", profile(gpu), "from", sorted({r["slug"] for r in gpu}))
    t, g = collections.defaultdict(list), collections.defaultdict(list)
    for r in tpu:
        t[r["id"]].append(bool(r.get("resolved")))
    for r in gpu:
        g[r["id"]].append(bool(r.get("resolved")))
    both = sorted(i for i in ids if g[i])
    print(f"\nper task (TPU solves/tries | GPU solves/runs), {len(both)} tasks with GPU history:")
    xs, ys = [], []
    for i in both:
        xs.append(sum(t[i]) / len(t[i])); ys.append(sum(g[i]) / len(g[i]))
        print(f"  {i:40s} TPU {sum(t[i])}/{len(t[i])}   GPU {sum(g[i])}/{len(g[i])}")
    if len(both) > 2 and st.pstdev(xs) > 0 and st.pstdev(ys) > 0:
        print(f"task-level correlation of solve rates: {st.correlation(xs, ys):.2f}; mean TPU {st.mean(xs):.2f} vs GPU {st.mean(ys):.2f}")


if __name__ == "__main__":
    main()
