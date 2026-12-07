"""Read the medium test (g4-medium-test-a/b/c): every candidate vs v11 on the 38 held-out medium tasks, one try per notebook.

Per arm: solves over all task-tries, per-task solve counts, paired task wins/losses against v11 (a task counts as a win when
the arm solved it in more of the tries than v11), the same on DPO1's 26 clean tasks and by task source, time and timeouts,
and a repository-clustered bootstrap interval of the difference in solves (tasks of one repo resampled together).
Decision rule fixed before the results (27 Oct): a winner needs >= +6 task-tries over 76 (2 tries), clearly more task wins
than losses, and holds on DPO1's clean 26.
Usage: python tools/medium_test.py DIR_A DIR_B [DIR_C] --out research/figs/medium_test
"""
import argparse
import collections
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "train"))
from select_rft import repo_of  # noqa: E402

CLEAN = set((ROOT / "research" / "splits" / "mixed_eval_dpo1.txt").read_text().split())


def source(t):
    return "synthetic" if t.startswith(("reb_", "syn_")) else "public"


def repo(t):
    return repo_of(t) if t.startswith(("reb_", "syn_")) else t.rsplit("_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [dict(json.loads(l), try_=Path(d).name) for d in a.dirs for l in open(Path(d) / "rows.jsonl", encoding="utf-8")]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    tasks = sorted({r["id"] for r in rows})
    tries = sorted({r["try_"] for r in rows})
    sol = collections.defaultdict(int)       # (arm, task) -> solves over tries
    n = collections.defaultdict(int)
    for r in rows:
        sol[(r["arm"], r["id"])] += bool(r.get("resolved")); n[(r["arm"], r["id"])] += 1
    print(f"{len(rows)} runs, {len(tasks)} tasks x {len(arms)} arms x {len(tries)} tries; crashes {sum('crash' in r for r in rows)}")
    base = "v11"
    out = {}
    print(f"\n{'arm':6s} {'solved':>10s} {'clean26':>9s} {'public':>8s} {'synth':>7s} {'wins':>5s} {'losses':>6s} "
          f"{'net':>5s}  {'90% CI (repo bootstrap)':>24s} {'agent_s':>8s} {'timeouts':>8s}")
    repos = collections.defaultdict(list)
    for t in tasks:
        repos[repo(t)].append(t)
    rng = random.Random(0)
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        s = sum(sol[(arm, t)] for t in tasks)
        tot = sum(n[(arm, t)] for t in tasks)
        cl = sum(sol[(arm, t)] for t in tasks if t in CLEAN)
        pub = sum(sol[(arm, t)] for t in tasks if source(t) == "public")
        syn = sum(sol[(arm, t)] for t in tasks if source(t) == "synthetic")
        d = {t: sol[(arm, t)] - sol[(base, t)] for t in tasks}
        wins, losses = sum(v > 0 for v in d.values()), sum(v < 0 for v in d.values())
        boots = []
        keys = list(repos)
        for _ in range(4000):
            pick = [rng.choice(keys) for _ in keys]
            boots.append(sum(d[t] for k in pick for t in repos[k]))
        boots.sort()
        lo, hi = boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots)) - 1]
        sec = st.mean(r.get("agent_s") or 0 for r in rs)
        to = sum("timeout" in str(r.get("err")).lower() for r in rs)
        out[arm] = dict(solved=s, of=tot, clean=cl, public=pub, synthetic=syn, wins=wins, losses=losses, net=sum(d.values()),
                        ci90=[lo, hi], agent_s=round(sec, 1), timeouts=to)
        ci = "" if arm == base else f"[{lo:+d}, {hi:+d}]"
        print(f"{arm:6s} {s:4d}/{tot:<4d}  {cl:4d}     {pub:4d}    {syn:4d}  "
              f"{'' if arm == base else wins:>5} {'' if arm == base else losses:>6} {'' if arm == base else sum(d.values()):>+5}"
              f"  {ci:>24s} {sec:8.0f} {to:8d}" if arm != base else
              f"{arm:6s} {s:4d}/{tot:<4d}  {cl:4d}     {pub:4d}    {syn:4d}  {'':>5} {'':>6} {'':>5}  {'':>24s} {sec:8.0f} {to:8d}")
    print("\nper task (solves per arm over the tries; * = DPO1-clean):")
    print("  " + " ".join(f"{x:>5s}" for x in arms))
    for t in tasks:
        print("  " + " ".join(f"{sol[(x, t)]:>5d}" for x in arms) + f"   {t}{' *' if t in CLEAN else ''}")
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "medium_test.json").write_text(json.dumps(out, indent=1))
        plot(out, arms, base, o / "medium_test.png", len(tasks), len(tries))
        print("wrote", o)


def plot(out, arms, base, path, n_tasks, n_tries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=surface, gridspec_kw={"width_ratios": [1, 1.2]})
    for ax in (a, b):
        ax.set_facecolor(surface)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=muted)
    vals = [out[x]["solved"] for x in arms]
    cols = ["#52514e" if x == base else "#2a78d6" for x in arms]
    a.bar(arms, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v + 0.5, f"{v}", ha="center", color=ink, fontsize=9)
    a.set_ylabel(f"task-tries solved (of {n_tasks * n_tries})", color=muted)
    a.set_title(f"Held-out medium tasks, {n_tries} tries", loc="left", fontsize=10, fontweight="bold", color=ink)
    a.grid(axis="y", color=grid, lw=0.6)
    others = [x for x in arms if x != base]
    for i, x in enumerate(others):
        lo, hi = out[x]["ci90"]
        b.plot([lo, hi], [i, i], color="#2a78d6", lw=2.5)
        b.plot([out[x]["net"]], [i], "o", color="#2a78d6", ms=7)
        b.text(hi + 0.4, i, f"{out[x]['net']:+d}  (wins {out[x]['wins']}, losses {out[x]['losses']})", va="center",
               color=ink, fontsize=8.5)
    b.axvline(0, color=muted, lw=1, ls="--")
    b.set_yticks(range(len(others)), others)
    b.invert_yaxis()
    b.set_xlabel(f"solves minus {base}'s, 90% interval (repos resampled)", color=muted)
    b.set_title(f"Each candidate vs {base}", loc="left", fontsize=10, fontweight="bold", color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
