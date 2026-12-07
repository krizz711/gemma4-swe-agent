"""Do our bundle choices hold on HARD tasks? Paired arm comparisons split by task difficulty, set against the leaderboard.

The leaderboard solves about 8/60 (13%) with the v11 family while our local sets solve 25-45%, so the hidden tasks look
like our hard tier. For each paired eval (X1, X2, X3, AD, A3, BIG) a task's difficulty is its base-model solve rate over
all archived runs NOT in that eval (>= 3 runs): an arm's own runs never decide which tier its tasks land in.

Also, over all base runs: how solved runs differ from failed runs of the same task in thinking (completion tokens), call
count, first-edit timing and timeouts, per tier.

Usage: python tools/difficulty_arms.py [--archive C:/dev/g4-rollouts] --out research/figs/difficulty
"""
import argparse
import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behaviour_patterns import ADAPTER_ARM, load_runs, tier_of  # noqa: E402

GROUPS = {"X1": ["g4-x1-pub", "g4-x1-exam"], "X2": ["g4-x2-puba", "g4-x2-pubb", "g4-x2-exam"],
          "X3": ["g4-x3-puba", "g4-x3-pubb", "g4-x3-exam"], "AD": ["g4-ad-pub", "g4-ad-exam"], "A3": ["g4-a3-puba"],
          "BIG": ["g4-big-pub-r1", "g4-big-pub-r2", "g4-big-exam"]}
LB = {"v11": 0.15, "v8": 0.13, "t1kr60": 0.13, "fast": 0.08, "a3": 0.13, "a2": 0.12}   # one leaderboard draw each
TIERS = ["easy", "medium", "hard", "never"]
REPLICATE = re.compile(r"(?<=\d)[ab]$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = load_runs(a.archive, skip_arms=re.compile(r"^(lora|e\d|fin|final|adapter|l2e|l2fin)", re.I))
    for r in runs:
        r["arm"] = REPLICATE.sub("", str(r["arm"]))
    base = [r for r in runs if not ADAPTER_ARM.match(r["arm"])]
    out = dict(groups={}, lb={}, same_task={}, solved_profile={})

    for g, slugs in GROUPS.items():
        outside = collections.defaultdict(list)
        for r in base:
            if r["slug"] not in slugs:
                outside[r["id"]].append(r["solved"])
        tier = {t: tier_of(sum(v) / len(v)) for t, v in outside.items() if len(v) >= 3}
        rs = [r for r in runs if r["slug"] in slugs and r["id"] in tier]
        arms = sorted({r["arm"] for r in rs}, key=lambda x: (x != "v11", x))
        res = {}
        for arm in arms:
            res[arm] = {}
            for t in TIERS:
                x = [r["solved"] for r in rs if r["arm"] == arm and tier[r["id"]] == t]
                res[arm][t] = (sum(x), len(x))
        # paired vs v11 on medium + hard + never tasks: per task, mean solved(arm) - mean solved(v11)
        paired = {}
        for arm in arms[1:]:
            by_t = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in rs:
                if r["arm"] in (arm, "v11"):
                    by_t[r["id"]][r["arm"]].append(r["solved"])
            for scope, keep in (("easy", {"easy"}), ("medium+hard+never", {"medium", "hard", "never"})):
                d = [st.mean(v[arm]) - st.mean(v["v11"]) for tid, v in by_t.items()
                     if tier[tid] in keep and v[arm] and v["v11"]]
                paired.setdefault(arm, {})[scope] = dict(tasks=len(d), wins=sum(x > 0 for x in d), losses=sum(x < 0 for x in d),
                                                          net=round(sum(d), 1))
        ids = {r["id"] for r in rs}
        out["groups"][g] = dict(tiers={t: sum(tier[i] == t for i in ids) for t in TIERS}, solve=res, paired=paired)
        print(f"\n=== {g}: its tasks by outside difficulty {out['groups'][g]['tiers']}")
        for arm in arms:
            print(f"  {arm:8s} " + "  ".join(f"{t} {s}/{n}" for t, (s, n) in res[arm].items()))
        for arm, p in paired.items():
            print(f"  {arm} vs v11 (paired, per-task mean diff): easy {p['easy']}, harder {p['medium+hard+never']}")

    # leaderboard vs local, pooled over every eval an arm shares with v11
    print("\n=== leaderboard draw vs local paired net vs v11 (easy | medium+hard+never)")
    for arm, lb in LB.items():
        e = h = 0.0; te = th = 0
        for g in out["groups"].values():
            p = g["paired"].get(arm)
            if p:
                e += p["easy"]["net"]; te += p["easy"]["tasks"]; h += p["medium+hard+never"]["net"]; th += p["medium+hard+never"]["tasks"]
        out["lb"][arm] = dict(lb=lb, easy_net=round(e, 1), easy_tasks=te, hard_net=round(h, 1), hard_tasks=th)
        print(f"  {arm:7s} LB {lb:.2f}   easy {e:+5.1f} on {te:3d} tasks   harder {h:+5.1f} on {th:3d} tasks")

    # base runs: same-task solved minus failed, per pooled tier
    by_task = collections.defaultdict(list)
    for r in base:
        by_task[r["id"]].append(r)
    rate = {t: sum(x["solved"] for x in v) / len(v) for t, v in by_task.items() if len(v) >= 3}
    feats = {"tokens per call": lambda r: r["tokens"] / max(1, r["calls"]), "tokens": lambda r: r["tokens"],
             "calls": lambda r: r["calls"], "first edit call": lambda r: r["first_edit"] or r["calls"] + 1,
             "reads before edit": lambda r: r["reads_pre"], "searches before edit": lambda r: r["search_pre"],
             "timeout": lambda r: float(r["timeout"]), "seconds": lambda r: r["agent_s"] or 0}
    print("\n=== base runs, same task: solved minus failed (mean over tasks with both outcomes)")
    for t in ["easy", "medium", "hard"]:
        d = collections.defaultdict(list)
        for tid, v in by_task.items():
            if tid in rate and tier_of(rate[tid]) == t:
                w, l = [x for x in v if x["solved"]], [x for x in v if not x["solved"]]
                if w and l:
                    for k, f in feats.items():
                        d[k].append(st.mean(map(f, w)) - st.mean(map(f, l)))
        out["same_task"][t] = {k: round(st.mean(v), 2) for k, v in d.items()}
        print(f"  {t:6s} ({len(d['calls'])} tasks): " + ", ".join(f"{k} {v:+.2f}" for k, v in out["same_task"][t].items()))
    print("\n=== base runs: profile of SOLVED runs and timeout share of FAILED runs, per tier")
    for t in ["easy", "medium", "hard", "never"]:
        rs = [r for r in base if r["id"] in rate and tier_of(rate[r["id"]]) == t]
        w, l = [r for r in rs if r["solved"]], [r for r in rs if not r["solved"]]
        prof = {k: round(st.mean(map(f, w)), 1) for k, f in feats.items()} if w else {}
        prof["failed_timeout_share"] = round(st.mean(float(r["timeout"]) for r in l), 2) if l else None
        prof["failed_never_edited"] = round(st.mean(float(r["first_edit"] is None) for r in l), 2) if l else None
        out["solved_profile"][t] = prof
        print(f"  {t:6s} solved {len(w)}/{len(rs)}: {prof}")

    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "difficulty_arms.json").write_text(json.dumps(out, indent=1))
    plot(out, o / "arms_by_difficulty.png")
    print("wrote", o)


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8a63d2"]          # categorical slots 1-4; v11 always slot 1
    gs = [g for g in ("X1", "X2", "X3", "AD", "BIG") if g in out["groups"]]
    fig, axes = plt.subplots(1, len(gs), figsize=(3.3 * len(gs), 3.6), facecolor=surface, sharey=True)
    for ax, g in zip(axes, gs):
        ax.set_facecolor(surface)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        solve = out["groups"][g]["solve"]
        arms = list(solve)
        tiers = ["easy", "medium", "hard"]
        w = 0.8 / len(arms)
        for j, arm in enumerate(arms):
            v = [solve[arm][t][0] / solve[arm][t][1] if solve[arm][t][1] else 0 for t in tiers]
            ax.bar([i + (j - (len(arms) - 1) / 2) * w for i in range(3)], v, w * 0.92, color=colors[j % 4], label=arm)
        ax.set_xticks(range(3), [f"{t}\n({out['groups'][g]['tiers'][t]} tasks)" for t in tiers], fontsize=8, color=muted)
        ax.set_title(g, loc="left", fontsize=10, fontweight="bold", color=ink)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax.tick_params(colors=muted, labelsize=8)
    axes[0].set_ylabel("solve rate", color=muted)
    fig.suptitle("Arm solve rates by task difficulty (measured outside each eval; never-solved tier left out)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
