"""What does Gemma do in the runs it solves, at each task difficulty? Pools every archived eval/rollout of the base 31B.

Task difficulty = the task's solve rate over all pooled runs (tasks with >= 3 runs): easy (>= 2/3), medium (1/3-2/3),
hard (> 0, < 1/3), never (0). Per run, from calls.jsonl.gz: counts of search / read / repro / test / edit / submit /
text turns, the call index of the first edit, whether a repro ran before it, re-edits after it, completion tokens.

Figures (OUT/): difficulty.png, solve_by_behaviour.png (solve rate with vs without each behaviour, per tier),
same_task.png (solved minus failed runs of the same task, calls per activity, per tier), first_edit.png
(solve rate by when the first edit lands, per tier), patterns.json.

Usage: python tools/behaviour_patterns.py [--archive C:/dev/g4-rollouts] --out research/figs/patterns
"""
import argparse
import collections
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from activity_time import activity  # noqa: E402

ADAPTER_ARM = re.compile(r"^(a\d|a3[b-d]?|lora|e\d|final|adapter|l2fin)", re.I)
SKIP_SLUGS = {"g4-12b-exam", "lora_r1", "exam_lora_r2", "pilot_rollout", "v7_smoke", "v8_smoke"}
TIERS = ["easy", "medium", "hard", "never"]


def load_runs(archive, skip_arms=ADAPTER_ARM):
    runs = []
    for d in sorted(p for p in Path(archive).iterdir() if p.is_dir()):
        if d.name in SKIP_SLUGS or not (d / "calls.jsonl.gz").exists() or not (d / "rows.jsonl").exists():
            continue
        rows = [dict({"arm": "main"}, **json.loads(l)) for l in open(d / "rows.jsonl", encoding="utf-8")]
        key = lambda x: x.get("run_id") or (x.get("id") or x.get("task"), x.get("arm") or "main")
        rows = {key(r): r for r in rows if not skip_arms.match(str(r.get("arm")))}
        calls = collections.defaultdict(list)
        with gzip.open(d / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                k = c.get("run_id") or (c.get("task"), c.get("arm") or "main")
                if k in rows and c.get("ok"):
                    msgs = c.get("messages") or []
                    if len(msgs) == 1 and str(msgs[0].get("content", "")).startswith("The following is a conversation"):
                        continue   # compaction summary call
                    calls[k].append((float(c["t_start"]), activity(c.get("response")), c.get("completion_tokens") or 0))
        for k, cs in calls.items():
            r = rows[k]
            cs.sort()
            acts = [a for _, a, _ in cs]
            tool_acts = [a for a in acts if a != "text"]
            fe = next((i for i, a in enumerate(tool_acts) if a == "edit"), None)
            pre = tool_acts[:fe] if fe is not None else tool_acts
            n = collections.Counter(acts)
            runs.append(dict(slug=d.name, id=r.get("id") or r.get("task"), arm=r.get("arm"), solved=bool(r.get("resolved")),
                             n=n, first_edit=(fe + 1) if fe is not None else None, repro_pre="repro" in pre,
                             reads_pre=pre.count("read"), search_pre=pre.count("search"),
                             re_edits=(n["edit"] - 1) if fe is not None else 0,
                             long_calls=sum(1 for _, _, t in cs if t >= 300), tokens=sum(t for _, _, t in cs),
                             calls=len(cs), timeout="timeout" in str(r.get("err")), agent_s=r.get("agent_s")))
    return runs


def tier_of(rate):
    return "never" if rate == 0 else "hard" if rate < 1 / 3 else "medium" if rate < 2 / 3 else "easy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = load_runs(a.archive)
    by_task = collections.defaultdict(list)
    for r in runs:
        by_task[r["id"]].append(r)
    rate = {t: sum(x["solved"] for x in rs) / len(rs) for t, rs in by_task.items() if len(rs) >= 3}
    runs = [dict(r, tier=tier_of(rate[r["id"]])) for r in runs if r["id"] in rate]
    print(f"{len(runs)} runs (base 31B, no adapters) on {len(rate)} tasks with >= 3 runs, from {len({r['slug'] for r in runs})} evals")
    tier_tasks = collections.Counter(tier_of(v) for v in rate.values())
    tier_runs = collections.Counter(r["tier"] for r in runs)
    print("tasks per tier:", {t: tier_tasks[t] for t in TIERS}, "| runs per tier:", {t: tier_runs[t] for t in TIERS})

    behaviours = [
        ("reproduces before the first edit", lambda r: r["repro_pre"]),
        ("first edit by call 12", lambda r: r["first_edit"] is not None and r["first_edit"] <= 12),
        ("at most 8 reads before editing", lambda r: r["first_edit"] is not None and r["reads_pre"] <= 8),
        ("at most 5 searches before editing", lambda r: r["first_edit"] is not None and r["search_pre"] <= 5),
        ("re-edits after the first edit", lambda r: r["re_edits"] >= 1),
        ("submits at most once", lambda r: r["n"]["submit"] <= 1),
    ]
    out = dict(tiers={t: dict(tasks=tier_tasks[t], runs=tier_runs[t]) for t in TIERS}, behaviours={}, same_task={}, first_edit={})
    for name, f in behaviours:
        out["behaviours"][name] = {}
        for t in ["easy", "medium", "hard"]:
            rs = [r for r in runs if r["tier"] == t]
            yes = [r for r in rs if f(r)]
            no = [r for r in rs if not f(r)]
            out["behaviours"][name][t] = dict(yes_rate=sum(r["solved"] for r in yes) / len(yes) if yes else None, yes_n=len(yes),
                                              no_rate=sum(r["solved"] for r in no) / len(no) if no else None, no_n=len(no))
    acts = ["search", "read", "repro", "test", "edit", "check", "submit", "text"]
    for t in ["easy", "medium", "hard"]:
        diffs = collections.defaultdict(list)
        for tid, rs in by_task.items():
            rs = [r for r in runs if r["id"] == tid and r["tier"] == t]
            ws, ls = [r for r in rs if r["solved"]], [r for r in rs if not r["solved"]]
            if ws and ls:
                for k in acts:
                    diffs[k].append(st.mean(w["n"][k] for w in ws) - st.mean(l["n"][k] for l in ls))
        out["same_task"][t] = {k: (round(st.mean(v), 2), len(v)) for k, v in diffs.items()}
    bins = [(1, 8), (9, 12), (13, 16), (17, 20), (21, 99)]
    for t in ["easy", "medium", "hard"]:
        rs = [r for r in runs if r["tier"] == t]
        row = {}
        for lo, hi in bins:
            b = [r for r in rs if r["first_edit"] is not None and lo <= r["first_edit"] <= hi]
            row[f"{lo}-{hi}" if hi < 99 else f"{lo}+"] = (sum(r["solved"] for r in b) / len(b), len(b)) if len(b) >= 15 else (None, len(b))
        b = [r for r in rs if r["first_edit"] is None]
        row["never edits"] = (sum(r["solved"] for r in b) / len(b), len(b)) if b else (None, 0)
        out["first_edit"][t] = row
    print(json.dumps(out, indent=1))
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "patterns.json").write_text(json.dumps(out, indent=1))
    plot(out, o)
    print("wrote", o)


INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"
YES, NO = "#2a78d6", "#eb6834"                       # categorical slots 1-2 (validated pair)
TIER_C = {"easy": "#86b6ef", "medium": "#2a78d6", "hard": "#184f95"}   # ordinal blue ramp, steps 250 / 450 / 600
POS, NEG = "#2a78d6", "#e34948"                      # diverging pair


def _ax_style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot(out, o):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. difficulty
    fig, ax = plt.subplots(figsize=(6, 3), facecolor=SURFACE)
    _ax_style(ax)
    vals = [out["tiers"][t]["tasks"] for t in TIERS]
    bars = ax.bar(TIERS, vals, color=[TIER_C.get(t, "#b9b7b1") for t in TIERS], width=0.6)
    for b, v, t in zip(bars, vals, TIERS):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v} tasks\n{out['tiers'][t]['runs']} runs",
                ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel("tasks", color=MUTED)
    ax.set_title("Task difficulty: solve rate over all pooled runs", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.text(0, -0.28, "easy >= 2/3 solved, medium 1/3-2/3, hard below 1/3, never 0", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(o / "difficulty.png", dpi=150)
    plt.close(fig)

    # 2. solve rate with vs without each behaviour, per tier (small multiples)
    names = list(out["behaviours"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), facecolor=SURFACE, sharey=True)
    for ax, name in zip(axes.flat, names):
        _ax_style(ax)
        d = out["behaviours"][name]
        xs = range(3)
        for j, (key, color, label) in enumerate([("yes_rate", YES, "does it"), ("no_rate", NO, "does not")]):
            v = [d[t][key] if d[t][key] is not None else 0 for t in ["easy", "medium", "hard"]]
            ns = [d[t][key.replace("rate", "n")] for t in ["easy", "medium", "hard"]]
            bb = ax.bar([x + (j - 0.5) * 0.36 for x in xs], v, width=0.34, color=color, label=label)
            for b, val, n in zip(bb, v, ns):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.0%}", ha="center", fontsize=7, color=INK)
                ax.text(b.get_x() + b.get_width() / 2, 0.015, f"n{n}", ha="center", fontsize=6, color="white" if val > 0.12 else MUTED)
        ax.set_xticks(list(xs), ["easy", "medium", "hard"])
        ax.set_ylim(0, 1.08)
        ax.set_title(name, loc="left", fontsize=9, color=INK)
    axes.flat[0].set_ylabel("solve rate", color=MUTED)
    axes.flat[3].set_ylabel("solve rate", color=MUTED)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Solve rate when Gemma does / does not do each thing, by task difficulty", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(o / "solve_by_behaviour.png", dpi=150)
    plt.close(fig)

    # 3. same-task contrasts (solved minus failed, calls per run), diverging
    acts = ["search", "read", "repro", "test", "edit", "check", "submit", "text"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), facecolor=SURFACE, sharex=True)
    for ax, t in zip(axes, ["easy", "medium", "hard"]):
        _ax_style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
        d = out["same_task"][t]
        v = [d.get(k, (0, 0))[0] for k in acts]
        ax.barh(acts, v, color=[POS if x > 0 else NEG for x in v], height=0.6)
        for i, x in enumerate(v):
            ax.text(x + (0.08 if x >= 0 else -0.08), i, f"{x:+.1f}", va="center", ha="left" if x >= 0 else "right", fontsize=7, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-3.9, 2.4)   # room for the value labels left of the longest bars
        ax.invert_yaxis()
        n_tasks = max((n for _, n in d.values()), default=0)
        ax.set_title(f"{t} tasks ({n_tasks} with both outcomes)", loc="left", fontsize=9, color=INK)
    axes[1].set_xlabel("calls per run: solved run minus failed run of the SAME task", color=MUTED)
    fig.suptitle("On the same task, what do solved runs do differently?", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(o / "same_task.png", dpi=150)
    plt.close(fig)

    # 4. first-edit timing, one line per tier (ordinal ramp, direct labels)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor=SURFACE)
    _ax_style(ax)
    keys = list(out["first_edit"]["medium"].keys())
    for t in ["easy", "medium", "hard"]:
        row = out["first_edit"][t]
        pts = [(i, row[k][0]) for i, k in enumerate(keys) if row[k][0] is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=TIER_C[t], lw=2, marker="o", ms=5)
            ax.text(pts[0][0] - 0.15, pts[0][1], t, color=INK, fontsize=8, va="center", ha="right")   # left end: the right ends meet at 0
    ax.set_xlim(-0.75, len(keys) - 0.6)
    ax.set_xticks(range(len(keys)), [f"call {k}" if k != "never edits" else k for k in keys], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("solve rate", color=MUTED)
    ax.set_title("Solve rate by when the first edit lands, per difficulty (bins with >= 15 runs)", loc="left",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(o / "first_edit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
