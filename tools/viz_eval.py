"""Figures for a paired multi-arm eval (rows.jsonl from build_eval_notebook): what each arm solves, how it wins and
loses against the first arm, and how its behaviour moves (calls, time, patches, when it first edits).

Same source runs inside the eval notebook (embedded as a cell) and locally for the paper:
  python tools/viz_eval.py research/g4-big-pub-r1/rows.jsonl [more rows.jsonl ...] --out research/figs/big_pub
Palette: the dataviz reference categorical slots 1-3 (validated all-pairs, light), wins/losses on its diverging
blue<->red pair with a gray neutral; every mark carries a direct label (slot 3 is below 3:1 on the surface).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ARM_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a63d2", "#c4952b"]   # categorical slots 1-5, fixed order = arm order
WIN, LOSS, NEUTRAL = "#2a78d6", "#e34948", "#c9c8c2"     # diverging poles + gray
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def _style():
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False})


def paired(df):
    """Rows of tasks that EVERY arm finished (a wall-budget stop can leave the last tasks unpaired)."""
    arms = list(dict.fromkeys(df.arm))
    done = df.groupby("id").arm.nunique()
    keep = done[done == len(arms)].index
    return df[df.id.isin(keep)].copy(), arms


def _colors(arms):
    """Replicate runs of one agent (a3, a3b, a3c ...: a trailing letter after a digit) share that agent's colour, so the
    3-slot palette covers 3 AGENTS. More agents raise ValueError, which the notebooks' plot cell catches: the 22 Oct exam
    notebook ran all 150 runs and then died here on a SystemExit, which `except Exception` does not catch."""
    agents = list(dict.fromkeys(re.sub(r"(?<=\d)[b-z]$", "", a) for a in arms))
    if len(agents) > len(ARM_COLORS):
        raise ValueError(f"{len(agents)} agents: the palette has {len(ARM_COLORS)} slots; facet instead")
    slot = dict(zip(agents, ARM_COLORS))
    return {a: slot[re.sub(r"(?<=\d)[b-z]$", "", a)] for a in arms}


def fig_outcomes(df, arms, col):
    """Solved per arm, and paired wins/losses of each later arm against the first."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    n = df.id.nunique()
    solved = [int(df[df.arm == x].resolved.sum()) for x in arms]
    a.bar(arms, solved, color=[col[x] for x in arms], width=0.55)
    for i, s in enumerate(solved):
        a.text(i, s + n * 0.01, f"{s}/{n}\n{s / n:.0%}", ha="center", va="bottom", color=INK, fontsize=9)
    a.set_ylim(0, max(solved) * 1.3 + 1)
    a.set_ylabel("tasks solved")
    a.set_title(f"Solved, paired over {n} tasks")
    a.grid(axis="x", visible=False)
    piv = df.pivot_table(index="id", columns="arm", values="resolved", aggfunc="max")
    base, others = arms[0], arms[1:]
    y = np.arange(len(others))
    for i, x in enumerate(others):
        w = int(((piv[x] == 1) & (piv[base] == 0)).sum())
        lo = int(((piv[x] == 0) & (piv[base] == 1)).sum())
        b.barh(i, w, color=WIN, height=0.5)
        b.barh(i, -lo, color=LOSS, height=0.5)
        b.text(w + 0.2, i, f"+{w} won", va="center", color=INK, fontsize=9)
        b.text(-lo - 0.2, i, f"lost {lo}", va="center", ha="right", color=INK, fontsize=9)
    m = max([1] + [abs(t.get_position()[0]) for t in b.texts]) + 3
    b.set_xlim(-m, m)
    b.axvline(0, color=INK2, lw=0.8)
    b.set_yticks(y, [f"{x} vs {base}" for x in others])
    b.set_xlabel("tasks (only one of the two arms solved them)")
    b.set_title("Paired wins and losses against the first arm")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_behaviour(df, arms, col):
    """How behaviour moves: calls per task, time per task, patch rate, and the call at which the first edit lands."""
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.4))
    axs = axs.ravel()
    base = arms[0]
    # calls and wall time per task: one box per arm, median labeled
    for ax, key, label in ((axs[0], "tool_calls", "tool calls per task"), (axs[1], "wall_s", "wall seconds per task")):
        data = [df[df.arm == x][key].dropna().values for x in arms]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": INK, "lw": 1.5})
        for patch, x in zip(bp["boxes"], arms):
            patch.set(facecolor=col[x], alpha=0.85, edgecolor=SURFACE, linewidth=2)
        ax.set_xticks(range(1, len(arms) + 1), arms)
        for i, d in enumerate(data, 1):
            if len(d):
                ax.text(i, np.median(d), f" {np.median(d):.0f}", va="bottom", ha="left", color=INK, fontsize=8.5)
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    mean = df.groupby("arm").wall_s.mean()
    axs[0].set_title("Tool calls per task")
    axs[1].set_title("Wall time per task")
    axs[1].text(1.0, 1.015, "mean vs " + base + ": " + ", ".join(f"{x} {mean[x] / mean[base]:.2f}x" for x in arms[1:]),
                transform=axs[1].transAxes, ha="right", va="bottom", color=INK2, fontsize=8.5)
    # patch rate and resolved-given-patch: two shares on one % axis
    has_patch = df.assign(patched=df.patch_chars.fillna(0) > 0)
    g = has_patch.groupby("arm").agg(patched=("patched", "mean"), solved=("resolved", "mean"))
    g["solved_if_patched"] = has_patch[has_patch.patched].groupby("arm").resolved.mean()
    w, xs = 0.36, np.arange(len(arms))
    for j, (key, alpha) in enumerate((("patched", 1.0), ("solved_if_patched", 0.5))):
        vals = [float(g.loc[x, key]) if x in g.index and pd.notna(g.loc[x, key]) else 0.0 for x in arms]
        axs[2].bar(xs + (j - 0.5) * w, vals, w * 0.92, color=[col[x] for x in arms], alpha=alpha)
        for i, v in enumerate(vals):
            axs[2].text(xs[i] + (j - 0.5) * w, v + 0.01, f"{v:.0%}", ha="center", va="bottom", color=INK, fontsize=8)
    axs[2].set_xticks(xs, arms)
    axs[2].set_ylim(0, 1.15)
    axs[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axs[2].set_title("Commitment")
    from matplotlib.patches import Patch            # neutral swatches: the measure, not an arm
    axs[2].legend(handles=[Patch(color=INK2, alpha=1.0, label="made a patch"),
                           Patch(color=INK2, alpha=0.5, label="solved, if it made one")],
                  loc="upper right", fontsize=8, ncol=2)
    axs[2].grid(axis="x", visible=False)
    # first edit: cumulative share of runs that have edited by call k (runs that never edit stay below 100%)
    ax = axs[3]
    if "first_edit_at" in df:
        kmax = int(np.nanmax(df.tool_calls.fillna(0).values.astype(float))) if len(df) else 30
        ks = np.arange(0, max(kmax, 1) + 1)
        for x in arms:
            fe = df[df.arm == x].first_edit_at.astype(float).values
            share = [(fe <= k).sum() / max(len(fe), 1) for k in ks]
            ax.step(ks, share, where="post", color=col[x], lw=2, label=x)
            ax.text(ks[-1], share[-1], f" {x} {share[-1]:.0%}", va="center", color=INK, fontsize=8.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("tool call")
        ax.set_ylabel("runs that have edited")
        ax.set_title("When the first edit lands")
        ax.legend(loc="upper left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "first_edit_at not recorded\n(rows from before 19 Oct)", ha="center", va="center",
                color=INK2, transform=ax.transAxes)
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def fig_repos(df, arms, col):
    """Solved share per repository and arm (small multiples would crowd; grouped bars, labeled)."""
    t = df.groupby(["repo", "arm"]).resolved.agg(["sum", "count"]).reset_index()
    repos = sorted(t.repo.unique())
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(repos) * len(arms) / 2), 3.4))
    w = 0.8 / len(arms)
    for j, x in enumerate(arms):
        for i, r in enumerate(repos):
            row = t[(t.repo == r) & (t.arm == x)]
            if row.empty:
                continue
            s, c = int(row["sum"].iloc[0]), int(row["count"].iloc[0])
            ax.bar(i + (j - (len(arms) - 1) / 2) * w, s / c, w * 0.92, color=col[x], label=x if i == 0 else None)
            ax.text(i + (j - (len(arms) - 1) / 2) * w, s / c + 0.01, f"{s}/{c}", ha="center", va="bottom",
                    color=INK, fontsize=7.5)
    ax.set_xticks(range(len(repos)), [r.split("/")[-1] for r in repos], rotation=20, ha="right")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.1)
    ax.set_title("Solved share by repository")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_eval(df, out_dir, show=False):
    """Write outcomes.png, behaviour.png, repos.png (+ paired_table.csv for a table view). Returns the paths."""
    _style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, arms = paired(df)
    col = _colors(arms)
    paths = []
    for name, fn in (("outcomes", fig_outcomes), ("behaviour", fig_behaviour), ("repos", fig_repos)):
        if name == "outcomes" and len(arms) < 2:
            continue
        fig = fn(df, arms, col)
        p = out / f"{name}.png"
        fig.savefig(p, dpi=160, bbox_inches="tight")
        paths.append(p)
        if show:
            plt.show()
        plt.close(fig)
    cols = [c for c in ("tool_calls", "wall_s", "first_edit_at", "patch_chars") if c in df]
    tab = df.groupby("arm").agg(tasks=("id", "nunique"), solved=("resolved", "sum"), **{c: (c, "mean") for c in cols})
    tab.round(2).to_csv(out / "paired_table.csv")
    return paths


def first_edit_from_trace(path):
    """Same rule as the eval notebook's trace_stats: the 1-based call that first tried to change a file."""
    try:
        tr = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    k = 0
    for s in tr.get("steps", []):
        for c in (s.get("tool_calls") or []):
            k += 1
            n = c.get("function_name") or c.get("name")
            if n in ("edit_file", "write_file") or (n == "run_skill_script" and re.search(r"edit[-_]lines", str(c.get("arguments")))):
                return k
    return float("nan")                                       # ran, never edited


def add_first_edit(df, run_dir):
    """Rows recorded before 19 Oct lack first_edit_at: read it from the run's saved traces."""
    run_dir = Path(run_dir)
    def one(r):
        p = run_dir / f"results_{r.arm}_w{r.worker}" / "traces" / f"trace_{r.id}.json"
        return first_edit_from_trace(p) if p.exists() else None
    df["first_edit_at"] = [one(r) for r in df.itertuples()]
    return df


def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else "research/figs/eval"
    keep = args[args.index("--arms") + 1].split(",") if "--arms" in args else None
    files = [a for a in args if a.endswith(".jsonl")]
    parts = []
    for f in files:
        d = pd.read_json(f, lines=True, convert_dates=False)
        if "first_edit_at" not in d:
            d = add_first_edit(d, Path(f).parent)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if keep:
        df = df[df.arm.isin(keep)]
        df["arm"] = pd.Categorical(df.arm, categories=keep, ordered=True)
        df = df.sort_values("arm")
        df["arm"] = df.arm.astype(str)
    if df.id.duplicated().any() and len(files) > 1:          # replicate runs: keep tasks distinct per file
        df["id"] = [f"{i}#{k}" for k, f in enumerate(files) for i in pd.read_json(f, lines=True, convert_dates=False).id]
    for p in plot_eval(df, out):
        print("wrote", p)


if __name__ == "__main__":
    main()
