"""Training figures for TPU LoRA runs (build_tpu_notebook): loss per step with a rolling mean, and step time per
sequence bucket. Reads the kernel log (`step N: T=... loss L (S s)` lines) or tpu_metrics.json; several runs overlay
on one loss axis (e.g. A1 vs A2) in the fixed categorical order.

Same source runs inside the TPU notebook (embedded) and locally for the paper:
  python tools/viz_train.py A1=research/tpu_a1/g4-tpu-a1.log A2=research/tpu_a2/g4-tpu-a2.log --out research/figs/train
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]        # dataviz categorical slots 1-3 (validated all-pairs, light)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
STEP = re.compile(r"step (\d+): T=(\d+) loss ([\d.]+) \(([\d.]+)s\)")
EXPORT = re.compile(r"exported adapter_e(\d+) after (\d+) steps")


def _style():
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False})


def read_log(path):
    """-> dict(steps, T, loss, sec, exports). Accepts a Kaggle kernel log (JSON list of stream records) or plain text."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        text = "".join(r.get("data", "") for r in json.loads(raw))
    except Exception:
        text = raw
    rows = [(int(a), int(b), float(c), float(d)) for a, b, c, d in STEP.findall(text)]
    steps, T, loss, sec = (np.array(x) for x in zip(*rows)) if rows else ([], [], [], [])
    return dict(steps=np.asarray(steps), T=np.asarray(T), loss=np.asarray(loss), sec=np.asarray(sec),
                exports=[int(s) for _, s in EXPORT.findall(text)])


def from_metrics(metrics):
    """In-notebook source: METRICS from build_tpu_notebook (train_losses, plus step_T / step_s when recorded)."""
    loss = np.asarray(metrics.get("train_losses", []), float)
    n = len(loss)
    return dict(steps=np.arange(n), loss=loss, T=np.asarray(metrics.get("step_T", [np.nan] * n), float),
                sec=np.asarray(metrics.get("step_s", [np.nan] * n), float), exports=metrics.get("export_steps", []))


def rolling(x, w):
    if len(x) < 2:
        return x
    w = max(1, min(w, len(x)))
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, np.nan), out])


def plot_train(runs, out_dir, base_nll=None):
    """runs: {name: dict from read_log/from_metrics}. Writes train_loss.png and step_time.png; returns the paths."""
    _style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if len(runs) > len(RUN_COLORS):
        raise SystemExit(f"{len(runs)} runs: the palette validates 3; plot them in groups")
    col = dict(zip(runs, RUN_COLORS))
    paths = []
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, r in runs.items():
        if not len(r["loss"]):
            continue
        w = max(5, len(r["loss"]) // 20)
        ax.plot(r["steps"], r["loss"], color=col[name], lw=0.6, alpha=0.3)
        rm = rolling(r["loss"], w)
        ax.plot(r["steps"], rm, color=col[name], lw=2, label=f"{name} (mean of {w} steps)")
        last = rm[~np.isnan(rm)][-1] if np.any(~np.isnan(rm)) else r["loss"][-1]
        ax.text(r["steps"][-1], last, f"  {name} {last:.3f}", va="center", color=INK, fontsize=9)
        for e in r["exports"]:
            ax.axvline(e, color=col[name], lw=0.8, ls=":")
    allv = np.concatenate([r["loss"] for r in runs.values() if len(r["loss"])] or [np.zeros(1)])
    top = max(np.nanpercentile(allv, 98) * 1.3, (base_nll or 0) * 1.15)
    for name, r in runs.items():                     # a few long-tail steps would flatten the trend: clip and mark
        hi = r["loss"] > top
        if np.any(hi):
            ax.plot(r["steps"][hi], np.full(hi.sum(), top * 0.985), "^", ms=5, color=col[name], alpha=0.7)
    ax.set_ylim(0, top)
    ax.text(1.0, 1.01, f"steps above {top:.2f} drawn as ▲ at the top edge", transform=ax.transAxes, ha="right",
            va="bottom", color=INK2, fontsize=8)
    if base_nll is not None:
        ax.axhline(base_nll, color=INK2, lw=1, ls="--")
        ax.text(ax.get_xlim()[0], base_nll, f" base model {base_nll:.3f}", va="bottom", color=INK2, fontsize=8.5)
    ax.set_xlabel("training step (one conversation each)")
    ax.set_ylabel("loss on trained tokens (nats)")
    ax.set_title("Training loss", pad=20)
    ax.text(0.0, 1.01, "thin: per step · thick: rolling mean · dotted: epoch checkpoint", transform=ax.transAxes,
            ha="left", va="bottom", color=INK2, fontsize=8)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p = out / "train_loss.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    has_t = {n: r for n, r in runs.items() if len(r["T"]) and np.all(np.isfinite(r["T"]))}
    if has_t:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        buckets = sorted({int(t) for r in has_t.values() for t in r["T"]})
        w = 0.8 / len(has_t)
        for j, (name, r) in enumerate(has_t.items()):
            for i, b in enumerate(buckets):
                s = r["sec"][r["T"] == b][1:] if np.sum(r["T"] == b) > 1 else r["sec"][r["T"] == b]   # drop compile step
                if not len(s):
                    continue
                x = i + (j - (len(has_t) - 1) / 2) * w
                ax.bar(x, np.median(s), w * 0.9, color=col[name], label=name if i == 0 else None)
                ax.text(x, np.median(s), f"{np.median(s):.1f}s\nn={len(s)}", ha="center", va="bottom", color=INK, fontsize=8)
        ax.set_xticks(range(len(buckets)), [f"{b // 1024}K tokens" for b in buckets])
        ax.set_ylabel("median seconds per step")
        ax.set_title("Step time by sequence bucket (TPU v5e-8)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        p = out / "step_time.png"
        fig.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def plot_dpo(metrics, out_dir):
    """DPO runs (build_tpu_notebook --mode dpo): METRICS with dpo_dpo / dpo_r_c / dpo_r_r / dpo_z per step and `val`
    per epoch. Writes dpo.png (loss | implicit rewards of chosen vs rejected | preference accuracy); returns the paths."""
    _style()
    dpo, rc, rr, z = (np.asarray(metrics.get(k, []), float) for k in ("dpo_dpo", "dpo_r_c", "dpo_r_r", "dpo_z"))
    if not len(dpo):
        return []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps, w = np.arange(len(dpo)), max(5, len(dpo) // 15)
    chosen, rejected = RUN_COLORS[0], RUN_COLORS[1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    ax.plot(steps, dpo, color=chosen, lw=0.6, alpha=0.3)
    ax.plot(steps, rolling(dpo, w), color=chosen, lw=2)
    ax.axhline(np.log(2), color=INK2, lw=1, ls="--")
    ax.text(0, np.log(2), " start (ln 2)", va="bottom", color=INK2, fontsize=8.5)
    ax.set_ylim(0, max(1.0, np.nanpercentile(dpo, 98) * 1.15))
    ax.set_xlabel("training step (one pair each)")
    ax.set_ylabel("DPO loss")
    ax.set_title("DPO loss")
    ax = axes[1]
    for v, c, name in ((rc, chosen, "solved run (chosen)"), (rr, rejected, "failed run (rejected)")):
        rm = rolling(v, w)
        ax.plot(steps, rm, color=c, lw=2)
        last = rm[~np.isnan(rm)][-1] if np.any(~np.isnan(rm)) else v[-1]
        ax.text(steps[-1], last, f"  {name}", va="center", color=INK, fontsize=8.5)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.set_xlim(0, len(dpo) * 1.45)
    ax.set_xlabel("training step")
    ax.set_ylabel("beta x log-ratio to the reference")
    ax.set_title("Implicit rewards")
    ax = axes[2]
    ax.plot(steps, rolling((z > 0).astype(float), w), color=chosen, lw=2, label=f"training pairs (mean of {w})")
    val = metrics.get("val") or []
    if val:
        xs = [v.get("step", (i + 1) * len(dpo) // len(val)) for i, v in enumerate(val)]
        ax.plot(xs, [v["acc"] for v in val], "o", ms=7, color=rejected, label=f"held-out repos ({val[0]['n']} pairs)")
        for x, v in zip(xs, val):
            ax.text(x, v["acc"], f"  {v['acc']:.2f}", va="center", color=INK, fontsize=8.5)
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.set_xlim(0, len(dpo) * 1.08)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("training step")
    ax.set_ylabel("share of pairs preferring the solved run")
    ax.set_title("Preference accuracy")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    p = out / "dpo.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return [p]


def plot_dpo_eval(metrics, out_dir):
    """build_tpu_notebook --mode dpo-eval: per adapter, the share of unseen-task pairs where it prefers the solved run
    more than the reference does (left) and the mean margin (right). Writes dpo_eval.png; returns the paths."""
    _style()
    val = metrics.get("val") or []
    if not val:
        return []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = [v["tag"] for v in val]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(names) + 2.2))
    for ax, key, title, ref in ((axes[0], "acc", "Prefers the solved run (share of pairs)", 0.5),
                                (axes[1], "margin", "Mean preference margin (beta x log-ratio)", 0.0)):
        vals = [v[key] for v in val]
        ax.barh(range(len(names)), vals, color=RUN_COLORS[0], height=0.6)
        for i, x in enumerate(vals):
            ax.text(x, i, f" {x:.2f}" if key == "acc" else f" {x:+.3f}", va="center", color=INK, fontsize=9)
        ax.axvline(ref, color=INK2, lw=1, ls="--")
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, 1.1)
    axes[0].text(0.5, len(names) - 0.3, " no change", color=INK2, fontsize=8, va="top")
    fig.suptitle(f"Generalization: {val[0]['n']} solved-vs-failed pairs from tasks the adapters never trained on",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    p = out / "dpo_eval.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return [p]


def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else "research/figs/train"
    base = float(args[args.index("--base-nll") + 1]) if "--base-nll" in args else None
    if "--dpo" in args:   # a DPO run's tpu_metrics.json
        for p in plot_dpo(json.loads(Path(args[args.index("--dpo") + 1]).read_text()), out):
            print("wrote", p)
        return
    runs = {}
    for a in args:
        if "=" in a and not a.startswith("--"):
            name, path = a.split("=", 1)
            runs[name] = read_log(path)
            print(f"{name}: {len(runs[name]['loss'])} steps from {path}")
    for p in plot_train(runs, out, base):
        print("wrote", p)


if __name__ == "__main__":
    main()
