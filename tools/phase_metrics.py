"""Where does each agent spend its budget? Per-run phase timing from eval traces, summarised per arm.

Phases (from the tool-call `elapsed_s` stamps in each trace):
  find      start -> first call that names a file the reference fix changes
  to_edit   that point -> first APPLIED edit (edit-lines, edit_file, write_file)
  after     first edit -> end of run: the budget left for checking and fixing
Also per run: calls at the first edit, checks (pytest / python / py_compile) and further edits after it, locator
helper calls, completion tokens. Per arm: solved, paired wins/losses vs the first arm, medians, and a stacked-bar figure.

Usage: python tools/phase_metrics.py OUT_DIR [OUT_DIR ...] --tasks data/tasks.jsonl [more tasks.jsonl] --out research/figs/x
  OUT_DIR = a downloaded eval notebook output (rows.jsonl + results_<arm>_w<k>/traces/). Synthetic task files live in
  OUT_DIR/synth_data/tasks.jsonl and are picked up automatically.
"""
import argparse
import collections
import glob
import json
import re
import statistics as st
from math import comb
from pathlib import Path

CHECK = re.compile(r"\b(pytest|py_compile|python3? (-c|/tmp|-m))")


def gold_files(tasks_files):
    out = {}
    for f in tasks_files:
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)
            files = {m for m in re.findall(r"^\+\+\+ b/(\S+)", t.get("patch", ""), re.M)}
            out[t["instance_id"]] = {p for p in files if "test" not in p.split("/")[-1]} or files
    return out


def applied_edit(tc, obs):
    name = tc["function_name"]
    if name in ("edit_file", "write_file"):
        return '"error"' not in obs[:120].lower()
    if name == "run_skill_script":
        a = json.dumps(tc.get("arguments", {}))
        return "edit" in a and "NOT APPLIED" not in obs[:300]
    return False


def run_phases(trace_path, gold):
    d = json.load(open(trace_path, encoding="utf-8"))
    t_find = t_edit = None
    k = k_edit = 0
    t_end = 0.0
    checks = edits_after = loc = 0
    for s in d["steps"]:
        obs = json.dumps((s.get("observation") or {}).get("content", ""))
        for tc in s.get("tool_calls") or []:
            k += 1
            t = (tc.get("extra") or {}).get("elapsed_s")
            t_end = max(t_end, t or 0)
            args = json.dumps(tc.get("arguments", {}))
            if tc["function_name"] == "locator":
                loc += 1
            if t_find is None and gold and any(g in args or g in obs[:4000] for g in gold):
                t_find = t
            if applied_edit(tc, obs):
                if t_edit is None:
                    t_edit, k_edit = t, k
                else:
                    edits_after += 1
            elif t_edit is not None and tc["function_name"] == "run_command" and CHECK.search(args):
                checks += 1
    fm = d.get("final_metrics") or {}
    return dict(t_find=t_find, t_edit=t_edit, k_edit=k_edit or None, t_end=t_end, calls=k, checks_after=checks,
                edits_after=edits_after, locator_calls=loc, completion_tokens=fm.get("total_completion_tokens"))


def sign_p(w, l):
    n, kk = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(kk + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tasks", nargs="*", default=["data/tasks.jsonl"])
    ap.add_argument("--out", default="")
    ap.add_argument("--control", default="v11", help="arm compared against (listed first)")
    a = ap.parse_args()
    task_files = list(a.tasks) + [str(p) for d in a.dirs for p in Path(d).glob("synth_data/tasks.jsonl")]
    gold = gold_files(task_files)
    runs = []
    for d in map(Path, a.dirs):
        rows = {(r["id"], r["arm"]): r for r in map(json.loads, open(d / "rows.jsonl"))}
        for p in glob.glob(str(d / "results_*_w*" / "traces" / "trace_*.json")):
            arm = Path(p).parts[-3].split("_w")[0].removeprefix("results_")
            tid = Path(p).stem.removeprefix("trace_")
            r = rows.get((tid, arm))
            if r is None:
                continue
            runs.append(dict(id=tid, arm=arm, resolved=bool(r.get("resolved")), patch=r.get("patch_chars", 0) > 0,
                             **run_phases(p, gold.get(tid, set()))))
    arms = sorted(dict.fromkeys(r["arm"] for r in runs), key=lambda x: (x != a.control, x))
    by = collections.defaultdict(dict)
    for r in runs:
        by[r["id"]][r["arm"]] = r
    full = [t for t in by.values() if all(x in t for x in arms)]
    med = lambda xs: round(st.median(xs)) if xs else None
    print(f"{len(full)} tasks with every arm ({len(runs)} runs)\n")
    summary = {}
    for arm in arms:
        rs = [t[arm] for t in full]
        ed = [r for r in rs if r["t_edit"] is not None]
        fi = [r for r in rs if r["t_find"] is not None]
        s = dict(solved=sum(r["resolved"] for r in rs), patch=sum(r["patch"] for r in rs), n=len(rs),
                 t_find=med([r["t_find"] for r in fi]), t_edit=med([r["t_edit"] for r in ed]),
                 t_end=med([r["t_end"] for r in rs]), k_edit=med([r["k_edit"] for r in ed]),
                 never_edit=len(rs) - len(ed), checks_after=round(st.mean(r["checks_after"] for r in ed), 2) if ed else None,
                 edits_after=round(st.mean(r["edits_after"] for r in ed), 2) if ed else None,
                 locator=round(st.mean(r["locator_calls"] for r in rs), 2),
                 tokens=med([r["completion_tokens"] for r in rs if r["completion_tokens"]]))
        if arm != arms[0]:
            w = sum(t[arm]["resolved"] and not t[arms[0]]["resolved"] for t in full)
            l = sum(t[arms[0]]["resolved"] and not t[arm]["resolved"] for t in full)
            s["vs_first"] = f"+{w}/-{l} (p {sign_p(w, l):.2f})"
        summary[arm] = s
        left = (s["t_end"] - s["t_edit"]) if s["t_edit"] is not None else None
        print(f"{arm:6s} solved {s['solved']}/{s['n']} {s.get('vs_first', '')} | patch {s['patch']} | never edited {s['never_edit']} "
              f"| find {s['t_find']}s -> first edit {s['t_edit']}s (call {s['k_edit']}) -> end {s['t_end']}s, left {left}s "
              f"| after edit: checks {s['checks_after']}, re-edits {s['edits_after']} | locator {s['locator']} | tokens {s['tokens']}")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "phase_summary.json").write_text(json.dumps(summary, indent=1))
        (out / "phase_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
        plot(summary, out / "phases.png")
        print("wrote", out)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]   # dataviz categorical slots 1-3, one per phase
    arms = [a for a in summary if summary[a]["t_edit"] is not None]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(arms) + 1.8), facecolor=surface)
    ax.set_facecolor(surface)
    for i, arm in enumerate(arms):
        s = summary[arm]
        find = s["t_find"] or 0
        parts = [("find the file", find), ("read + think until the first edit", max(0, s["t_edit"] - find)),
                 ("edit + check (budget left)", max(0, s["t_end"] - s["t_edit"]))]
        x = 0
        for (label, w), c in zip(parts, colors):
            ax.barh(i, w, left=x, color=c, height=0.6, label=label if i == 0 else None)
            if w > 25:
                ax.text(x + w / 2, i, f"{w:.0f}s", ha="center", va="center", color="white", fontsize=8)
            x += w
        ax.text(x + 4, i, f"{s['solved']}/{s['n']} solved", va="center", color=muted, fontsize=8)
    ax.set_yticks(range(len(arms)), arms, color=ink)
    ax.invert_yaxis()
    ax.set_xlabel("seconds per run (medians)", color=muted)
    ax.set_title("Where the budget goes, per agent", loc="left", color=ink, fontsize=11, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.28), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
