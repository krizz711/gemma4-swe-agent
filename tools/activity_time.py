"""Where does a run's wall time go, by activity? From calls.jsonl.gz (every model call, with start time and duration).

Each model call yields one action. Its MODEL time (thinking + writing the call) is the call's `dur`; its EXEC time
(running the command) is the gap until the next model call of the same run. Actions are grouped into
search / read / repro / test / edit / check / submit / other / text (a turn with no tool call). Per arm: seconds per
run in each activity, split model vs exec, before vs after the first applied edit, and solved vs unsolved runs.

Usage: python tools/activity_time.py RUN_DIR [RUN_DIR ...] --out research/figs/x
  RUN_DIR holds rows.jsonl + calls.jsonl.gz with run_id (the eval notebooks from 24 Oct on; archived copies too).
"""
import argparse
import collections
import gzip
import json
import re
import statistics as st
from pathlib import Path

ORDER = ["search", "read", "repro", "test", "edit", "check", "submit", "other", "text"]


def activity(resp):
    calls = (resp or {}).get("tool_calls") or []
    if not calls:
        return "text"
    fn = calls[0]["function"]
    name, args = fn.get("name"), fn.get("arguments") or ""
    if name in ("run_skill_script", "edit_file", "write_file"):
        return "edit"
    if name in ("submit_patch", "get_status"):
        return "submit"
    if name != "run_command":
        return "other"
    if re.search(r"pytest|unittest", args):
        return "test"
    if re.search(r"cat > /tmp|python3? /tmp|python3? -c|timeout \d+ python", args):
        return "repro"
    if re.search(r"py_compile|git diff|git status", args):
        return "check"
    if re.search(r"git grep|\bgrep\b|\brg\b|\bfind\b|git ls-files", args):
        return "search"
    if re.search(r"nl -ba|sed -n|\bcat\b|\bhead\b|\btail\b|\bls\b", args):
        return "read"
    return "other"


def runs_from(d):
    rows = {r["run_id"]: r for r in map(json.loads, open(Path(d) / "rows.jsonl", encoding="utf-8")) if r.get("run_id")}
    calls = collections.defaultdict(list)
    with gzip.open(Path(d) / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c.get("run_id") in rows and c.get("ok"):
                calls[c["run_id"]].append((float(c["t_start"]), float(c["dur"]), activity(c.get("response"))))
    out = []
    for rid, cs in calls.items():
        cs.sort()
        r = rows[rid]
        acts = []
        for k, (t, dur, act) in enumerate(cs):
            nxt = cs[k + 1][0] if k + 1 < len(cs) else t + dur
            acts.append((act, dur, max(0.0, nxt - (t + dur))))
        first_edit = next((k for k, a in enumerate(acts) if a[0] == "edit"), None)
        out.append(dict(arm=r["arm"], id=r["id"], resolved=bool(r.get("resolved")), acts=acts, first_edit=first_edit))
    return out


def table(runs, title):
    print(f"\n{title}: {len(runs)} runs, seconds per run (model + exec)")
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for r in runs:
        for a, m, e in r["acts"]:
            agg[a][0] += m
            agg[a][1] += e
            agg[a][2] += 1
    n = max(1, len(runs))
    tot = sum(m + e for m, e, _ in agg.values()) / n
    for a in ORDER:
        if a in agg:
            m, e, c = agg[a]
            print(f"  {a:7s} {(m + e) / n:6.1f} s  = model {m / n:5.1f} + exec {e / n:5.1f}   ({c / n:4.1f} calls, {100 * (m + e) / n / tot:4.1f}%)")
    print(f"  total   {tot:6.1f} s per run")
    return {a: (agg[a][0] / n, agg[a][1] / n, agg[a][2] / n) for a in agg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    runs = [r for d in a.dirs for r in runs_from(d)]
    arms = sorted({r["arm"] for r in runs}, key=lambda x: (x != "v11", x))
    summary = {}
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm]
        summary[arm] = table(rs, f"=== {arm} (solved {sum(r['resolved'] for r in rs)}/{len(rs)})")
    allr = runs
    pre = [dict(r, acts=r["acts"][:r["first_edit"]] if r["first_edit"] is not None else r["acts"]) for r in allr]
    post = [dict(r, acts=r["acts"][r["first_edit"]:]) for r in allr if r["first_edit"] is not None]
    table(pre, "ALL ARMS, before the first edit (whole run if it never edited)")
    table(post, "ALL ARMS, from the first edit on")
    table([r for r in allr if r["resolved"]], "ALL ARMS, solved runs")
    table([r for r in allr if not r["resolved"]], "ALL ARMS, unsolved runs")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "activity_summary.json").write_text(json.dumps(summary, indent=1))
        plot(summary, table([r for r in allr if r["resolved"]], "solved (for the figure)"),
             table([r for r in allr if not r["resolved"]], "unsolved (for the figure)"), out / "activity_time.png")
        print("wrote", out)


def plot(summary, solved, unsolved, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    # one hue per activity group: search/read (blue family), repro/test (orange), edit/check (green), rest grey
    colors = {"search": "#2a78d6", "read": "#7fb0ea", "repro": "#eb6834", "test": "#f3a37f", "edit": "#1baf7a",
              "check": "#7fd3b1", "submit": "#b9b7b1", "other": "#d6d4ce", "text": "#ebe9e4"}
    bars = [(arm, s) for arm, s in summary.items()] + [("solved runs", solved), ("unsolved runs", unsolved)]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(bars) + 2.0), facecolor=surface)
    ax.set_facecolor(surface)
    for i, (label, s) in enumerate(bars):
        x = 0
        for act in ORDER:
            if act not in s:
                continue
            w = s[act][0] + s[act][1]
            ax.barh(i, w, left=x, color=colors[act], height=0.62, label=act if i == 0 else None)
            if w >= 22:
                ax.text(x + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if act in ("search", "repro", "edit") else ink)
            x += w
        ax.text(x + 4, i, f"{x:.0f}s", va="center", fontsize=8, color=muted)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], color=ink)
    ax.invert_yaxis()
    ax.axhline(len(summary) - 0.5, color=muted, lw=0.6, ls=":")
    ax.set_xlabel("seconds per run (model thinking + command execution)", color=muted)
    ax.set_title("Where a run's time goes, by activity", loc="left", color=ink, fontsize=11, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
