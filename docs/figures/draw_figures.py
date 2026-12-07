"""Draws the three README figures from the measured numbers below.

Every number comes from a paired local test or an audit in our lab notebook (dates given). Usage:
    python docs/figures/draw_figures.py
Style: docs/figures/neon.py (black background, thin glowing marks, no titles; the README captions carry the words).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import neon  # noqa: E402
from neon import BLUE, PINK, plt  # noqa: E402

OUT = Path(__file__).parent

# Figure 1: every change we tested, as (challenger - control) solved tasks over n paired tasks, same session.
# (row, kind, change in tasks, n tasks); kind: "repeat" = the same agent run twice, "agent" = prompt/tool/budget change,
# "adapter" = a trained LoRA adapter.
CHANGES = [
    ("repeat", -4, 27),     # v8 run twice on the same 27 tasks: 9 then 5 (12 Oct)
    ("repeat", -3, 25),     # v11 run twice on the same 25 tasks: 13 then 10 (24 Oct)
    ("agent", +3, 38),      # 1  v2: verify skill v2 vs v1 (8 Oct)
    ("agent", -1, 38),      # 2  v3: recovery + short-issue rules vs v2 (8 Oct)
    ("agent", +2, 38),      # 3  contract-first prompt vs Budget-Fit prompt (10 Oct)
    ("agent", -1, 38),      # 4  v6: contract-first + locate/verify skills vs contract-first (10 Oct)
    ("agent", +1, 27),      # 5  v7b: line-number edits only vs contract-first (10 Oct)
    ("agent", +3, 25),      # 6  v8: title-only experiment mode vs v7b, held-out exam (11 Oct)
    ("agent", +1, 27),      # 7  v8 vs v7b, discriminating tasks (11 Oct)
    ("agent", -3, 25),      # 8  v8 without kept thoughts vs v8, exam (12 Oct)
    ("agent", +1, 27),      # 9  same, discriminating tasks (12 Oct)
    ("agent", +1, 27),      # 10 v9: task memory file + edit rules vs v8 (13 Oct)
    ("agent", -1, 27),      # 11 v10: supervisor gate in tool outputs vs v8 (14 Oct)
    ("agent", -1, 25),      # 12 same, exam (14 Oct)
    ("agent", 0, 196),      # 13 v11: no verify skill vs v8, 98 tasks x 2 (17 Oct)
    ("agent", -4, 50),      # 14 locator sub-agent vs v11 (24 Oct)
    ("agent", -1, 50),      # 15 thinking budget 1024 vs 2048 (24 Oct)
    ("agent", -1, 50),      # 16 60-line reads vs 120 (24 Oct)
    ("agent", +1, 75),      # 17 one search after locating (24 Oct)
    ("agent", +3, 75),      # 18 reproduce first (24 Oct)
    ("agent", +4, 75),      # 19 thinking 1024 + 60-line reads (24 Oct)
    ("agent", -1, 101),     # 20 same change on 101 fresh tasks (24 Oct)
    ("agent", +4, 101),     # 21 rows 17 + 18 + 19 combined (24 Oct)
    ("agent", +3, 38),      # 22 v14: context skill + self-checking edits, medium tasks (29 Oct)
    ("agent", 0, 26),       # 23 v14 again, hard tasks (29 Oct)
    ("agent", -2, 44),      # 24 temperature 1.0 vs 0.2 (31 Oct)
    ("adapter", 0, 20),     # 25 self-RFT round 1 (11 Oct)
    ("adapter", -1, 25),    # 26 self-RFT round 2 (14 Oct)
    ("adapter", -7, 98),    # 27 A1: teacher-distilled (20 Oct)
    ("adapter", -1, 98),    # 28 A2: teacher-distilled + open traces (20 Oct)
    ("adapter", -3.75, 98), # 29 A3: whole teacher runs (22 Oct)
    ("adapter", -4, 76),    # 30 RFT1: fastest solved runs (28 Oct)
    ("adapter", -3, 76),    # 31 RFT2: fastest-understanding runs (28 Oct)
    ("adapter", -4, 76),    # 32 RFT3: two runs per task (28 Oct)
    ("adapter", -5, 76),    # 33 DPO1: solved vs failed runs of the same task (28 Oct)
]

# Figure 2: where the base agent's model time goes (76 runs on 38 medium tasks, 473 model-minutes, 28 Oct).
TIME = [  # (share %, waste?)
    (24.9, False),  # reading before the first edit
    (20.4, False),  # running scripts before the first edit
    (16.2, False),  # searching before the first edit
    (0.6, False),   # other, before the first edit
    (9.9, False),   # edits that applied
    (1.1, True),    # edits the tool refused
    (5.7, False),   # reading/searching after the edit
    (2.7, False),   # script/test checks after the edit
    (1.2, False),   # compile + git diff after the edit
    (0.2, False),   # other, after the edit
    (2.6, False),   # submit / status
    (12.4, True),   # replies with no tool call (mostly the harness's mid-run summaries)
    (2.2, True),    # tool calls whose arguments arrived broken
]

# Figure 3a: why hard tasks fail (1,689 failed runs on hard tasks, root-cause classifier, 30 Oct).
HARD_FAIL = [41, 24, 24, 12]  # saw the fix region, never edited | wrong file or function | right place, wrong fix | incomplete/broken
# Figure 3b: next call is an edit, at 83 recorded hesitation points x 3 samples (13 Oct).
NUDGE = [3.6, 12.0, 12.0]  # as recorded | generic "edit now" line in the tool output | line naming the most-read region


def figure_changes() -> None:
    rows = list(reversed(CHANGES))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    band = 12.0  # the smaller of the two repeat gaps, in percentage points
    ax.axvspan(-band, band, color="#0d1a33", zorder=0)
    ax.axvline(0, color="#2a3a60", lw=0.8, zorder=1)
    for yi, (kind, d, n) in zip(y, rows):
        pp = 100.0 * d / n
        color = {"repeat": "#c9d3ee", "agent": BLUE, "adapter": PINK}[kind]
        neon.line(ax, [0, pp], [yi, yi], color, width=0.8, zorder=2)
        if kind == "repeat":
            ax.scatter([pp], [yi], s=34, facecolors="none", edgecolors=color, linewidths=1.0, zorder=4)
        else:
            neon.dots(ax, [pp], [yi], color, size=14)
    labels = [str(len(CHANGES) - 2 - i) if rows[i][0] != "repeat" else "" for i in range(len(rows))]
    ax.set_yticks(y, labels)
    ax.set_xlim(-18, 18)
    ax.set_xticks(range(-15, 16, 5))
    ax.grid(axis="x")
    ax.set_ylim(-1, len(rows))
    neon.legend(fig, [("#c9d3ee", ""), (BLUE, ""), (PINK, "")], rings=(0,), y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    neon.save(fig, OUT / "fig1_every_change_vs_noise.png")


def figure_time() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 1.5))
    left = 0.0
    blues = ["#0b2350", "#1463c4", "#1e9bff", "#4fb3ff", "#8fd4ff"]
    k = 0
    for share, waste in TIME:
        color = PINK if waste else blues[k % len(blues)]
        k += 0 if waste else 1
        ax.barh([0], [share], left=left, height=0.55, color=color, edgecolor="#05070f", linewidth=1.2, alpha=0.95 if waste else 0.9)
        left += share
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_yticks([])
    for side in ("left",):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    neon.save(fig, OUT / "fig2_where_the_time_goes.png")


def figure_hesitation() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ys = np.arange(len(HARD_FAIL))[::-1]
    for yi, v, i in zip(ys, HARD_FAIL, range(len(HARD_FAIL))):
        color = PINK if i == 0 else BLUE
        neon.line(a, [0, v], [yi, yi], color, width=5.5)
    a.set_yticks(ys, [str(i + 1) for i in range(len(HARD_FAIL))])
    a.set_xlim(0, 50)
    a.set_xticks(range(0, 51, 10))
    a.grid(axis="x")
    neon.letter(a, "a")
    xs = np.arange(len(NUDGE))
    for xi, v in zip(xs, NUDGE):
        color = PINK if xi == 0 else BLUE
        neon.line(b, [xi, xi], [0, v], color, width=7.0)
    b.set_xticks(xs, [str(i + 1) for i in range(len(NUDGE))])
    b.set_xlim(-0.6, len(NUDGE) - 0.4)
    b.set_ylim(0, 15)
    b.set_yticks(range(0, 16, 5))
    b.grid(axis="y")
    neon.letter(b, "b")
    fig.tight_layout()
    neon.save(fig, OUT / "fig3_hesitation.png")


if __name__ == "__main__":
    assert abs(sum(s for s, _ in TIME) - 100.0) < 0.5, sum(s for s, _ in TIME)
    figure_changes()
    figure_time()
    figure_hesitation()
