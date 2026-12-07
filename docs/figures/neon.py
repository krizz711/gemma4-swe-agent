"""Drawing style of our figures: black background, thin glowing lines, only graphs (the text goes into the comment, not into the picture).

BLUE = correct / after the fix, PINK = wrong / before. The pair passed the dataviz palette check in dark mode (contrast and colour blindness).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BACK, BLUE, PINK = "#05070f", "#1e9bff", "#ff2fa8"
NUMBER, GRID, EDGE = "#7f8db0", "#121a2e", "#24304f"
NEON = LinearSegmentedColormap.from_list("neon", [BACK, "#0b2350", "#1463c4", BLUE, "#8fd4ff", "#ffffff"])
NEON_PINK = LinearSegmentedColormap.from_list("neon_pink", [BACK, "#3a0b34", "#a01a78", PINK, "#ff9fd6", "#ffffff"])
GLOW, GLOW_PINK = (LinearSegmentedColormap.from_list("glow", [(0, BACK), (0.5, BACK), (0.75, c), (0.92, light), (1, "#ffffff")]) for c, light in ((BLUE, "#8fd4ff"), (PINK, "#ff9fd6")))  # black up to the middle
HEAT = LinearSegmentedColormap.from_list("heat", [BACK, "#0b2350", BLUE, "#b04dff", PINK, "#ffe3f4"])

plt.rcParams.update({
    "figure.facecolor": BACK, "savefig.facecolor": BACK, "axes.facecolor": BACK, "font.family": ["Bahnschrift", "Segoe UI", "DejaVu Sans"], "font.size": 8,
    "text.color": NUMBER, "axes.labelcolor": NUMBER, "xtick.color": NUMBER, "ytick.color": NUMBER, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8.5,
    "axes.edgecolor": EDGE, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
})


def line(ax, x, y, color, width=1.2, zorder=3, **kwargs):  # noqa: ANN001, ANN003, ANN201
    """A thin line with a glow around it and a bright core."""
    for extra, alpha in ((10, 0.035), (6, 0.06), (3.2, 0.11), (1.4, 0.22)):
        ax.plot(x, y, color=color, lw=width + extra, alpha=alpha, solid_capstyle="round", solid_joinstyle="round", zorder=zorder, **kwargs)
    ax.plot(x, y, color=color, lw=width, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 0.1, **kwargs)
    ax.plot(x, y, color="white", lw=width * 0.35, alpha=0.65, solid_capstyle="round", zorder=zorder + 0.2, **kwargs)


def dots(ax, x, y, color, size=4.0, alpha=0.9, zorder=3, glow=1.0):  # noqa: ANN001, ANN201
    """Small glowing dots."""
    for factor, a in ((14, 0.02), (6, 0.05), (2.6, 0.12)):
        ax.scatter(x, y, s=size * factor, color=color, alpha=a * glow, lw=0, zorder=zorder)
    ax.scatter(x, y, s=size, color=color, alpha=alpha, lw=0, zorder=zorder + 0.1)
    ax.scatter(x, y, s=size * 0.22, color="white", alpha=alpha * 0.75, lw=0, zorder=zorder + 0.2)


def picture(ax, image, cmap=None, frame=None, **kwargs):  # noqa: ANN001, ANN003, ANN201
    """An image without axes, with a thin glowing frame in the colour of its side of the comparison."""
    ax.imshow(image, cmap=cmap, interpolation=kwargs.pop("interpolation", "nearest"), **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(frame is not None)
        if frame:
            spine.set_color(frame)
            spine.set_linewidth(1.0)


def letter(ax, text, x=0.0, y=1.0, dx=-2, dy=5):  # noqa: ANN001, ANN201
    ax.annotate(f"({text})", (x, y), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points", color="#aab6d6", fontsize=9, ha="left", va="bottom")


def legend(fig, entries, x=0.5, y=0.985, rings=(), **kwargs):  # noqa: ANN001, ANN003, ANN201
    """A tiny legend: entries are (colour, word). The entries whose numbers are in `rings` get an empty ring instead of a dot."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, lw=0, marker="o", markersize=4.2, markeredgewidth=0.7 if i in rings else 0, markerfacecolor="none" if i in rings else c) for i, (c, _) in enumerate(entries)]
    box = fig.legend(handles, [w for _, w in entries], loc="upper center", bbox_to_anchor=(x, y), ncol=len(entries), frameon=False, fontsize=9, handletextpad=0.25, columnspacing=1.8, **kwargs)
    for t in box.get_texts():
        t.set_color("#c9d3ee")
    return box


def save(fig, path: Path, dpi: int = 240) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print("saved", path)
