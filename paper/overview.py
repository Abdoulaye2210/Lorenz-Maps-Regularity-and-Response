"""Draws paper/overview.png, the picture at the head of the README, from adapted_mesh/data/model.npz and hist.npz.

    python3 paper/overview.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
BLUE, BRICK, DASH = "#56B4E9", "#EC7063", (0, (5, 2.6))
INK, DARK = "#3A3F44", "#667077"                        # letters; reference lines and marks
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "axes.linewidth": 0.7, "axes.edgecolor": "#8A9095", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#8A9095", "ytick.color": "#8A9095", "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.color": "#E9ECEE", "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.solid_capstyle": "round", "legend.frameon": False})


def panel(fig, left, bottom, width, height):
    """Axes at a place given in inches."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def legend(fig, handles, y, **options):
    """Legend below the axes; y is its upper side in inches."""
    w, h = fig.get_size_inches()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.515, y / h), ncols=len(handles), borderaxespad=0, borderpad=0.5, **options)


def name(ax, text, at, curve, near, color):
    """Text at the point `at`, with an arrow to the point of the curve closest to `near`."""
    p = np.column_stack(curve); i = np.hypot(*(ax.transData.transform(p) - ax.transData.transform(near)).T).argmin()
    ax.annotate(text, p[i], xytext=at, color=INK, ha="center", va="center", fontsize=11.5, linespacing=1.15, zorder=20, bbox=dict(fc="white", ec="none", pad=2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.62,head_width=0.22", mutation_scale=13, lw=1.0, color=color, shrinkA=0, shrinkB=1.5))


with np.load(ROOT / "adapted_mesh" / "data" / "model.npz") as z:
    s, f, x, h = z["s"], z["f"], np.r_[-1, z["x"], 1], np.r_[0, z["h"], 0]
with np.load(ROOT / "adapted_mesh" / "data" / "hist.npz") as z:
    middle, density = z["c"], z["H"]

fig = plt.figure(figsize=(7.0, 4.35))
a, b = panel(fig, 0.72, 1.15, 2.75, 2.85), panel(fig, 4.1, 1.15, 2.75, 2.85)
a.plot([-1, 1], [-1, 1], color=DARK, lw=1.1, ls=DASH)
for q in (1, -1):
    a.plot(q * s, q * f, color=BLUE, lw=2.6)
a.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="$s$", xticks=[-1, -0.5, 0, 0.5, 1], yticks=[-1, -0.5, 0, 0.5, 1])
a.set_ylabel("$f_L(s)$", labelpad=-3)
a.set_title("(a) the map", loc="left")
name(a, "infinite slope\nat $s=0$", (0.52, -0.72), (np.full(40, 0.004), np.linspace(-0.95, -0.6, 40)), (0, -0.78), BLUE)
name(a, "map $f_L$", (-0.62, 0.42), (-s, -f), (-0.3, -0.1), BLUE)
edges = np.r_[middle - 0.02, middle[-1] + 0.02]
b.stairs(density, edges, fill=True, color="#D6ECF8")
b.stairs(density, edges, color="#8EC7E8", lw=0.9)
b.plot(x, h, color=BRICK, lw=2.6)
b.set(xlim=(-1, 1), ylim=(0, 1.4), xlabel="$s$", ylabel="$h(s)$", xticks=[-1, -0.5, 0, 0.5, 1])
b.set_title("(b) the invariant density", loc="left")
name(b, "density $h$", (0.66, 1.18), (x, h), (0.3, 0.88), BRICK)
b.text(0, 0.28, "$4\\cdot10^6$ crossings\nof the flow", ha="center", va="center", fontsize=11.5, color="#5C97CF")
line = lambda color, label, width=2.6, style="-": Line2D([], [], color=color, lw=width, ls=style, label=label)
legend(fig, [line(BLUE, "map $f_L$"), line(DARK, "diagonal", 1.1, DASH), line(BRICK, "density $h$"), Patch(fc="#D6ECF8", ec="#8EC7E8", lw=0.9, label="histogram of the flow")], 0.5, columnspacing=1.6)
fig.savefig(ROOT / "paper" / "overview.png", dpi=240)
