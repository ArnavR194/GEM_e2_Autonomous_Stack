import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # ENet v3 / classical / ENet v2 (fixed per entity)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, CRIT = "#0aac23", "#dc3c3d"
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 11, "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "legend.frameon": False, "lines.linewidth": 2.0, "figure.facecolor": "white",
})
def bars(ax, xs, hs, color, width, labels=True, fmt="{:.2f}"):
    b = ax.bar(xs, hs, width, color=color, edgecolor="white", linewidth=2)
    if labels:
        for x, h in zip(xs, hs):
            ax.text(x, h + 0.01 * ax.get_ylim()[1], fmt.format(h), ha="center", va="bottom", fontsize=9, color=INK)
    return b
