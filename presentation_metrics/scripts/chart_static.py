import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); from style import *
OUT = sys.argv[2]
# ---- night IoU (eval_night.py on held-out e2 lap 2, 239 frames, rendered conditions)
conds = ["Day", "Dusk", "Night +\nheadlights", "Very dark"]
iou = {"Classical (CV)": ([0.619, 0.044, 0.045, 0.029], ORANGE),
       "ENet v2": ([0.622, 0.620, 0.141, 0.000], AQUA),
       "ENet v3 night (ours)": ([0.635, 0.634, 0.603, 0.446], BLUE)}
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.set_ylim(0, 0.75); w = 0.26; x = np.arange(len(conds))
for i, (name, (vals, c)) in enumerate(iou.items()):
    bars(ax, x + (i - 1) * w, vals, c, w)
ax.set_xticks(x, conds); ax.set_ylabel("Lane pixel IoU (higher is better)")
ax.grid(axis="x", visible=False)
ax.set_title("Lane segmentation under low light: night-augmented ENet holds up")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=n) for n, (_, c) in iou.items()], loc="upper right", ncol=3, fontsize=9)
fig.text(0.01, 0.01, "Held-out e2 lap 2 (239 frames), scored inside the BEV region.\nDusk / night / dark are rendered from real day frames with a separate renderer (not the training augmentation).", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/night_iou.png"); plt.close(fig)

# ---- two pedestrians crossing from opposite sides at once (Monte Carlo, production config)
R = json.load(open(sys.argv[3]))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
lab = [("At stop sign\n%.1f m ahead" % r["gap"]) if r["where"] == "sign" else ("Cruising, crossing\n%.0f m ahead" % r["gap"]) for r in R]
y = np.arange(len(R))[::-1]
ok = [r["ok"] for r in R]; early = [r["early"] for r in R]
a1.barh(y, [50] * len(R), color=GRID, height=0.6)
a1.barh(y, ok, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
for yi, o, e in zip(y, ok, early):
    a1.text(o + 0.5 if o < 50 else 49, yi, f"{o}/50", va="center", ha="right" if o == 50 else "left",
            color="white" if o == 50 else INK, fontsize=9, fontweight="bold")
a1.set_yticks(y, lab, fontsize=8.5); a1.set_xlim(0, 50); a1.grid(axis="y", visible=False)
a1.set_xlabel("Trials: stopped, waited for both, resumed")
a1.set_title("Resumed after both crossed")
for i, r in enumerate(R):
    w = np.array(r["waits"])
    a2.scatter(w, np.full(len(w), y[i]) + np.random.default_rng(i).uniform(-0.18, 0.18, len(w)),
               s=14, color=BLUE, alpha=0.55, edgecolor="none")
    a2.plot([np.median(w)] * 2, [y[i] - 0.3, y[i] + 0.3], color=INK, lw=2)
a2.axvline(0, color=CRIT, lw=1.5); a2.text(0.05, y[0] + 0.45, "both pedestrians clear", color=CRIT, fontsize=8)
a2.set_yticks(y, [""] * len(R)); a2.set_xlabel("Seconds after both pedestrians clear")
a2.set_title("Wait before resuming: never early (0 of %d)" % sum(ok)); a2.grid(axis="y", visible=False); a2.set_xlim(-0.5, 5)
fig.suptitle("Two pedestrians crossing from opposite sides at the same time (simulated, 50 random trials each)",
             x=0.01, ha="left", fontsize=11, color=INK2)
fig.text(0.01, 0.01, "Production stop-logic config, 1.3 m corridor, walk speeds 0.8-1.6 m/s, up to 30% dropped detections. "
         "The 5 misses at 0.5 m: car still waiting (pedestrian too close to the bumper to see leave).", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig(f"{OUT}/pedestrians_two_crossing.png"); plt.close(fig)
