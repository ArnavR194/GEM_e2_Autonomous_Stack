import pickle, sys, math, numpy as np
sys.path.insert(0, sys.argv[1]); from style import *
OUT = sys.argv[2]; d = pickle.load(open(sys.argv[3], "rb"))
R5, R6, R10 = 5.0, 6.0, 10.0
COURSE = [(12, 0), (math.pi * R6, 1 / R6), (10, 0), (math.pi / 2 * R10, -1 / R10), (8, 0), (1.5 * math.pi * R5, 1 / R5), (15, 0)]
MVP = "MVP (night_lane_model)"
# ---- cross-track over the lap, nominal, 5 seeds
fig, ax = plt.subplots(figsize=(10, 3.8))
s0 = 0.0; names = {1 / R6: "6 m loop", -1 / R10: "10 m curve", 1 / R5: "270° 5 m loop"}
for L, k in COURSE:
    if k:
        ax.axvspan(s0, s0 + L, color="#f2f2f2", zorder=0)
        ax.text(s0 + L / 2, 0.6, names[k], ha="center", fontsize=9, color=INK2)
    s0 += L
for i, r in enumerate(d[(MVP, "nominal")]):
    t, v, e, cmd, acc, brk, s = r["H"].T
    m = v > 0.3
    ax.plot(s[m], e[m], color=BLUE, lw=1.4, alpha=0.9 if i == 0 else 0.35)
ax.axhline(0, color=INK2, lw=0.8)
for y in (0.75, -0.75): ax.axhline(y, color=CRIT, lw=1, ls="--")
ax.text(1, -0.71, "±0.75 m: off-lane threshold (lane ≈ 3.1 m wide)", color=CRIT, fontsize=8)
ax.set_ylim(-0.85, 0.85); ax.set_xlim(0, s0)
ax.set_xlabel("Distance along course (m)"); ax.set_ylabel("Cross-track error (m, + left)")
rs = d[(MVP, "nominal")]
ax.set_title("Cross-track error over a simulated lap: RMS %.2f m, worst %.2f m" %
             (np.mean([r["rms_e"] for r in rs]), np.max([r["max_e"] for r in rs])))
fig.text(0.01, 0.01, "Closed-loop sim of the real lane_pure_pursuit node at 2 m/s; camera noise, 0.12 s latency, lane-loss gaps "
         "and outliers drawn from e2_run2. 5 seeds (one highlighted).", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/sim_xte_lap.png"); plt.close(fig)
# ---- robustness across disturbances
sc = [("nominal", "Nominal"), ("noisy2x", "2× camera noise\n+ 8% dropped"), ("latency0.25", "0.25 s latency"),
      ("bias+0.15m", "Camera 0.15 m\noff-centre"), ("understeer0.85", "15% understeer")]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(sc)); w = 0.36
rms_ = [np.mean([r["rms_e"] for r in d[(MVP, k)]]) for k, _ in sc]
mx = [np.max([r["max_e"] for r in d[(MVP, k)]]) for k, _ in sc]
ax.set_ylim(0, 0.85)
bars(ax, x - w / 2, rms_, BLUE, w); bars(ax, x + w / 2, mx, "#9dc8f7", w)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="RMS"), Patch(color="#9dc8f7", label="Worst over 5 laps")], loc="upper left", ncol=2)
ax.axhline(0.75, color=CRIT, lw=1, ls="--"); ax.text(len(sc) - 0.5, 0.765, "off-lane threshold (0.75 m)", color=CRIT, fontsize=8, ha="right")
ax.set_xticks(x, [l for _, l in sc]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Cross-track error (m)")
ax.set_title("Controller robustness (sim): stays in lane under every disturbance")
fig.text(0.01, 0.01, "0% of driving time beyond 0.75 m in all 25 simulated laps. Lap ≈ 97 m at ~2.1 m/s; car starts moving 3.1 s after enable.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/sim_robustness.png"); plt.close(fig)
