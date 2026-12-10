import json, csv, sys, numpy as np
sys.path.insert(0, sys.argv[1]); from style import *
from matplotlib.patches import Patch
M, OUT = sys.argv[2], sys.argv[3]
runs = {(b, d): json.load(open(f"{M}/{b}_{d}/summary.json")) for b in ("track_run_1", "e2_run2") for d in ("classical", "enet")}
DET = {"classical": ("Classical (CV)", ORANGE), "enet": ("ENet v3 night", BLUE)}
BAG = {"track_run_1": "Old track\n(track_run_1, 84 s)", "e2_run2": "New track\n(e2_run2, 170 s)"}
panels = [("Lane path available (% of frames)", lambda S: S["perception"]["path_availability_pct"], 100, "{:.0f}%"),
          ("Longest lane-loss gap (m driven)", lambda S: S["perception"]["lane_gaps"]["longest_m"], 11, "{:.1f}"),
          ("Path jump frame-to-frame, p95 (m)", lambda S: S["perception"]["path_jump_at_5m_m"]["p95"], 0.75, "{:.2f}")]
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
x = np.arange(2); w = 0.36
for ax, (title, f, ymax, fmt) in zip(axs, panels):
    ax.set_ylim(0, ymax)
    for i, d in enumerate(("classical", "enet")):
        bars(ax, x + (i - 0.5) * w, [f(runs[(b, d)]) for b in BAG], DET[d][1], w, fmt=fmt)
    ax.set_xticks(x, list(BAG.values()), fontsize=9); ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=11)
axs[1].axhline(5.0, color=CRIT, lw=1, ls="--"); axs[1].text(-0.45, 5.15, "controller coast limit (5 m)", color=CRIT, fontsize=8, ha="left")
axs[2].axhline(0.4, color=INK2, lw=1, ls=":")
fig.legend(handles=[Patch(color=c, label=n) for n, c in DET.values()], loc="upper right", ncol=2, fontsize=9)
fig.suptitle("Lane perception on recorded drives (detector replayed on every camera frame)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.text(0.01, 0.01, "Manual drives, no controller in the loop. e2_run2 lap 1 was in ENet's training set; lap 2 and track_run_1 "
         "are unseen by v3 on this track. Both detectors feed the same lane tracker.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig(f"{OUT}/perception_bags.png"); plt.close(fig)

# ---- e2_run2 timeline: speed + where each detector had no lane path
def tl(b, d):
    rows = list(csv.DictReader(open(f"{M}/{b}_{d}/timeline.csv")))
    t = np.array([float(r["t"]) for r in rows]); lost = np.array([float(r["lane_lost"] or 0) for r in rows])
    sp = np.array([float(r["speed"]) if r["speed"] else np.nan for r in rows]); return t, sp, lost
fig, (a0, a1) = plt.subplots(2, 1, figsize=(12, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
t, sp, _ = tl("e2_run2", "classical")
a0.plot(t, sp, color=INK2, lw=1.5); a0.set_ylabel("Speed (m/s)")
ev = [(25, "cone loop"), (49, "stop sign"), (60, "circle + sun glare"), (90, "pedestrians"), (115, "cone loop"),
      (133, "stop sign"), (147, "circle + glare")]
for te, lab in ev:
    a0.axvline(te, color=GRID, lw=1, zorder=0); a0.text(te + 0.8, a0.get_ylim()[1] * 0.92 if False else 7.3, lab, fontsize=8, color=INK2, rotation=0)
a0.set_ylim(0, 8.2)
for i, d in enumerate(("classical", "enet")):
    t, _, lost = tl("e2_run2", d)
    y = 1 - i
    a1.fill_between(t, y - 0.35, y + 0.35, where=lost < 0.5, color=DET[d][1], step="mid", linewidth=0)
    a1.fill_between(t, y - 0.35, y + 0.35, where=lost > 0.5, color=CRIT, step="mid", linewidth=0)
a1.set_yticks([1, 0], [DET["classical"][0], DET["enet"][0]]); a1.grid(False); a1.set_ylim(-0.6, 1.6)
a1.set_xlabel("Time in bag (s)")
a1.legend(handles=[Patch(color=CRIT, label="no lane path")], loc="upper right", bbox_to_anchor=(1, 1.45), fontsize=8)
a0.set_title("e2_run2, two manual laps: where the lane path drops out")
fig.tight_layout(); fig.savefig(f"{OUT}/e2_run2_timeline.png"); plt.close(fig)
