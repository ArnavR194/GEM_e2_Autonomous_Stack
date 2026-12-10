"""turn-in lag (lap sim), stop-sign range and pedestrian classification (e2_run2 detector replay)"""
import json, pickle, sys, numpy as np
sys.path.insert(0, sys.argv[1]); from style import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUT = sys.argv[2]; sim = pickle.load(open(sys.argv[3], "rb")); rep = json.load(open(sys.argv[4]))
GRAY = "#9c9c9c"
# ---- turn-in lag + steering rate, MVP vs old controller
MVP, OLD = "MVP (night_lane_model)", "main (old controller)"
sc = [("nominal", "Nominal"), ("noisy2x", "2× camera noise"), ("latency0.25", "0.25 s latency"), ("bias+0.15m", "Camera off-centre")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(sc)); w = 0.36
for ax, key, title, ymax, fmt in [(a1, "turn_lag_m", "Turn-in lag at curve entry (m, lower = earlier)", 1.3, "{:.2f}"),
                                  (a2, "steer_rate", "Mean steering-wheel rate (°/s, lower = smoother)", 170, "{:.0f}")]:
    ax.set_ylim(0, ymax)
    for i, (v, c) in enumerate([(MVP, BLUE), (OLD, GRAY)]):
        bars(ax, x + (i - 0.5) * w, [np.nanmean([r[key] for r in sim[(v, k)]]) for k, _ in sc], c, w, fmt=fmt)
    ax.set_xticks(x, [l for _, l in sc], fontsize=9); ax.grid(axis="x", visible=False); ax.set_title(title, fontsize=11)
fig.legend(handles=[Patch(color=BLUE, label="MVP controller"), Patch(color=GRAY, label="Previous controller (main)")],
           loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=2, fontsize=9)
fig.suptitle("Curve entry (lap sim): MVP turns in earlier in 3 of 4 cases and steers more smoothly in all 4", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.text(0.01, 0.01, "Turn-in lag: distance past the start of a curve before the steering wheel reaches half the angle the curve "
         "needs, averaged over the 3 curves, 5 laps each.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.86)); fig.savefig(f"{OUT}/sim_turn_in.png"); plt.close(fig)

# ---- stop-sign range
recs = rep["recs"]; t0 = rep["frames"][0]
signs = [r for r in recs if r["kind"] == "stop_sign"]
enc = []
for r in signs:
    if not enc or r["t"] - enc[-1][-1]["t"] > 3: enc.append([])
    enc[-1].append(r)
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (e, c) in enumerate(zip(enc, (BLUE, ORANGE))):
    ts = np.array([r["t"] - e[0]["t"] for r in e]); f = np.array([np.nan if r["fwd"] is None else r["fwd"] for r in e])
    ax.plot(ts, f, color=c, lw=2, label=f"Pass {i + 1} ({e[0]['t'] - t0:.0f} s into the run)")
    nod = np.isnan(f)
    ax.scatter(ts[nod], np.full(nod.sum(), 10.8), marker="|", s=80, color=c)
    ax.text(ts[-1] + 0.15, f[~nod][-1], f"{f[~nod][-1]:.1f} m", va="center", fontsize=9)
ax.axhline(10.0, color=INK2, lw=1, ls=":")
ax.text(9.6, 10.15, "depth camera range limit (10 m)", fontsize=8, color=INK2, ha="right")
ax.text(1.6, 10.72, "ticks: sign box seen, too far for depth", fontsize=8, color=INK2)
ax.set_ylim(0, 11.6); ax.set_xlabel("Seconds since the sign was first detected"); ax.set_ylabel("Distance to sign (m)")
ax.set_title("Stop sign tracked from 10 m down to 2.4 m on both passes"); ax.legend(loc="lower left", fontsize=9)
conf = np.median([r["conf"] for r in signs])
fig.text(0.01, 0.01, f"YOLOv8n + BoT-SORT replayed on e2_run2 at 10 Hz; {len(signs)} detections, median confidence {conf:.2f}, "
         "distance from the ZED depth image.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/stop_sign_range.png"); plt.close(fig)

# ---- pedestrian classification, top-down in the car's frame (relative to the lane corridor)
P = [r for r in recs if r["kind"] == "person" and r["fwd"] is not None]
HW, NEAR = 1.3, 2.0     # production corridor half width and watch margin (geometry.classify_person)
for r in P:
    lo, hi = r["lo"] - (r["center"] or 0.0), r["hi"] - (r["center"] or 0.0)
    r["new_in"], r["near"] = (hi > -HW and lo < HW), (hi > -HW - NEAR and lo < HW + NEAR)
groups = {"Sign stand (filtered out)": ([r for r in P if r.get("veto")], GRAY, "x"),
          "Ignored: away from the lane": ([r for r in P if not r.get("veto") and not r.get("near")], "#00b894", "o"),
          "Tracked: near the lane": ([r for r in P if not r.get("veto") and r.get("near") and not r.get("new_in")], "#f2a600", "o"),
          "In path: car yields": ([r for r in P if not r.get("veto") and r.get("new_in")], CRIT, "o")}
fig, ax = plt.subplots(figsize=(8.5, 5.4))
ax.axvspan(-1.3, 1.3, color="#fbe3e3", zorder=0); ax.axvspan(-3.3, -1.3, color="#fdf4dc", zorder=0); ax.axvspan(1.3, 3.3, color="#fdf4dc", zorder=0)
for name, (rs, c, mk) in groups.items():
    lat = [r["left"] - (r["center"] or 0.0) for r in rs]
    ax.scatter(lat, [r["fwd"] for r in rs], s=22 if mk == "o" else 40, color=c, marker=mk, alpha=0.8,
               edgecolor="white" if mk == "o" else None, linewidth=0.5, label=f"{name} ({len(rs)})")
ax.scatter([0], [0], marker="^", s=160, color=INK); ax.text(0.3, 0.1, "car", fontsize=9)
ax.set_xlim(-9, 9); ax.set_ylim(-0.5, 20); ax.invert_xaxis()
ax.set_xlabel("Lateral offset from lane centre (m, + = left)"); ax.set_ylabel("Distance ahead (m)")
ax.set_title("Pedestrian detections on e2_run2: only people in the lane stop the car")
h, l = ax.get_legend_handles_labels()
h += [Patch(color="#fbe3e3", label="Path corridor (±1.3 m)"), Patch(color="#fdf4dc", label="Watch zone (+2 m each side)")]
ax.legend(handles=h, loc="lower left", fontsize=8.5, frameon=True, facecolor="white", edgecolor=GRID)
fig.text(0.01, 0.01, f"{len(P)} person detections with a position, {len({r['id'] for r in P})} tracks, 170 s run. "
         "Each dot is one detection; the corridor follows the detected lane.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/pedestrian_replay.png"); plt.close(fig)
