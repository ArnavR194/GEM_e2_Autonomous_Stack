"""
Run statistics for lane following, from a recorded bag. No ROS needed.

    # one run -> <out>/summary.md, summary.json, timeline.csv, plots/*.png
    python3 scripts/analyze_run.py analyze ../../ros_bags/run_3 --out results/run_3
    # an older bag without /lane/path: run lane detection on its images first (perception only)
    python3 scripts/analyze_run.py analyze ~/bags/e2_run2 --out results/e2_run2 --replay-detection classical
    # true cross-track error: GNSS of this run vs a hand-driven, centred reference lap
    python3 scripts/analyze_run.py analyze run_3 --out results/run_3 --reference ref_lap_bag
    #   ...using only s 12-95 of the reference bag (leave out driving onto / off the track)
    python3 scripts/analyze_run.py analyze run_3 --out results/run_3 --reference ref_lap_bag --reference-window 12-95
    # named time windows (s from bag start) reported separately
    python3 scripts/analyze_run.py analyze run_3 --out results/run_3 --sections "cone loop:20-32,straight:40-58"
    # several runs side by side -> <out>/compare.md, compare.csv, compare.png
    python3 scripts/analyze_run.py compare results/run_2 results/run_3 --out results/compare

Needs: pip install numpy scipy matplotlib mcap mcap-ros2-support (+ opencv, torch for replay).

What is measured (see README "Run statistics"):
  perception   path availability, tracker mode, lane width, path jumps, lane-loss gaps in metres,
               camera -> path latency, detector time
  perception_loss  time and distance with no fresh lane path during autonomous driving (total,
               share, episodes, longest)
  gnss         fix type and horizontal accuracy: whether the GNSS error below is lane-level
  lateral      cross-track and heading error from the camera (relative to the DETECTED lane),
               true cross-track error from GNSS when a reference lap is given, steering effort
               (angle, rate, travel per metre, wiggle, reversals), actuator lag, lateral accel
  longitudinal speed tracking error, startup time (LB+RB -> moving)
  system       autonomous distance and share, takeovers, lane-control states, stop-logic states
Control statistics use only autonomous time: PACMod enabled and no driver override.
"""
import argparse
import bisect
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gem_lane_control.pure_pursuit_core import steer2front  # noqa: E402

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"
WHEELBASE = 1.75
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2.0 on the car
RATE = 20.0                 # Hz, analysis timeline
MOVING = 0.3                # m/s: "driving"
FRESH = 0.3                 # s: a path older than this counts as lost (controller path_fresh_timeout)
STRAIGHT_K, CURVE_K = 1 / 30.0, 1 / 12.0   # |curvature| (1/m) for straight / curve sections

TOPICS = {
    "/pacmod/vehicle_speed_rpt": lambda m: m.vehicle_speed,
    "/pacmod/steering_cmd": lambda m: math.degrees(m.angular_position),
    "/pacmod/steering_rpt": lambda m: math.degrees(m.output),
    "/pacmod/accel_cmd": lambda m: m.command,
    "/pacmod/brake_cmd": lambda m: m.command,
    "/pacmod/brake_rpt": lambda m: m.output,
    "/pacmod/shift_rpt": lambda m: m.output,
    "/pacmod/enabled": lambda m: float(m.data),
    "/pacmod/global_rpt": lambda m: float(m.override_active),
    "/lane_control/state": lambda m: m.data,
    "/lane_control/phase": lambda m: m.data,
    "/lane_control/target_speed": lambda m: m.data,
    "/lane_control/cross_track": lambda m: m.data,
    "/lane_control/heading_error": lambda m: m.data,
    "/lane_control/curvature": lambda m: m.data,
    "/lane_control/steer_gain": lambda m: m.data,
    "/lane/status": lambda m: json.loads(m.data),
    "/behavior/status": lambda m: json.loads(m.data),
    # lat, lon, NavSatStatus (-1 none, 0 fix, 1 SBAS, 2 GBAS/RTK), horizontal 1-sigma (m, NaN unknown)
    "/navsatfix": lambda m: (m.latitude, m.longitude, m.status.status,
                             math.sqrt(m.position_covariance[0] + m.position_covariance[4])
                             if m.position_covariance_type > 0 else float("nan")),
}
GNSS_STATUS = {-1: "no_fix", 0: "fix", 1: "sbas", 2: "rtk_or_dgps"}
LANE_LEVEL_STD = 0.15       # m: GNSS 95th-pct horizontal sigma good enough for lane-level error
SHORT = {
    "/pacmod/vehicle_speed_rpt": "speed", "/pacmod/steering_cmd": "steer_cmd",
    "/pacmod/steering_rpt": "steer_rpt", "/pacmod/accel_cmd": "throttle",
    "/pacmod/brake_cmd": "brake_cmd", "/pacmod/brake_rpt": "brake_rpt", "/pacmod/shift_rpt": "gear",
    "/pacmod/enabled": "enabled", "/pacmod/global_rpt": "override",
    "/lane_control/state": "lc_state", "/lane_control/phase": "phase", "/lane_control/target_speed": "target_speed",
    "/lane_control/cross_track": "xte", "/lane_control/heading_error": "heading",
    "/lane_control/curvature": "curvature", "/lane_control/steer_gain": "steer_gain",
    "/lane/status": "lane_status", "/behavior/status": "behavior", "/navsatfix": "gnss",
}


# ---- reading a bag ----------------------------------------------------------------------------
def _mcap_files(bag):
    files = sorted(glob.glob(os.path.join(bag, "*.mcap"))) if os.path.isdir(bag) else [bag]
    if not files:
        raise SystemExit(f"no .mcap files in {bag}")
    return files


def path_lateral(xy, x_at=5.0):
    """lateral offset (m, + left) of a base_link path at x_at metres ahead, None if it doesn't reach"""
    xy = np.asarray(xy, float)
    if len(xy) < 2 or xy[:, 0].min() > x_at or xy[:, 0].max() < x_at:
        return None
    o = np.argsort(xy[:, 0])
    return float(np.interp(x_at, xy[o, 0], xy[o, 1]))


def load_bag(bag, replay=None, model=None):
    """
    -> signals: {name: (times array, values list)}, plus
       'path': list of (receive time, image stamp, lateral at 5 m or None)
       'frames': camera frame times
    replay: None, 'classical' or 'enet': run lane detection on the images and use that instead of
    the recorded /lane/path and /lane/status.
    """
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    wanted = set(TOPICS) | {IMAGE_TOPIC, "/lane/path"}
    sig = {SHORT[k]: ([], []) for k in TOPICS}
    paths, frames = [], []
    decoders = {}
    factory = DecoderFactory()

    est = segment = None
    if replay:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "gem_lane_detection"))
        from gem_lane_detection.lane_estimator import LaneEstimator
        det_dir = os.path.join(HERE, "..", "..", "gem_lane_detection")
        with open(os.path.join(det_dir, "config", "bev_config.json")) as f:
            est = LaneEstimator(json.load(f))
        if replay == "enet":
            import torch
            from gem_lane_detection.model_utils import load_model, inference
            dev = torch.device("cuda" if torch.cuda.is_available() else
                               "mps" if torch.backends.mps.is_available() else "cpu")
            net = load_model(model or os.path.join(det_dir, "models", "simple_enet_gray_track_v3_night.pth"), 1)
            net = net.to(dev).eval()
            segment = lambda img: inference(net, img, dev)  # noqa: E731
        else:
            from gem_lane_detection.classical import detect_lane_pixels as segment

    for path in _mcap_files(bag):
        # schema ids are per file: a split bag (run_0.mcap, run_1.mcap, ...) numbers them
        # differently in each, and DecoderFactory caches by id too. Fresh ones per file, or every
        # file after the first decodes with the wrong message types (and fails)
        decoders = {}
        factory = DecoderFactory()
        with open(path, "rb") as fh:
            for schema, ch, msg in make_reader(fh).iter_messages(topics=sorted(wanted)):
                t = msg.log_time * 1e-9
                if ch.topic == IMAGE_TOPIC and not replay:
                    frames.append(t)        # timestamps only, no decoding
                    continue
                if schema.id not in decoders:
                    decoders[schema.id] = factory.decoder_for(ch.message_encoding, schema)
                m = decoders[schema.id](msg.data)
                if ch.topic == IMAGE_TOPIC:
                    frames.append(t)
                    ch_n = 4 if m.encoding in ("bgra8", "rgba8") else 3
                    img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch_n)[:, :, :3]
                    out = est.update(segment(np.ascontiguousarray(img)))
                    stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                    wp = out["waypoints"]
                    sig["lane_status"][0].append(t)
                    sig["lane_status"][1].append({"stamp": stamp, "mode": out["mode"],
                                                  "lane_width": float(out["lane_width"]),
                                                  "path": wp is not None})
                    if wp is not None:
                        paths.append((t, stamp, path_lateral(wp)))
                elif ch.topic == "/lane/path":
                    if replay:
                        continue
                    stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                    xy = [(p.pose.position.x, p.pose.position.y) for p in m.poses]
                    paths.append((t, stamp, path_lateral(xy) if xy else None))
                else:
                    if replay and ch.topic == "/lane/status":
                        continue
                    name = SHORT[ch.topic]
                    sig[name][0].append(t)
                    sig[name][1].append(TOPICS[ch.topic](m))
    signals = {k: (np.asarray(v[0]), v[1]) for k, v in sig.items()}
    order = np.argsort([p[0] for p in paths]) if paths else []
    signals["path"] = [paths[i] for i in order]
    signals["frames"] = np.sort(np.asarray(frames))
    signals["replayed"] = bool(replay)
    return signals


# ---- helpers ----------------------------------------------------------------------------------
def sample(sig, grid, max_age=0.5, numeric=True):
    """sample-and-hold a (times, values) signal on grid; NaN / None where older than max_age"""
    ts, vs = sig
    out = np.full(len(grid), np.nan) if numeric else [None] * len(grid)
    if len(ts) == 0:
        return out
    idx = np.searchsorted(ts, grid, side="right") - 1
    for j, i in enumerate(idx):
        if i >= 0 and grid[j] - ts[i] <= max_age:
            out[j] = vs[i]
    return out


def pct(x, q):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else None


def rms(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else None


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def enu(latlon, origin):
    """lat/lon (deg) -> local east/north metres around origin (equirectangular, fine for a lot)"""
    lat0, lon0 = map(math.radians, origin)
    ll = np.radians(np.asarray(latlon, float))
    R = 6378137.0
    return np.stack(((ll[:, 1] - lon0) * math.cos(lat0) * R, (ll[:, 0] - lat0) * R), axis=1)


def signed_distance_to_polyline(P, ref):
    """signed distance (m, + = point LEFT of the reference direction) from each P to polyline ref"""
    A, B = ref[:-1], ref[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    out = np.empty(len(P))
    for k, p in enumerate(P):
        u = np.clip(((p - A) * AB).sum(1) / L2, 0, 1)
        proj = A + u[:, None] * AB
        d = np.hypot(*(p - proj).T)
        i = int(np.argmin(d))
        cross = AB[i, 0] * (p[1] - A[i, 1]) - AB[i, 1] * (p[0] - A[i, 0])
        out[k] = d[i] * (1 if cross >= 0 else -1)
    return out


def bag_start(signals):
    """earliest message time in a loaded bag (the zero of --sections / --reference-window)"""
    ts = [s[0] for k, s in signals.items() if k not in ("path", "frames", "replayed") and len(s[0])]
    ts += [signals["frames"]] if len(signals["frames"]) else []
    ts += [np.array([p[0] for p in signals["path"]])] if signals["path"] else []
    return min(float(x.min()) for x in ts) if ts else 0.0


def gnss_quality(gnss):
    """fix type shares and horizontal accuracy of a (times, [(lat, lon, status, hstd)]) signal"""
    gt, gv = gnss
    if not len(gt):
        return None
    g = np.asarray(gv, float)
    status = g[:, 2].astype(int)
    hstd = g[:, 3]
    q = {"fixes": int(len(gt)),
         "rate_hz": r(len(gt) / (gt[-1] - gt[0]), 1) if len(gt) > 1 and gt[-1] > gt[0] else None,
         "status_pct": {GNSS_STATUS.get(s, str(s)): r(100 * np.mean(status == s), 1) for s in sorted(set(status))}}
    if not np.all(np.isnan(hstd)):
        p95 = pct(hstd, 95)
        q["horizontal_std_m"] = {"median": r(pct(hstd, 50)), "p95": r(p95)}
        q["lane_level"] = bool(p95 <= LANE_LEVEL_STD)
        if not q["lane_level"]:
            q["warning"] = (f"95th-pct GNSS sigma {p95:.2f} m > {LANE_LEVEL_STD} m: the GNSS cross-track "
                            "error is not lane-level ground truth (no RTK corrections?)")
    return q


def parse_window(text):
    """'a-b' (s) -> (a, b), or None"""
    if not text:
        return None
    a, b = text.split("-")
    return float(a), float(b)


def parse_sections(text):
    out = []
    for part in filter(None, (text or "").split(",")):
        name, span = part.rsplit(":", 1)
        a, b = span.split("-")
        out.append((name.strip(), float(a), float(b)))
    return out


# ---- metrics ----------------------------------------------------------------------------------
def compute(signals, reference=None, sections=(), coast_distance=5.0):
    """-> (summary dict, timeline dict of equal-length arrays)"""
    all_t = [s[0] for k, s in signals.items() if k not in ("path", "frames", "replayed") and len(s[0])]
    all_t += [signals["frames"]] if len(signals["frames"]) else []
    all_t += [np.array([p[0] for p in signals["path"]])] if signals["path"] else []
    if not all_t:
        raise SystemExit("bag has none of the analysed topics")
    t0 = min(float(x.min()) for x in all_t)
    t1 = max(float(x.max()) for x in all_t)
    grid = np.arange(t0, t1, 1.0 / RATE)
    dt = 1.0 / RATE
    T = {"t": grid - t0}

    speed = sample(signals["speed"], grid)
    T["speed"] = speed
    have_ctrl = len(signals["enabled"][0]) > 0
    enabled = np.nan_to_num(sample(signals["enabled"], grid, max_age=2.0)) > 0.5
    override = np.nan_to_num(sample(signals["override"], grid, max_age=2.0)) > 0.5
    auto = enabled & ~override if have_ctrl else np.zeros(len(grid), bool)
    driving = auto & (np.nan_to_num(speed) > MOVING)
    T["auto"] = auto.astype(int)
    v = np.nan_to_num(speed)
    dist = np.concatenate(([0.0], np.cumsum(v[1:] * dt)))
    T["distance_m"] = dist

    S = {"duration_s": r(t1 - t0, 1), "distance_m": r(dist[-1], 1)}

    # sections: named windows, plus straight / curve from the path curvature
    curv = sample(signals["curvature"], grid)
    T["curvature"] = curv
    sec_masks = {}
    if not np.all(np.isnan(curv)):
        ak = np.abs(curv)
        sec_masks["straight"] = ak < STRAIGHT_K
        sec_masks["curve"] = ak > CURVE_K
    for name, a, b in sections:
        sec_masks[name] = (T["t"] >= a) & (T["t"] < b)

    # ---- perception
    P = {}
    frames = signals["frames"]
    paths = signals["path"]
    status_t, status_v = signals["lane_status"]
    P["camera_frames"] = int(len(frames))
    P["camera_hz"] = r(len(frames) / (frames[-1] - frames[0]), 1) if len(frames) > 1 else None
    P["path_msgs"] = len(paths)
    if len(status_v):
        P["path_availability_pct"] = r(100 * np.mean([s.get("path", False) for s in status_v]), 1)
        modes = [s.get("mode") for s in status_v]
        P["tracker_mode_pct"] = {m: r(100 * modes.count(m) / len(modes), 1) for m in sorted(set(map(str, modes)))}
        w = np.array([s.get("lane_width", np.nan) for s in status_v], float)
        P["lane_width_m"] = {"median": r(pct(w, 50)), "p5": r(pct(w, 5)), "p95": r(pct(w, 95))}
        dms = np.array([s.get("detector_ms", np.nan) for s in status_v], float)
        if not np.all(np.isnan(dms)):
            P["detector_ms"] = {"median": r(pct(dms, 50), 1), "p95": r(pct(dms, 95), 1)}
    elif len(frames):
        P["path_availability_pct"] = r(100 * min(1.0, len(paths) / len(frames)), 1)
    # loss of perception, as the controller sees it: no /lane/path newer than FRESH s. Measured
    # over autonomous time (PACMod on, no override, moving or not: a car stopped because the lane
    # is lost still counts); a bag with no PACMod data (manual drive, replay) uses the whole bag.
    pt_all = np.array([p[0] for p in paths]) if paths else np.zeros(0)
    idx = np.searchsorted(pt_all, grid, side="right") - 1
    age = np.where(idx >= 0, grid - pt_all[np.maximum(idx, 0)], np.inf)
    lost = age > FRESH
    T["path_age_s"] = np.where(np.isfinite(age), age, np.nan)
    T["lane_lost"] = lost.astype(int)
    scope_auto = have_ctrl and auto.any()
    scope = auto if scope_auto else np.ones(len(grid), bool)
    if scope.any():
        lm = lost & scope
        step_m = v * dt
        eps, cur = [], None                 # episodes: [start s, duration s, metres driven]
        for i in range(len(grid)):
            if lm[i]:
                if cur is None:
                    cur = [T["t"][i], 0.0, 0.0]
                cur[1] += dt
                cur[2] += step_m[i]
            elif cur is not None:
                eps.append(cur)
                cur = None
        if cur is not None:
            eps.append(cur)
        scope_m = float(np.sum(step_m[scope]))
        lost_m = float(np.sum(step_m[lm]))
        PL = {"scope": "autonomous" if scope_auto else "whole bag (no PACMod data)",
              "scope_s": r(np.sum(scope) * dt, 1), "lost_s": r(np.sum(lm) * dt, 1),
              "lost_time_pct": r(100 * np.sum(lm) / np.sum(scope), 1),
              "scope_m": r(scope_m, 1), "lost_m": r(lost_m, 1),
              "lost_distance_pct": r(100 * lost_m / scope_m, 1) if scope_m > 1 else None,
              "episodes": len(eps),
              "longest_s": r(max(e[1] for e in eps), 2) if eps else 0.0,
              "longest_m": r(max(e[2] for e in eps), 2) if eps else 0.0,
              "list": [[r(a, 1), r(b, 2), r(c, 2)] for a, b, c in eps if b >= 0.5 or c >= 1.0]}
        S["perception_loss"] = PL

    if paths:
        pt = np.array([p[0] for p in paths])
        lat = np.array([np.nan if p[2] is None else p[2] for p in paths])
        lag = np.array([p[0] - p[1] for p in paths]) * 1000
        # stamps on the same clock as the recorder; meaningless for an offline replay
        if not signals.get("replayed") and np.all(np.abs(lag) < 5000):
            P["camera_to_path_latency_ms"] = {"median": r(pct(lag, 50), 1), "p95": r(pct(lag, 95), 1)}
        jumps = np.abs(np.diff(lat))
        jumps = jumps[np.diff(pt) < 0.2]     # consecutive frames only
        P["path_jump_at_5m_m"] = {"median": r(pct(jumps, 50)), "p95": r(pct(jumps, 95)),
                                  "pct_over_0.4m": r(100 * np.nanmean(jumps > 0.4), 1) if len(jumps) else None}
        # gaps between paths, in metres driven (what the controller's coasting has to bridge)
        spd_t, spd_v = signals["speed"]
        gaps = []
        bounds = np.concatenate(([t0], pt, [t1]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > FRESH:
                if len(spd_t):
                    m = (spd_t >= a) & (spd_t <= b)
                    d = float(_trapz(np.abs(np.asarray(spd_v)[m]), spd_t[m])) if m.sum() > 1 else 0.0
                else:
                    d = float("nan")
                gaps.append((a - t0, b - a, d))
        g = np.array([x[2] for x in gaps]) if gaps else np.zeros(0)
        P["lane_gaps"] = {"count": len(gaps), "longest_m": r(np.nanmax(g)) if len(g) else 0.0,
                          f"over_{coast_distance:g}m": int(np.sum(g > coast_distance)),
                          "list": [[r(a, 1), r(b, 2), r(c, 2)] for a, b, c in gaps if b > 0.5 or c > 1.0]}
        T["path_lateral_5m"] = sample((pt, list(lat)), grid, max_age=FRESH)
    S["perception"] = P

    # ---- lateral control (autonomous only)
    C = {}
    steer = sample(signals["steer_cmd"], grid)
    steer_rpt = sample(signals["steer_rpt"], grid)
    T["steer_cmd_deg"], T["steer_rpt_deg"] = steer, steer_rpt
    xte = sample(signals["xte"], grid, max_age=0.2)
    head = np.degrees(sample(signals["heading"], grid, max_age=0.2))
    T["xte_m"], T["heading_err_deg"] = xte, head
    T["target_speed"] = sample(signals["target_speed"], grid)
    T["lc_state"] = sample(signals["lc_state"], grid, numeric=False)
    T["phase"] = sample(signals["phase"], grid, max_age=1.0, numeric=False)

    def lateral(mask):
        out = {}
        x = np.where(mask, xte, np.nan)
        if not np.all(np.isnan(x)):
            out["xte_camera_m"] = {"rms": r(rms(x)), "mean": r(np.nanmean(x)), "p95_abs": r(pct(np.abs(x), 95)),
                                   "max_abs": r(np.nanmax(np.abs(x))), "samples": int(np.sum(~np.isnan(x)))}
        h = np.where(mask, head, np.nan)
        if not np.all(np.isnan(h)):
            out["heading_err_deg"] = {"rms": r(rms(h), 2), "p95_abs": r(pct(np.abs(h), 95), 2)}
        s = np.where(mask, steer, np.nan)
        if np.sum(~np.isnan(s)) > 2:
            front = np.array([np.nan if np.isnan(a) else steer2front(a) for a in s])
            rate = np.gradient(steer, dt)
            rate = np.where(mask, rate, np.nan)
            k = int(RATE)                       # 1 s moving average
            smooth = np.convolve(np.nan_to_num(steer), np.ones(k) / k, mode="same")
            hf = np.where(mask, steer - smooth, np.nan)
            d_m = np.nansum(np.where(mask, v * dt, 0.0))
            travel = np.nansum(np.abs(np.diff(np.where(mask, steer, np.nan))))
            sgn = np.sign(np.where(np.abs(rate) > 20.0, rate, 0.0))
            nz = sgn[sgn != 0]
            secs = np.sum(mask) * dt
            out["steering"] = {
                "front_wheel_rms_deg": r(rms(front), 2),
                "wheel_rate_rms_deg_s": r(rms(rate), 1), "wheel_rate_p95_deg_s": r(pct(np.abs(rate), 95), 1),
                "travel_deg_per_m": r(travel / d_m, 1) if d_m > 1 else None,
                "wiggle_rms_deg": r(rms(hf), 2),
                "reversals_per_s": r(np.sum(nz[1:] != nz[:-1]) / secs, 2) if secs > 0 else None,
            }
        e = np.where(mask, steer_rpt - steer, np.nan)
        if np.sum(~np.isnan(e)) > 20:
            out["actuator"] = {"rpt_minus_cmd_rms_deg": r(rms(e), 1)}
            # lag: the shift (0-1 s) that best lines the report up with the command
            a = np.where(mask, steer, np.nan)
            errs = []
            for L in range(0, int(RATE) + 1):
                d = steer_rpt[L:] - a[:len(a) - L]
                errs.append(rms(d) if np.sum(~np.isnan(d)) > 20 else np.inf)
            out["actuator"]["lag_s"] = r(int(np.argmin(errs)) / RATE, 2)
        if not np.all(np.isnan(steer_rpt)):
            fr = np.radians([np.nan if np.isnan(a) else steer2front(a) for a in steer_rpt])
            alat = np.where(mask, v ** 2 * np.tan(fr) / WHEELBASE, np.nan)
            out["lateral_accel_m_s2"] = {"p95_abs": r(pct(np.abs(alat), 95), 2), "max_abs": r(np.nanmax(np.abs(alat)), 2)} \
                if not np.all(np.isnan(alat)) else None
        return out

    if have_ctrl:
        C["all_driving"] = lateral(driving)
        for name, m in sec_masks.items():
            C[name] = lateral(driving & m)

    # true cross-track error from GNSS vs a reference lap
    gt, gv = signals["gnss"]
    q = gnss_quality(signals["gnss"])
    if q:
        S["gnss"] = q
    if reference is not None and len(gt):
        reference = np.asarray(reference, float)[:, :2]
        origin = reference[0]
        ref = enu(reference, origin)
        keep = np.concatenate(([True], np.hypot(*np.diff(ref, axis=0).T) > 0.05))
        ref = ref[keep]
        pos = enu(np.asarray(gv, float)[:, :2], origin)
        true_xte = signed_distance_to_polyline(pos, ref)
        tx = sample((gt, list(true_xte)), grid, max_age=0.5)
        T["xte_gnss_m"] = tx
        for name, m in [("all_driving", driving)] + list(sec_masks.items()):
            x = np.where(m & (driving if have_ctrl else True), tx, np.nan)
            if np.sum(~np.isnan(x)):
                C.setdefault(name, {})["xte_gnss_m"] = {"rms": r(rms(x)), "mean": r(np.nanmean(x)),
                                                        "p95_abs": r(pct(np.abs(x), 95)), "max_abs": r(np.nanmax(np.abs(x)))}
    S["lateral"] = C

    # ---- longitudinal + system
    if have_ctrl:
        L = {}
        e = np.where(driving, T["target_speed"] - speed, np.nan)
        L["speed_error_rms_m_s"] = r(rms(e))
        L["speed_mean_m_s"] = r(np.nanmean(np.where(driving, speed, np.nan)))
        # startups: enable rising edge -> moving
        starts = []
        en = enabled.astype(int)
        for i in np.where(np.diff(en) == 1)[0] + 1:
            j = np.where((np.nan_to_num(speed[i:]) > MOVING) & enabled[i:])[0]
            starts.append(r(j[0] / RATE, 2) if len(j) else None)
        L["startup_s"] = starts
        # time in each start-up phase (ENGAGE, READY, RELEASE, LAUNCH) before the first RUN
        pt, pv = signals["phase"]
        if len(pv):
            runs, cur, seq = [], None, []
            for t_, ph in zip(pt, pv):
                if ph != cur:
                    seq.append([ph, t_])
                    cur = ph
            for k, (ph, ts) in enumerate(seq):
                if ph == "ENGAGE":
                    d = {}
                    for ph2, ts2 in seq[k:]:
                        if ph2 in ("RUN", "IDLE") and d:
                            break
                        nxt = next((x[1] for x in seq if x[1] > ts2), pt[-1])
                        d[ph2] = r(d.get(ph2, 0.0) + nxt - ts2, 2)
                    runs.append(d)
            L["startup_phases_s"] = runs
        S["longitudinal"] = L

        Y = {}
        Y["autonomous_distance_m"] = r(np.sum(np.where(auto, v * dt, 0.0)), 1)
        Y["autonomous_share_pct"] = r(100 * Y["autonomous_distance_m"] / max(dist[-1], 1e-6), 1)
        ov = np.diff(override.astype(int)) == 1
        dis = (np.diff(en) == -1) & (v[1:] > MOVING)
        Y["takeovers"] = {"override": int(np.sum(ov)), "disabled_while_moving": int(np.sum(dis))}
        Y["takeovers_per_km"] = r((np.sum(ov) + np.sum(dis)) / max(Y["autonomous_distance_m"] / 1000, 1e-6), 2) \
            if Y["autonomous_distance_m"] > 50 else None
        states = [s for s, a in zip(T["lc_state"], auto) if a and s]
        if states:
            Y["lane_control_state_pct"] = {k: r(100 * states.count(k) / len(states), 1) for k in sorted(set(states))}
        bt, bv = signals["behavior"]
        if len(bv):
            st = [b.get("state") for b in bv]
            Y["stop_logic_state_pct"] = {k: r(100 * st.count(k) / len(st), 1) for k in sorted(set(map(str, st)))}
            Y["stop_sign_stops"] = int(sum(1 for a, b in zip(st[:-1], st[1:]) if b == "STOPPED_SIGN" and a != b))
        S["system"] = Y
    S["sections"] = {k: r(np.sum(m) / RATE, 1) for k, m in sec_masks.items()}
    return S, T


# ---- output -----------------------------------------------------------------------------------
def write_outputs(S, T, out, label):
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    S["label"] = label
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(S, f, indent=2)
    text = ("lc_state", "phase")
    cols = [k for k in T if k not in text] + [k for k in text if k in T]
    with open(os.path.join(out, "timeline.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(T["t"])):
            w.writerow(["" if (isinstance(T[c][i], float) and math.isnan(T[c][i])) or T[c][i] is None
                        else (round(float(T[c][i]), 4) if c not in text else T[c][i]) for c in cols])
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# Run statistics: {label}\n\n")
        for sec, body in S.items():
            if isinstance(body, dict):
                f.write(f"## {sec}\n\n")
                for k, val in body.items():
                    f.write(f"- **{k}**: {json.dumps(val) if not isinstance(val, (int, float, str)) else val}\n")
                f.write("\n")
            elif sec != "label":
                f.write(f"- **{sec}**: {body}\n")
    plot(S, T, os.path.join(out, "plots"), label)


def plot(S, T, out, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = T["t"]

    def shade(ax):
        a = np.asarray(T["auto"], bool)
        if a.any():
            ax.fill_between(t, 0, 1, where=a, transform=ax.get_xaxis_transform(), color="tab:green",
                            alpha=0.08, lw=0, label="autonomous")

    def has(*keys):
        return any(k in T and not np.all(np.isnan(np.asarray(T[k], float))) for k in keys)

    rows = ["speed"] + (["steer"] if has("steer_cmd_deg", "steer_rpt_deg") else []) \
        + (["err"] if has("xte_m", "xte_gnss_m", "heading_err_deg") else []) + ["lane"]
    fig, axes = plt.subplots(len(rows), 1, figsize=(13, 2.5 * len(rows) + 0.5), sharex=True)
    axes = dict(zip(rows, np.atleast_1d(axes)))
    ax = axes["speed"]
    ax.plot(t, T["speed"], label="speed")
    if not np.all(np.isnan(T["target_speed"])):
        ax.plot(t, T["target_speed"], "--", label="target")
    ax.set_ylabel("speed (m/s)"); shade(ax); ax.legend(loc="upper right", fontsize=8)
    if "steer" in axes:
        ax = axes["steer"]
        ax.plot(t, T["steer_cmd_deg"], label="command")
        ax.plot(t, T["steer_rpt_deg"], alpha=0.7, label="report")
        ax.set_ylabel("steering wheel (deg)"); shade(ax); ax.legend(loc="upper right", fontsize=8)
    if "err" in axes:
        ax = axes["err"]
        ax.plot(t, T["xte_m"], label="cross-track, camera (m)")
        if "xte_gnss_m" in T:
            ax.plot(t, T["xte_gnss_m"], label="cross-track, GNSS (m)")
        ax.plot(t, np.asarray(T["heading_err_deg"]) / 10, alpha=0.6, label="heading error (deg / 10)")
        ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("lane error"); shade(ax)
        ax.legend(loc="upper right", fontsize=8)
    ax = axes["lane"]
    if "path_lateral_5m" in T:
        ax.plot(t, T["path_lateral_5m"], ".", ms=2, label="path offset 5 m ahead (m, + left)")
    for a, dur, d in S.get("perception", {}).get("lane_gaps", {}).get("list", []):
        ax.axvspan(a, a + dur, color="tab:red", alpha=0.25, lw=0)
    ax.set_ylabel("lane path"); ax.set_xlabel("time (s)"); shade(ax)
    ax.legend(loc="upper right", fontsize=8)
    axes["speed"].set_title(f"{label}: red = no lane path (gap), green = autonomous")
    fig.tight_layout(); fig.savefig(os.path.join(out, "overview.png"), dpi=130); plt.close(fig)

    auto = np.asarray(T["auto"], bool) & (np.nan_to_num(T["speed"]) > MOVING)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, name in ((axes[0], "xte_m", "cross-track error, camera (m)"),
                          (axes[1], "heading_err_deg", "heading error (deg)")):
        x = np.asarray(T[key], float)[auto]
        x = x[~np.isnan(x)]
        if len(x):
            ax.hist(x, bins=40)
            ax.set_title(f"{name}\nRMS {rms(x):.2f}, n={len(x)}", fontsize=9)
    rate = np.gradient(np.nan_to_num(np.asarray(T["steer_cmd_deg"], float)), 1 / RATE)[auto]
    if len(rate):
        axes[2].hist(np.clip(rate, -400, 400), bins=40)
        axes[2].set_title(f"steering wheel rate (deg/s)\nRMS {rms(rate):.0f}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "distributions.png"), dpi=130); plt.close(fig)

    gaps = S.get("perception", {}).get("lane_gaps", {}).get("list", [])
    if gaps:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([g[2] for g in gaps if g[2] is not None], bins=20)
        ax.set_xlabel("lane gap (m driven)"); ax.set_ylabel("count"); ax.set_title(f"{label}: lane-loss gaps")
        fig.tight_layout(); fig.savefig(os.path.join(out, "lane_gaps.png"), dpi=130); plt.close(fig)


# ---- compare ----------------------------------------------------------------------------------
COMPARE = [
    ("perception", "path_availability_pct", None, "path availability (%)"),
    ("perception", "path_jump_at_5m_m", "p95", "path jump p95 (m)"),
    ("perception", "lane_gaps", "longest_m", "longest lane gap (m)"),
    ("perception_loss", "lost_time_pct", None, "time without lane (%)"),
    ("perception_loss", "lost_m", None, "distance without lane (m)"),
    ("perception_loss", "longest_s", None, "longest lane loss (s)"),
    ("lateral", "all_driving", ("xte_camera_m", "rms"), "cross-track RMS, camera (m)"),
    ("lateral", "all_driving", ("xte_gnss_m", "rms"), "cross-track RMS, GNSS (m)"),
    ("lateral", "all_driving", ("heading_err_deg", "rms"), "heading error RMS (deg)"),
    ("lateral", "all_driving", ("steering", "wheel_rate_rms_deg_s"), "steering rate RMS (deg/s)"),
    ("lateral", "all_driving", ("steering", "wiggle_rms_deg"), "steering wiggle RMS (deg)"),
    ("longitudinal", "speed_error_rms_m_s", None, "speed error RMS (m/s)"),
    ("system", "autonomous_share_pct", None, "autonomous distance (%)"),
]


def get_metric(S, sec, key, sub):
    v = S.get(sec, {}).get(key)
    for k in ((sub,) if isinstance(sub, str) else (sub or ())):
        v = v.get(k) if isinstance(v, dict) else None
    return v if isinstance(v, (int, float)) else None


def compare(dirs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = []
    for d in dirs:
        with open(os.path.join(d, "summary.json")) as f:
            runs.append(json.load(f))
    labels = [s.get("label", os.path.basename(d)) for s, d in zip(runs, dirs)]
    rows = [(name, [get_metric(s, sec, key, sub) for s in runs]) for sec, key, sub, name in COMPARE]
    rows = [(n, vals) for n, vals in rows if any(v is not None for v in vals)]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "compare.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + labels)
        for n, vals in rows:
            w.writerow([n] + ["" if v is None else v for v in vals])
    with open(os.path.join(out, "compare.md"), "w") as f:
        f.write("| metric | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels) + "\n")
        for n, vals in rows:
            f.write(f"| {n} | " + " | ".join("–" if v is None else f"{v:g}" for v in vals) + " |\n")
    n = len(rows)
    cols = min(3, n)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.5 * cols, 3.2 * ((n + cols - 1) // cols)))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, vals) in zip(axes, rows):
        ax.bar(range(len(vals)), [0 if v is None else v for v in vals], color="tab:blue")
        ax.set_xticks(range(len(vals)), labels, rotation=20, fontsize=8)
        ax.set_title(name, fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out, "compare.png"), dpi=130); plt.close(fig)
    print(open(os.path.join(out, "compare.md")).read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("bag")
    a.add_argument("--out", required=True)
    a.add_argument("--label", default=None)
    a.add_argument("--replay-detection", choices=["classical", "enet"], default=None,
                   help="run lane detection on the bag's images instead of using /lane/path")
    a.add_argument("--model", default=None, help="ENet weights for --replay-detection enet")
    a.add_argument("--reference", default=None,
                   help="bag of a hand-driven, centred lap with /navsatfix: true cross-track error")
    a.add_argument("--reference-window", default="",
                   help='"a-b": use only s a..b (from the reference bag\'s start) as the reference lap, '
                        "to leave out driving to and from the track")
    a.add_argument("--sections", default="", help='named windows in s from bag start, "name:a-b,name2:c-d"')
    a.add_argument("--coast-distance", type=float, default=5.0)
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+", help="output folders of analyze")
    c.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "compare":
        compare(args.runs, args.out)
        return
    signals = load_bag(args.bag, args.replay_detection, args.model)
    ref = None
    if args.reference:
        rs = load_bag(args.reference)
        if not len(rs["gnss"][1]):
            raise SystemExit(f"--reference {args.reference} has no /navsatfix")
        rt = rs["gnss"][0] - bag_start(rs)
        keep = np.ones(len(rt), bool)
        win = parse_window(args.reference_window)
        if win:
            keep = (rt >= win[0]) & (rt <= win[1])
            if keep.sum() < 2:
                raise SystemExit(f"--reference-window {args.reference_window}: under 2 fixes in that window")
        ref = np.asarray(rs["gnss"][1], float)[keep]
        rq = gnss_quality((rs["gnss"][0][keep], list(ref)))
        if rq and rq.get("warning"):
            print("reference lap: " + rq["warning"])
    S, T = compute(signals, ref, parse_sections(args.sections), args.coast_distance)
    label = args.label or os.path.basename(os.path.normpath(args.bag))
    write_outputs(S, T, args.out, label)
    print(open(os.path.join(args.out, "summary.md")).read())
    print(f"wrote {args.out}/summary.md, summary.json, timeline.csv, plots/")


if __name__ == "__main__":
    main()
