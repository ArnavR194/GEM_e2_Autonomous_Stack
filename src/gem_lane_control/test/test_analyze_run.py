"""analyze_run.compute on a synthetic run whose statistics are known (no bag, no ROS)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import analyze_run as ar  # noqa: E402


def synthetic_run():
    t = np.arange(0.0, 60.0, 0.01)
    enabled = (t >= 5.0).astype(float)
    speed = np.clip((t - 6.0) * 1.0, 0.0, 1.5)
    cmd = 100.0 * np.sin(0.5 * t)
    rpt = 100.0 * np.sin(0.5 * (t - 0.2))                 # actuator 0.2 s behind
    xte = 0.1 * np.ones_like(t)                           # RMS 0.1 m
    head = np.full_like(t, math.radians(2.0))             # 2 deg
    curv = np.where(t < 30.0, 0.0, 0.2)
    frames = np.arange(0.0, 60.0, 1 / 30.0)
    paths = [(f, f - 0.03, 0.0) for f in frames if not 40.0 <= f < 41.0]   # 1 s gap at 40 s
    status = [{"stamp": f, "mode": "both", "lane_width": 3.1, "path": not 40.0 <= f < 41.0} for f in frames]
    sig = lambda v: (t, list(v))  # noqa: E731
    empty = (np.zeros(0), [])
    return {
        "speed": sig(speed), "steer_cmd": sig(cmd), "steer_rpt": sig(rpt), "enabled": sig(enabled),
        "override": sig(np.zeros_like(t)), "xte": sig(xte), "heading": sig(head), "curvature": sig(curv),
        "target_speed": sig(np.full_like(t, 1.5)), "lc_state": sig(["track"] * len(t)),
        "phase": sig(np.where(t < 5.0, "IDLE", np.where(t < 5.5, "ENGAGE", np.where(t < 6.0, "LAUNCH", "RUN")))),
        "throttle": empty, "brake_cmd": empty, "brake_rpt": empty, "gear": empty, "steer_gain": empty,
        "lane_status": (frames, status), "behavior": empty, "gnss": empty,
        "path": paths, "frames": frames,
    }


def test_compute_known_values():
    S, T = ar.compute(synthetic_run(), sections=[("late", 45.0, 60.0)])
    lat = S["lateral"]["all_driving"]
    assert abs(lat["xte_camera_m"]["rms"] - 0.1) < 1e-6
    assert abs(lat["heading_err_deg"]["rms"] - 2.0) < 1e-3
    assert abs(lat["actuator"]["lag_s"] - 0.2) <= 0.05
    ph = S["longitudinal"]["startup_phases_s"][0]
    assert abs(ph["ENGAGE"] - 0.5) < 0.02 and abs(ph["LAUNCH"] - 0.5) < 0.02
    assert S["longitudinal"]["startup_s"] and abs(S["longitudinal"]["startup_s"][0] - 1.3) < 0.15
    gaps = S["perception"]["lane_gaps"]
    assert gaps["count"] == 1 and abs(gaps["longest_m"] - 1.5) < 0.1      # 1 s at 1.5 m/s
    assert abs(S["perception"]["path_availability_pct"] - 100 * 29 / 30 * 59 / 59) < 2.0
    assert {"straight", "curve", "late"} <= set(S["lateral"])
    assert S["system"]["takeovers"] == {"override": 0, "disabled_while_moving": 0}
    assert 80 < S["system"]["autonomous_share_pct"] <= 100


def test_gnss_reference_distance():
    ref = np.array([[0.0, 0.0], [0.0, 10.0]])            # heading north
    d = ar.signed_distance_to_polyline(np.array([[-0.5, 5.0], [0.3, 2.0]]), ref)
    assert np.allclose(d, [0.5, -0.3])                   # west of a northbound line = left


def test_perception_loss_autonomous():
    S, T = ar.compute(synthetic_run())
    pl = S["perception_loss"]
    assert pl["scope"] == "autonomous"
    # paths stop at 39.97 s and resume at 41.0 s; "lost" once a path is older than 0.3 s
    assert pl["episodes"] == 1
    assert abs(pl["lost_s"] - 0.73) < 0.1
    assert abs(pl["longest_m"] - 1.1) < 0.15            # at 1.5 m/s
    assert abs(pl["lost_time_pct"] - 100 * 0.73 / 55.0) < 0.3
    assert int(np.sum(T["lane_lost"])) == round(pl["lost_s"] * ar.RATE)


def _latlon(east, north, origin=(40.0, -88.0)):
    """local east/north metres -> lat/lon, the inverse of ar.enu"""
    R = 6378137.0
    lat0, lon0 = origin
    return (lat0 + math.degrees(north / R),
            lon0 + math.degrees(east / (R * math.cos(math.radians(lat0)))))


def test_gnss_cross_track_against_reference():
    run = synthetic_run()
    t = run["speed"][0]
    north = np.cumsum(np.nan_to_num(np.asarray(run["speed"][1])) * 0.01)
    # this run drives 0.2 m east (= right) of a northbound reference line, RTK, 2 cm sigma
    run["gnss"] = (t, [(*_latlon(0.2, n), 2, 0.02) for n in north])
    ref = [(*_latlon(0.0, n), 2, 0.02) for n in np.linspace(-5.0, 120.0, 400)]
    S, T = ar.compute(run, reference=ref)
    g = S["lateral"]["all_driving"]["xte_gnss_m"]
    assert abs(g["rms"] - 0.2) < 0.01 and abs(g["mean"] + 0.2) < 0.01   # right of the line = negative
    assert S["gnss"]["lane_level"] is True and S["gnss"]["status_pct"] == {"rtk_or_dgps": 100.0}


def test_gnss_quality_flags_imprecise_fixes():
    t = np.arange(0.0, 10.0, 0.1)
    q = ar.gnss_quality((t, [(40.0, -88.0, 0, 1.2)] * len(t)))      # standalone fix, 1.2 m sigma
    assert q["lane_level"] is False and "warning" in q
    assert q["status_pct"] == {"fix": 100.0} and abs(q["rate_hz"] - 10.0) < 0.2
