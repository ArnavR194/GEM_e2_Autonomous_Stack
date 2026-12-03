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
