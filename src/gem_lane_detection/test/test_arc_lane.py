"""Arc lane model + estimator on synthetic scenes drawn in the BEV and warped into the camera."""
import json
import os
import sys

import cv2
import numpy as np

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PKG)
from gem_lane_detection import arc_model as am  # noqa: E402
from gem_lane_detection.lane_estimator import LaneEstimator  # noqa: E402

with open(os.path.join(PKG, "config", "bev_config.json")) as f:
    CFG = json.load(f)
H, W = CFG["bev_img_dim"]
SY, SX = CFG["unit_conversion_factor"]
NEAR = CFG["bev_near"]


def camera_mask(curves, thickness=4):
    """Paint polylines given in metres (x fwd, y left) into the BEV, warp to the camera image."""
    bev = np.zeros((H, W), np.uint8)
    for pts in curves:
        px = np.stack((W / 2 - pts[:, 1] / SX, H - (pts[:, 0] - NEAR) / SY), axis=1)
        cv2.polylines(bev, [px.astype(np.int32)], False, 255, thickness)
    dst = np.float32([(0, 0), (0, H), (W, H), (W, 0)])
    Minv = cv2.getPerspectiveTransform(dst, np.float32(CFG["src"]))
    return cv2.warpPerspective(bev, Minv, (640, 360), flags=cv2.INTER_NEAREST)


def circle(c, r, a0, a1, n=400):
    a = np.linspace(a0, a1, n)
    return np.asarray(c) + r * np.stack((np.cos(a), np.sin(a)), axis=1)


def run(curves, frames=6, **kw):
    est = LaneEstimator(CFG, lane_width=3.2, **kw)
    mask = camera_mask(curves)
    for _ in range(frames):
        out = est.update(mask)
    return out


# ---- arc_model --------------------------------------------------------------------------------
def test_pratt_fit_recovers_circle_and_line():
    pts = circle((0, 5), 6.6, -np.pi / 2 + 0.3, -np.pi / 2 + 1.2)
    g = am.pratt_fit(pts)
    assert abs(1 / (2 * abs(g[0])) - 6.6) < 1e-6
    foot, d = am.foot_point(g)
    assert np.allclose(foot, [0, -1.6], atol=1e-6) and abs(d - 1.6) < 1e-6
    line = np.stack((np.linspace(3, 15, 50), np.full(50, 1.7)), axis=1)
    g = am.pratt_fit(line)
    assert abs(g[0]) < 1e-9 and np.allclose(am.foot_point(g)[0], [0, 1.7], atol=1e-9)


def test_offset_is_concentric_and_reaches_the_car():
    g = am.pratt_fit(circle((0, 5), 6.6, -np.pi / 2 + 0.3, -np.pi / 2 + 1.2))
    assert abs(am.foot_point(am.offset(g, 1.6))[1]) < 1e-6  # centre arc passes through the car
    g = am.pratt_fit(np.stack((np.linspace(3, 15, 50), np.full(50, -1.6)), axis=1))
    assert abs(am.foot_point(am.offset(g, 1.6))[1]) < 1e-6


def test_robust_fit_ignores_clutter():
    rng = np.random.default_rng(1)
    line = np.stack((np.linspace(3, 15, 200), 1.7 + rng.normal(0, 0.02, 200)), axis=1)
    pts = np.vstack([line, rng.uniform([3, -5], [15, 5], (150, 2))])
    g, keep = am.robust_fit(pts)
    assert np.allclose(am.foot_point(g)[0], [0, 1.7], atol=0.02)
    assert keep[:200].mean() > 0.95 and keep[200:].mean() < 0.1


# ---- estimator --------------------------------------------------------------------------------
def test_straight_lane_centre():
    xs = np.linspace(NEAR, 15, 100)
    out = run([np.stack((xs, np.full(100, 1.6)), 1), np.stack((xs, np.full(100, -1.6)), 1)])
    assert out["mode"] == "both"
    assert np.abs(out["waypoints"][:, 1]).max() < 0.1
    assert abs(out["lane_width"] - 3.2) < 0.1


def test_loop_with_only_the_outer_line_follows_the_lane_centre():
    # left loop, lane centre radius 5 m through the car; only the outer line (r = 6.6 m) is in
    # view, running sideways across the BEV (track_run_1 loops)
    out = run([circle((0, 5), 6.6, -np.pi / 2, 0.3)])
    assert out["mode"] == "right"
    wp = out["waypoints"]
    assert wp is not None and len(wp) >= 4
    r = np.hypot(wp[:, 0], wp[:, 1] - 5)
    assert np.abs(r - 5).max() < 0.15  # on the centre arc, not cut across the loop


def test_paint_under_the_car_is_not_a_lane_boundary():
    # the car straddles a line (driving over it): offsetting it would invent a lane beside us
    xs = np.linspace(NEAR, 15, 100)
    out = run([np.stack((xs, np.full(100, -0.2)), 1)])
    assert out["waypoints"] is None


def test_far_line_beyond_fit_range_is_ignored():
    xs = np.linspace(9, 15, 60)
    out = run([np.stack((xs, np.full(60, 1.6)), 1)], fit_range=8.0)
    assert out["mode"] == "lost"
