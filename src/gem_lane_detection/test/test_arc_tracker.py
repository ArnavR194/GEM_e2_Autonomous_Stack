import numpy as np
from gem_lane_detection.arc_tracker import ArcLaneTracker, arc_points

def test_recovers_arc_with_missing_line_and_clutter():
    rng = np.random.default_rng(0)
    true, w = np.array([0.2, 0.05, 0.15]), 3.15
    s = np.linspace(0, 10, 400)
    c = arc_points(true, 3.0, s)
    th = true[1] + true[2] * s
    n = np.stack((-np.sin(th), np.cos(th)), axis=1)
    left, right = (c + n * w / 2)[s < 2], c - n * w / 2        # left line leaves the view after 2 m
    clutter = rng.uniform([3, -5], [15, 5], (300, 2))
    P = np.vstack([left, right, clutter])
    P += rng.normal(0, 0.02, P.shape)
    t = ArcLaneTracker(3.0, min_side_px=50, alpha=1.0)
    t.params = true + [0.1, 0.05, 0.02]                          # start slightly wrong
    r = t.update(P, w)
    assert r is not None
    assert abs(r["params"][2] - 0.15) < 0.01 and abs(r["params"][0] - 0.2) < 0.05