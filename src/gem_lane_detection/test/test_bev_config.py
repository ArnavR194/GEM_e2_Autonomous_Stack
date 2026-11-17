import json
import math
import os
import sys

import cv2
import numpy as np

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "scripts"))
import generate_bev_config as g  # noqa: E402
from gem_lane_detection.undistort import Undistorter  # noqa: E402

# optical frame (x right, y down, z fwd) expressed in a level x-fwd / y-left / z-up link
R_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def test_e2_builtin_values_reproduce_shipped_config():
    with open(os.path.join(PKG, "config", "bev_config.json")) as f:
        ref = json.load(f)
    out = g.compute_bev(g.E2_K, g.E2_R, g.E2_T, 3.0, image_size=g.E2_IMAGE_SIZE)
    assert out["bev_img_dim"] == tuple(ref["bev_img_dim"])
    assert np.allclose(out["src"], ref["src"], atol=1e-3)
    assert list(out["image_size"]) == ref["image_size"]


def test_compose_static_tf_through_common_parent():
    # e4 URDF chain: base_link -> base_footprint (z -0.268), base_link -> oak_link -> optical
    edges = {
        "base_footprint": ("base_link", np.eye(3), np.array([0, 0, -0.268])),
        "oak_link": ("base_link", np.eye(3), np.array([0.535, 0, 1.683])),
        "optical": ("oak_link", R_OPTICAL, np.zeros(3)),
    }
    R, t = g.compose_static_tf(edges, "base_footprint", "optical")
    assert np.allclose(t, [0.535, 0, 1.951])
    assert np.allclose(R, R_OPTICAL)


def test_pitch_down_matches_e2_nominal_pitch():
    level = R_OPTICAL.T  # base_footprint -> optical, camera looking straight ahead
    assert np.allclose(g.pitch_down(level, 2.87), g.E2_R, atol=2e-4)


def test_nearest_visible_ground_e2():
    # README / CONTEXT: ground closer than ~2.8 m is not visible from the e2 ZED
    assert abs(g.nearest_visible_ground(g.E2_K, g.E2_R, g.E2_T, g.E2_IMAGE_SIZE) - 2.77) < 0.02


def test_ground_point_projects_to_its_bev_pixel():
    # level camera 1.95 m up: a ground point must land where LaneEstimator.px_to_m says it is
    K = np.array([[465.5, 0, 320], [0, 465.5, 180], [0, 0, 1.0]])
    R, t = R_OPTICAL.T, np.array([0.535, 0, 1.951])
    cfg = g.compute_bev(K, R, t, 6.0)
    H, W = cfg["bev_img_dim"]
    Sy, Sx = cfg["unit_conversion_factor"]
    M = cv2.getPerspectiveTransform(np.float32(cfg["src"]),
                                    np.float32([(0, 0), (0, H), (W, H), (W, 0)]))
    x, y = 9.0, 1.2
    uvw = K @ (R @ (np.array([x, y, 0]) - t))
    bev = cv2.perspectiveTransform(np.float32([[uvw[:2] / uvw[2]]]), M)[0, 0]
    assert math.isclose(6.0 + (H - bev[1]) * Sy, x, abs_tol=0.01)
    assert math.isclose((W / 2 - bev[0]) * Sx, y, abs_tol=0.01)


def test_undistorter_is_identity_for_zero_distortion():
    img = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    u = Undistorter(g.E2_K, [0.0] * 8, 640, 360)
    assert u.identity and u(img) is img


def test_undistorter_straightens_a_distorted_point():
    K = np.array([[500, 0, 320], [0, 500, 180], [0, 0, 1.0]])
    D = np.array([-0.2, 0.05, 0, 0, 0] + [0.0] * 9)  # 14 coefficients, as depthai sends
    u = Undistorter(K, D, 640, 360)
    # where the lens actually images the ray that a pinhole camera would put at (600, 330)
    ray = np.linalg.inv(K) @ np.array([600.0, 330.0, 1.0])
    pts = cv2.projectPoints(ray.reshape(1, 3), np.zeros(3), np.zeros(3), K, u.D)[0].reshape(2)
    assert np.hypot(pts[0] - 600, pts[1] - 330) > 10  # the distortion is not negligible here
    img = np.zeros((360, 640), np.uint8)
    cv2.circle(img, (int(round(pts[0])), int(round(pts[1]))), 3, 255, -1)
    out = u(img)
    ys, xs = np.nonzero(out > 127)
    assert abs(xs.mean() - 600) < 1.5 and abs(ys.mean() - 330) < 1.5
