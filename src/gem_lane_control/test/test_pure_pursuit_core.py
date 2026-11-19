import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_control.pure_pursuit_core import (  # noqa: E402
    PathMemory, curvature_speed_limit, find_target, front2steer,
    lookahead_distance, pure_pursuit_steer, steer2front,
)

WB, OFF = 1.75, 0.87


def straight(y=0.0):
    xs = np.arange(3.0, 10.01, 0.5)
    return np.stack((xs, np.full_like(xs, y)), axis=1)


def arc(radius, left=True):
    """Circle tangent to the car's heading at the rear axle, sampled 3-10 m ahead of base_link."""
    s = np.arange(3.0 + OFF, 10.0 + OFF, 0.5)
    th = s / radius
    x = radius * np.sin(th) - OFF
    y = radius * (1 - np.cos(th)) * (1 if left else -1)
    return np.stack((x, y), axis=1)


def test_straight_path_gives_zero_steer():
    cmd = pure_pursuit_steer(straight(), 1.5, 5.0, WB, OFF)
    assert abs(cmd["steering_wheel_deg"]) < 1e-6
    assert abs(cmd["ld"] - 5.0) < 1e-6


def test_left_offset_steers_left_and_right_offset_steers_right():
    assert pure_pursuit_steer(straight(0.5), 1.5, 5.0, WB, OFF)["steering_wheel_deg"] > 0
    assert pure_pursuit_steer(straight(-0.5), 1.5, 5.0, WB, OFF)["steering_wheel_deg"] < 0


def test_arc_recovers_its_curvature():
    # pure pursuit on a circle through the rear axle returns exactly that circle's curvature
    for r in (6.0, 10.0, 25.0):
        for left in (True, False):
            cmd = pure_pursuit_steer(arc(r, left), 1.5, 5.0, WB, OFF)
            k = cmd["curvature"]
            assert math.isclose(abs(k), 1 / r, rel_tol=0.02), (r, k)
            assert (k > 0) == left


def test_target_is_interpolated_on_the_lookahead_circle():
    target, ld = find_target(straight(0.0) + [OFF, 0], 5.3)
    assert math.isclose(ld, 5.3, rel_tol=1e-6)
    assert math.isclose(target[0], 5.3, rel_tol=1e-6)


def test_lookahead_outside_path_uses_end_points():
    path = straight() + [OFF, 0]          # 3.87 .. 10.87 m from the rear axle
    t, ld = find_target(path, 2.0)        # circle inside the first point -> first point
    assert math.isclose(ld, 3.87, rel_tol=1e-6)
    t, ld = find_target(path, 20.0)       # circle beyond the end -> last point
    assert math.isclose(ld, 10.87, rel_tol=1e-6)


def test_lookahead_grows_with_speed_like_gnss_controller():
    assert lookahead_distance(1.0, 5.0) == 5.0
    assert lookahead_distance(3.5, 5.0) == 7.0


def test_front2steer_matches_gnss_controller_and_clamps():
    assert front2steer(0) == 0
    assert front2steer(10) == round(-0.1084 * 100 + 217.75, 2)
    assert front2steer(-50) == -front2steer(35)


def test_curvature_speed_limit():
    assert curvature_speed_limit(0.0, 1.0, 2.0) == 2.0
    assert math.isclose(curvature_speed_limit(1 / 6, 1.0, 5.0), math.sqrt(6.0))


def test_steer2front_inverts_front2steer():
    for f in (-35.0, -12.3, -1.0, 0.0, 0.5, 7.0, 20.0, 35.0):
        assert math.isclose(steer2front(front2steer(f)), f, abs_tol=0.02)
    assert steer2front(5000.0) == 35.0


def test_memory_states_by_age_and_distance_driven():
    m = PathMemory(WB, fresh_timeout=0.3, coast_distance=4.0)
    assert m.current(0.0)[0] == "stop"            # no path yet
    m.set_path(straight(), 10.0)
    assert m.current(10.1)[0] == "track"
    assert m.current(10.5)[0] == "coast"          # lane lost: follow the remembered path
    assert m.current(60.0)[0] == "coast"          # parked: time alone never uses up the budget
    for _ in range(30):
        m.advance(1.0, 0.0, 0.1)                  # 3 m driven
    assert m.current(60.0)[0] == "coast"
    for _ in range(11):
        m.advance(1.0, 0.0, 0.1)                  # 4.1 m: budget used up
    assert m.current(60.0)[0] == "stop"
    m.set_path(straight(), 61.0)                  # lane found again
    assert m.current(61.1)[0] == "track"


def test_memory_moves_path_with_the_car_on_a_curve():
    # car drives a left arc of radius R; a path on that arc must stay on it in the new frame
    R = 5.0
    a = np.linspace(0.0, 1.5, 60)
    arc = np.stack((R * np.sin(a), R - R * np.cos(a)), axis=1)  # through the car, curving left
    m = PathMemory(WB, coast_distance=10.0)
    m.set_path(arc, 0.0)
    front = math.atan(WB / R)
    for _ in range(20):
        m.advance(1.0, front, 0.1)                # 2 m along the arc
    _, p, _ = m.current(5.0)
    # the remembered arc, seen from the new pose, still passes through the car heading +x
    d = np.hypot(p[:, 0], p[:, 1])
    k = int(np.argmin(d))
    assert d[k] < 0.05
    t = p[k + 1] - p[k - 1]
    assert abs(math.atan2(t[1], t[0])) < 0.05


def test_path_entirely_behind_returns_none():
    assert pure_pursuit_steer(straight() - [20, 0], 1.0, 5.0, WB, OFF) is None
