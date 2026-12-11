"""Corridor geometry; runs without ROS: python3 -m pytest test/test_geometry.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from gem_pedestrian_sign_detection.geometry import classify_person, path_lateral_at  # noqa: E402


def test_numpy_inputs_give_json_safe_bools():
    # tf2 returns numpy float64 coordinates; a numpy bool_ in the payload crashed json.dumps
    lo, hi = np.float64(-0.3), np.float64(0.3)
    in_path, near = classify_person(lo, hi, np.float64(0.0), 1.3, 2.0)
    assert type(in_path) is bool and type(near) is bool
    json.dumps({'in_path': in_path, 'relevant': near})


def test_corridor_follows_the_lane_path():
    assert path_lateral_at(None, 8.0) == 0.0
    curve = [(x, 0.1 * x * x) for x in np.arange(3.0, 9.0, 0.5)]
    assert abs(path_lateral_at(curve, 6.0) - 3.6) < 0.05
    c = path_lateral_at(curve, 8.0)
    assert classify_person(c - 0.3, c + 0.3, c, 1.3, 2.0) == (True, True)
    # straight ahead, off the curve
    assert classify_person(-0.3, 0.3, c, 1.3, 2.0) == (False, False)
