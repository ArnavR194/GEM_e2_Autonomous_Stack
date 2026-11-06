import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_detection.line_fit import lane_fit  # noqa: E402

H, W = 480, 400  # BEV size from config/bev_config.json


def bev_with_lines(cols_widths):
    m = np.zeros((H, W), np.uint8)
    for col, width in cols_widths:
        m[:, col - width // 2:col + width // 2 + 1] = 255
    return m


def test_cold_start_picks_nearest_lines_not_strongest():
    # regression (track_run_1 frame 0): a thick neighbouring-lane edge line on the far left used to
    # win the left-half histogram, so the tracker locked onto the wrong lane
    mask = bev_with_lines([(40, 9), (130, 3), (270, 3)])
    ret = lane_fit(mask)
    assert abs(np.polyval(ret["left_fit"], H - 1) - 130) < 3
    assert abs(np.polyval(ret["right_fit"], H - 1) - 270) < 3


def test_single_line_is_returned():
    ret = lane_fit(bev_with_lines([(270, 3)]))
    assert ret["left_fit"] is None
    assert abs(np.polyval(ret["right_fit"], H - 1) - 270) < 3


def test_empty_mask_returns_none():
    assert lane_fit(np.zeros((H, W), np.uint8)) is None
