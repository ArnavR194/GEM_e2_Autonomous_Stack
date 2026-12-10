"""Corridor geometry for pedestrians. No ROS imports, so it can be tested on its own."""

import numpy as np


def path_lateral_at(path_xy, forward_m, max_slope=1.0):
    """
    Lateral offset (m, + left, base_link) of the planned lane path `forward_m` ahead.

    The car is at the origin and pure pursuit steers it onto the path, so the corridor starts at
    (0, 0) and follows /lane/path from there. Past the end of the path it continues along the
    last segment, at most `max_slope` sideways per metre. No path: straight ahead (0).
    """
    if path_xy is None:
        return 0.0
    pts = [(0.0, 0.0)]
    for x, y in np.asarray(path_xy, float):
        if x > pts[-1][0] + 1e-3:          # keep it a function of x (np.interp needs that)
            pts.append((float(x), float(y)))
    if len(pts) < 2:
        return 0.0
    pts = np.asarray(pts)
    if forward_m <= pts[-1, 0]:
        return float(np.interp(forward_m, pts[:, 0], pts[:, 1]))
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    slope = float(np.clip((y1 - y0) / (x1 - x0), -max_slope, max_slope))
    return float(y1 + slope * (forward_m - x1))


def classify_person(lat_min, lat_max, center, half_width, near_margin):
    """
    A person's lateral extent [lat_min, lat_max] against the corridor centred on `center`.
    -> (in_path, near_path): in_path if any part overlaps +-half_width, near_path if any part is
    within half_width + near_margin (on the route or waiting beside it to cross).
    """
    lo, hi = lat_min - center, lat_max - center
    in_path = hi > -half_width and lo < half_width
    reach = half_width + near_margin
    near_path = hi > -reach and lo < reach
    # plain bools: TF hands back numpy floats, and a numpy bool_ in the JSON payload
    # crashed the node
    return bool(in_path), bool(near_path)
