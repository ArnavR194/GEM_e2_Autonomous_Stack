"""Constant-curvature lane tracker in vehicle coordinates (metres)."""
import numpy as np
from scipy.optimize import least_squares


def arc_lateral(P, params, x0):
    """Signed lateral distance (m, left +) of points P (N,2) from the arc, and the arc length s of each foot."""
    y0, th0, k = params
    dx, dy = P[:, 0] - x0, P[:, 1] - y0
    c, sn = np.cos(th0), np.sin(th0)
    u = dx * c + dy * sn
    v = -dx * sn + dy * c
    lat = (2 * v - k * (u * u + v * v)) / (1 + np.sqrt((k * u) ** 2 + (k * v - 1) ** 2))
    big = abs(k) > 1e-6
    s = np.where(big, np.arctan2(k * u, 1 - k * v) / (k if big else 1.0), u)
    return lat, s


def arc_points(params, x0, s):
    """Centreline points at arc lengths s."""
    y0, th0, k = params
    a = k * s
    us = s * np.sinc(a / np.pi)
    vs = s * (a / 2) * np.sinc(a / (2 * np.pi)) ** 2
    c, sn = np.cos(th0), np.sin(th0)
    return np.stack((x0 + us * c - vs * sn, y0 + us * sn + vs * c), axis=1)


class ArcLaneTracker:
    def __init__(self, x0, s_max=12.0, gate=0.6, inlier=0.15, min_side_px=250, max_misses=5,
                 alpha=0.6, max_jump=(0.4, 0.25, 0.15), max_pixels=1500):
        self.x0, self.s_max, self.gate, self.inlier = x0, s_max, gate, inlier
        self.min_side_px, self.max_misses, self.alpha = min_side_px, max_misses, alpha
        self.max_jump, self.max_pixels = np.array(max_jump), max_pixels
        self.params, self.misses = None, 0

    def reset(self):
        self.params, self.misses = None, 0

    def init_from_points(self, pts):
        """Start the track from a centreline polyline (the legacy pipeline's waypoints)."""
        if pts is None:
            return False
        pts = np.asarray(pts, float)
        if pts.ndim != 2 or len(pts) < 4:
            return False
        pts = np.asarray(pts, float)
        if len(pts) < 4:
            return False
        d = pts[2] - pts[0]
        p0 = np.array([pts[0, 1], np.arctan2(d[1], d[0]), 0.0])
        sol = least_squares(lambda p: arc_lateral(pts, p, self.x0)[0], p0, loss="soft_l1", f_scale=0.1)
        self.params, self.misses = sol.x, 0
        return True

    def _miss(self):
        self.misses += 1
        if self.misses > self.max_misses:
            self.reset()
        return None

    def update(self, P, width):
        """P: (N,2) mask pixels in metres (x fwd, y left). Returns a dict, or None if this frame is rejected."""
        if self.params is None:
            return None
        if len(P) == 0:
            return self._miss()
        prior = self.params
        p = prior.copy()
        for _ in range(2):                       # fit, re-gate around the new arc, fit again
            lat, s = arc_lateral(P, p, self.x0)
            side = np.where(lat >= 0, 1.0, -1.0)
            idx = np.nonzero((np.abs(lat - side * width / 2) < self.gate)
                             & (s > -0.5) & (s < self.s_max))[0]
            if len(idx) < self.min_side_px:
                return self._miss()
            if len(idx) > self.max_pixels:
                idx = idx[:: len(idx) // self.max_pixels]
            Q, sg = P[idx], side[idx]
            p = least_squares(lambda q: arc_lateral(Q, q, self.x0)[0] - sg * width / 2, p,
                              loss="soft_l1", f_scale=0.1).x

        lat, s = arc_lateral(P, p, self.x0)
        side = np.where(lat >= 0, 1.0, -1.0)
        inl = (np.abs(lat - side * width / 2) < self.inlier) & (s > -0.5) & (s < self.s_max)
        n_l, n_r = int((inl & (side > 0)).sum()), int((inl & (side < 0)).sum())
        ok_l, ok_r = n_l >= self.min_side_px, n_r >= self.min_side_px
        if not (ok_l or ok_r):
            return self._miss()
        if np.any(np.abs(p - prior) > self.max_jump) or abs(p[0]) > 0.6 * width:
            return self._miss()                  # implausible jump, or centreline far from the car

        self.params, self.misses = prior + self.alpha * (p - prior), 0
        w_meas = None
        if ok_l and ok_r:
            w_meas = float(np.median(lat[inl & (side > 0)]) - np.median(lat[inl & (side < 0)]))
        return {"params": self.params.copy(), "n_left": n_l, "n_right": n_r, "width_meas": w_meas,
                "mode": "both" if ok_l and ok_r else ("left" if ok_l else "right"),
                "s_end": min(float(np.percentile(s[inl], 95)) + 0.5, self.s_max)}
