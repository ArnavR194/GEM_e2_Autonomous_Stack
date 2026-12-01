"""
Lane mask -> centreline waypoints. No ROS in here so it can be run offline on bag frames.

Pipeline (per frame):
  binary lane mask -> BEV warp -> drop wide blobs (paint is thin) -> BEV pixels in metres ->
  per line: pixels in a band around last frame's arc -> robust circle/line fit (arc_model) ->
  sanity checks -> a line still missing is (re)acquired from the paint segment whose arc lies
  about half a lane width from the car -> smoothing over a few frames ->
  centreline = each line moved half a lane width toward the car (an exact concentric arc) ->
  waypoints every `spacing` m in base_footprint.

Lines are circular arcs in metres rather than polynomials col = f(row): on the ~5 m loops the
paint runs sideways across the BEV, which a row polynomial and a bottom-up window search cannot
follow (track_run_1: the centreline crossed paint in a third of loop frames).

BEV pixel <-> vehicle frame (base_footprint / base_link share x, y):
  forward x = bev_near + (H - row) * Sy
  left    y = (W/2 - col) * Sx
"""
from collections import deque

import cv2
import numpy as np

from . import arc_model as am
from .line_fit import perspective_transform


class ArcTrack:
    """One lane line: moving average of the last n arc fits."""

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=self.n)
        self.misses = 0

    def add(self, g):
        self.hist.append(g)
        self.misses = 0

    def miss(self, max_misses):
        self.misses += 1
        if self.misses > max_misses:
            self.reset()

    def get(self):
        if not self.hist:
            return None
        return am.normalise(np.mean(self.hist, axis=0))


class LaneEstimator:
    def __init__(self, bev_cfg, lane_width=3.5, lane_width_alpha=0.05, lane_width_tol=0.25,
                 smoothing=5, max_misses=10, spacing=0.5, min_ahead=3.0, max_ahead=10.0,
                 band=0.4, min_radius=2.5, max_heading_deg=60.0, extrapolate=1.5, fit_range=8.0):
        """
        bev_cfg: dict loaded from bev_config.json
        lane_width: tape-measured prior (m); refined by EMA when both lines are seen
        lane_width_alpha: EMA weight of a new lane-width measurement
        lane_width_tol: reject width measurements more than this fraction away from the prior
        smoothing: frames averaged per line
        max_misses: frames a line may be missing before its history is dropped
        spacing, min_ahead, max_ahead: waypoint sampling (m, forward of base_footprint)
        band: half-width (m) of the search band around last frame's line
        min_radius: tighter fits are rejected (track_run_1 loops: inner line ~3.5 m, outer ~7 m)
        max_heading_deg: a line at more than this angle to the car beside it is rejected
        extrapolate: waypoints may extend this far (m) beyond the farthest paint actually seen
        fit_range: only paint up to this far ahead (m) is fitted. One arc cannot follow a
            straight that turns into a loop over the whole BEV, and the controller only looks
            ~4-8 m ahead; the far BEV is also where buildings and cones show up.
        """
        self.src = np.float32(bev_cfg["src"])
        self.bev_h, self.bev_w = bev_cfg["bev_img_dim"]
        self.Sy, self.Sx = bev_cfg["unit_conversion_factor"]
        self.near = bev_cfg["bev_near"]

        self.lane_width_prior = lane_width
        self.lane_width = lane_width
        self.lane_width_alpha = lane_width_alpha
        self.lane_width_tol = lane_width_tol
        self.max_misses = max_misses
        self.spacing = spacing
        self.min_ahead = min_ahead
        self.max_ahead = max_ahead
        self.band = band
        self.max_curv = 1.0 / (2 * min_radius)  # |A| = 1 / (2R)
        self.max_heading = np.radians(max_heading_deg)
        self.extrapolate = extrapolate
        self.fit_range = fit_range

        self.left = ArcTrack(smoothing)
        self.right = ArcTrack(smoothing)

        self.M = None
        self.Minv = None
        # opening with this kernel keeps only blobs wider than ~25 cm (paint is ~10 cm)
        self._wide_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # ---- unit conversion ------------------------------------------------------------------
    def px_to_m(self, col, row):
        x = self.near + (self.bev_h - np.asarray(row)) * self.Sy
        y = (self.bev_w / 2 - np.asarray(col)) * self.Sx
        return x, y

    def m_to_row(self, x):
        return self.bev_h - (np.asarray(x) - self.near) / self.Sy

    def m_to_px(self, pts):
        """(N, 2) metres -> (N, 2) BEV (col, row)."""
        return np.stack((self.bev_w / 2 - pts[:, 1] / self.Sx, self.m_to_row(pts[:, 0])), axis=1)

    @staticmethod
    def _nearest(a, b):
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        return d.min(axis=1), d.argmin(axis=1)

    # ---- main entry point -----------------------------------------------------------------
    def update(self, mask):
        """
        mask: binary lane mask in camera image space ({0,1} or {0,255})
        Returns dict with
          'waypoints': (N, 2) array of (x fwd, y left) in metres, or None if the lane is lost
          'left_fit', 'right_fit', 'center_fit': BEV-pixel polylines (N, 2) (col, row), or None
          'binary_warped', 'ret', 'Minv', 'lane_width', 'mode', 'diag' for debugging
        """
        binary_warped, self.M, self.Minv = perspective_transform(
            mask, self.src, (self.bev_h, self.bev_w))
        thin = (binary_warped > 0).astype(np.uint8)
        wide = cv2.dilate(cv2.morphologyEx(thin, cv2.MORPH_OPEN, self._wide_kernel),
                          np.ones((5, 5), np.uint8))
        thin[wide > 0] = 0
        thin[:max(0, int(self.m_to_row(self.fit_range)))] = 0

        nzy, nzx = thin.nonzero()
        pts = np.stack(self.px_to_m(nzx, nzy), axis=1) if len(nzx) else np.zeros((0, 2))
        diag = {"n_left": 0, "n_right": 0, "far_left": None, "far_right": None, "rejected": []}

        prev = {"left": self.left.get(), "right": self.right.get()}
        inds = self._associate(pts, prev)

        fits = {}
        for side in ("left", "right"):
            idx = inds[side]
            if len(idx) == 0:
                continue
            g, keep = am.robust_fit(pts[idx])
            if g is None:
                diag["rejected"].append(f"fit_{side}")
                continue
            reason = self._check_line(g, side)
            if reason:
                diag["rejected"].append(f"{reason}_{side}")
                # the tracked line is no longer a plausible boundary: drop its history so it is
                # re-acquired below instead of searched for around a bad prior
                (self.left if side == "left" else self.right).reset()
                continue
            fits[side] = (g, idx[keep])

        missing = [side for side in ("left", "right") if side not in fits]
        if missing and len(pts):
            self._acquire(thin, nzy, nzx, pts, missing, fits, diag)
        if not fits and not len(pts):
            diag["rejected"].append("no_fit")

        if "left" in fits and "right" in fits:
            reason = self._check_pair(fits["left"][0], fits["right"][0])
            if reason:
                diag["rejected"].append(reason)
                drop = self._worse_of_pair(fits, prev)
                del fits[drop]

        if "left" in fits and "right" in fits:
            # measured where the paint is seen (3-6 m), not extrapolated back to the car: a
            # small BEV pitch error makes the lines converge/diverge slightly with distance
            pl, _ = am.sample(fits["left"][0], s_max=self.near + 4.0)
            pl = pl[(pl[:, 0] >= self.near) & (pl[:, 0] <= self.near + 3.0)]
            width = (float(np.median(np.abs(am.signed_distance(fits["right"][0], pl))))
                     if len(pl) else np.inf)
            if abs(width - self.lane_width_prior) <= self.lane_width_tol * self.lane_width_prior:
                self.lane_width += self.lane_width_alpha * (width - self.lane_width)

        far = {}
        for side, track in (("left", self.left), ("right", self.right)):
            if side in fits:
                g, used = fits[side]
                track.add(g)
                diag[f"n_{side}"] = len(used)
                far[side] = float(pts[used, 0].max())
                diag[f"far_{side}"] = far[side]
            else:
                track.miss(self.max_misses)

        # bridge 1-2 frame gaps (dashed paint, glare) with the smoothed history only
        MAX_COAST = 2
        sm = {side: track.get() if (side in fits or track.misses <= MAX_COAST) else None
              for side, track in (("left", self.left), ("right", self.right))}

        x_cap = (min(far.values()) if far else self.max_ahead) + self.extrapolate

        out = {
            "left_fit": None, "right_fit": None, "center_fit": None,
            "binary_warped": binary_warped, "ret": self._ret(nzx, nzy, fits),
            "Minv": self.Minv, "lane_width": self.lane_width, "waypoints": None, "mode": "lost",
            "diag": diag,
        }
        lines = {side: am.sample(g, s_max=self.max_ahead + 6.0) for side, g in sm.items() if g is not None}
        for side, (p, _) in lines.items():
            out[f"{side}_fit"] = self._to_px(p)
        if not lines:
            return out

        half = self.lane_width / 2
        centres = [p - half * n for p, n in lines.values()]  # move toward the car side
        if len(centres) == 2:
            out["mode"] = "both"
            a, b = centres
            _, j = self._nearest(a, b)
            centre = 0.5 * (a + b[j])
        else:
            out["mode"] = next(iter(lines))
            centre = centres[0]
        out["center_fit"] = self._to_px(centre)
        out["waypoints"] = self._sample_center(centre[:, 0], centre[:, 1], x_cap)
        return out

    # ---- association ----------------------------------------------------------------------
    def _associate(self, pts, prev):
        """Pixel indices for each line: a band around last frame's arc (or, for a line not
        tracked, around the tracked one offset by a lane width)."""
        cand = {}
        w = self.lane_width
        for side, other in (("left", "right"), ("right", "left")):
            if prev[side] is not None:
                cand[side] = prev[side]
            elif prev[other] is not None:
                # the missing line should be one lane width further across, concentric
                cand[side] = am.offset(prev[other], w)
        inds = {"left": np.array([], int), "right": np.array([], int)}
        if not cand or len(pts) == 0:
            return inds
        dist = {side: np.abs(am.signed_distance(g, pts)) for side, g in cand.items() if g is not None}
        for side, d in dist.items():
            band = self.band * (1 + 0.5 * min((self.left if side == "left" else self.right).misses, 4))
            sel = d < band
            other = "right" if side == "left" else "left"
            if other in dist:
                sel &= d <= dist[other]  # a pixel belongs to the nearer predicted line
            inds[side] = np.nonzero(sel)[0]
        return inds

    def _acquire(self, thin, nzy, nzx, pts, missing, fits, diag, max_segments=8, min_px=60):
        """
        Find missing lines without a prior, in any orientation: fit an arc to each of the largest
        paint segments, keep those that pass the line checks for a missing side (and pair up
        with a line already found), take the one nearest half a lane width from the car, then
        refit on every paint pixel in a band around it so dashes and gaps are joined.
        """
        n, lab = cv2.connectedComponents(thin, connectivity=8)
        labels = lab[nzy, nzx]
        counts = np.bincount(labels, minlength=n)
        counts[0] = 0
        taken = np.zeros(len(pts), bool)
        for g, used in fits.values():
            taken[used] = True
        segs = [k for k in np.argsort(counts)[::-1][:max_segments] if counts[k] >= min_px]
        arcs = []
        for k in segs:
            idx = np.nonzero((labels == k) & ~taken)[0]
            g, _ = am.robust_fit(pts[idx])
            if g is not None:
                arcs.append(g)
        for side in missing:
            best, best_err = None, np.inf
            for g in arcs:
                if self._check_line(g, side):
                    continue
                other = "right" if side == "left" else "left"
                if other in fits:
                    pair = (g, fits[other][0]) if side == "left" else (fits[other][0], g)
                    if self._check_pair(*pair):
                        continue
                err = abs(am.foot_point(g)[1] - self.lane_width / 2)
                if err < best_err:
                    best, best_err = g, err
            if best is None:
                continue
            idx = np.nonzero((np.abs(am.signed_distance(best, pts)) < self.band) & ~taken)[0]
            g, keep = am.robust_fit(pts[idx])
            if g is None or self._check_line(g, side):
                continue
            fits[side] = (g, idx[keep])
            taken[idx[keep]] = True
            diag["rejected"].append(f"acquired_{side}")  # informational: not from the tracker

    # ---- sanity checks --------------------------------------------------------------------
    def _check_line(self, g, side):
        """'' if this arc can be our lane's `side` line, else a short reason."""
        if abs(g[0]) > self.max_curv:
            return "tight"
        foot, d = am.foot_point(g)
        # which side of the car the line passes; it must be on its own side, roughly half a lane
        # width away. Closer than 0.2 w (~0.7 m, the car's half-width) the car is driving over
        # it: then it is not this lane's boundary (track_run_1 2060-2100: the driver cut across
        # the loop line), and offsetting it would put the centreline beside the car. Farther than
        # 0.72 w it is the next lane's line.
        #
        # The distance to the car comes from extrapolating the arc back from the BEV (>= 3 m
        # ahead). That is exact on a loop but not where a straight turns into one: the arc fitted
        # ahead curves back through the car while the paint beside it is still straight
        # (track_run_1 ~715). There the tangent at the BEV's near edge, extended back, is the
        # better estimate; paint the car is really driving over is close by both measures.
        sgn = 1.0 if (foot[1] >= 0) == (side == "left") else -1.0
        lateral = sgn * d
        p, nrm = am.sample(g, s_max=self.near + 3.0)
        ahead = np.nonzero(p[:, 0] >= self.near)[0]
        if len(ahead):
            k = ahead[0]
            d_tangent = abs(float(nrm[k] @ p[k]))  # distance from the car to that tangent line
            lateral_low = sgn * max(d, d_tangent)
        else:
            lateral_low = lateral
        if not (lateral_low >= 0.2 * self.lane_width and lateral <= 0.72 * self.lane_width):
            return "own"
        n = am.normal(g, foot[None])[0]
        heading = abs(np.arctan2(n[0], abs(n[1])))  # tangent angle vs the car's x axis
        if heading > self.max_heading:
            return "heading"
        return ""

    def _check_pair(self, gl, gr):
        """'' if left and right look like the two sides of one lane, else a reason."""
        fl, dl = am.foot_point(gl)
        fr, dr = am.foot_point(gr)
        if fl[1] <= fr[1]:
            return "pair_crossed"
        width = dl + dr
        if not 0.65 * self.lane_width <= width <= 1.35 * self.lane_width:
            return "pair_width"
        # the centrelines implied by each line must agree a few metres ahead
        pl, nl = am.sample(gl, s_max=self.max_ahead)
        pr, nr = am.sample(gr, s_max=self.max_ahead)
        cl, cr = pl - 0.5 * width * nl, pr - 0.5 * width * nr
        d, _ = self._nearest(cl[(cl[:, 0] >= self.near) & (cl[:, 0] <= self.max_ahead)], cr)
        if len(d) and np.median(d) > 0.6:
            return "pair_shape"
        return ""

    def _worse_of_pair(self, fits, prev):
        """Side to drop when the pair is implausible: the one that moved most since last frame."""
        err = {}
        for side, (g, used) in fits.items():
            if prev[side] is not None:
                p, _ = am.sample(g, s_max=self.max_ahead)
                err[side] = float(np.median(np.abs(am.signed_distance(prev[side], p))))
            else:
                err[side] = 1e3 - len(used)  # cold start: keep the better supported line
        return max(err, key=err.get)

    # ---- output helpers -------------------------------------------------------------------
    def _to_px(self, p):
        keep = (p[:, 0] >= self.near - 1.0) & (p[:, 0] <= self.near + self.bev_h * self.Sy + 1.0)
        return self.m_to_px(p[keep]) if keep.sum() >= 2 else None

    @staticmethod
    def _ret(nzx, nzy, fits):
        """bev_viz-compatible dict: which BEV pixels each line used."""
        empty = np.array([], int)
        return {
            "nonzerox": nzx, "nonzeroy": nzy,
            "left_lane_inds": fits["left"][1] if "left" in fits else empty,
            "right_lane_inds": fits["right"][1] if "right" in fits else empty,
        }

    def _sample_center(self, x, y, x_cap=None):
        """Resample a dense centreline to waypoints `spacing` m apart (arc length), within range."""
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate(([0.0], np.cumsum(seg)))
        s_new = np.arange(0.0, s[-1], self.spacing)
        xs, ys = np.interp(s_new, s, x), np.interp(s_new, s, y)
        hi = self.max_ahead if x_cap is None else min(self.max_ahead, x_cap)
        keep = (xs >= self.min_ahead - 1e-6) & (xs <= hi + 1e-6)
        if keep.sum() < 2:
            return None
        # stop at the first gap (the centreline left the range and came back, e.g. a loop)
        idx = np.nonzero(keep)[0]
        cut = np.nonzero(np.diff(idx) > 1)[0]
        if len(cut):
            idx = idx[:cut[0] + 1]
        return np.stack((xs[idx], ys[idx]), axis=1) if len(idx) >= 2 else None
