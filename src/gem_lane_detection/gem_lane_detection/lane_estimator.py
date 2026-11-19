"""
Lane mask -> centreline waypoints. No ROS in here so it can be run offline on bag frames.

Pipeline (per frame):
  binary lane mask -> BEV warp -> sliding-window lane_fit -> left/right assignment by matching
  the previous frame -> Line smoothing -> centreline (average of both lines, or one line offset by
  half the lane width along its normal) -> waypoints every `spacing` m in base_footprint.

BEV pixel <-> vehicle frame (base_footprint / base_link share x, y):
  forward x = bev_near + (H - row) * Sy
  left    y = (W/2 - col) * Sx
"""
import numpy as np

from .line_fit import Line, lane_fit, perspective_transform

from .line_fit import Line, lane_fit, perspective_transform
from .arc_tracker import ArcLaneTracker, arc_points      # add this line


class LaneEstimator:
    def __init__(self, bev_cfg, lane_width=3.5, lane_width_alpha=0.05, lane_width_tol=0.25,
                 smoothing=5, max_misses=10, spacing=0.5, min_ahead=3.0, max_ahead=10.0):
        """
        bev_cfg: dict loaded from bev_config.json
        lane_width: tape-measured prior (m); refined by EMA when both lines are seen
        lane_width_alpha: EMA weight of a new lane-width measurement
        lane_width_tol: reject width measurements more than this fraction away from the prior
        smoothing: moving-average window of Line (frames)
        max_misses: frames a line may be missing before its history is dropped
        spacing, min_ahead, max_ahead: waypoint sampling (m, forward of base_footprint)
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

        self.left = Line(smoothing)
        self.right = Line(smoothing)

        self.left = Line(smoothing)
        self.right = Line(smoothing)

        self.arc = ArcLaneTracker(x0=self.near, s_max=self.bev_h * self.Sy)   # add this line

        self.M = None
        self.Minv = None

        self.M = None
        self.Minv = None

    # ---- unit conversion ------------------------------------------------------------------
    def px_to_m(self, col, row):
        x = self.near + (self.bev_h - np.asarray(row)) * self.Sy
        y = (self.bev_w / 2 - np.asarray(col)) * self.Sx
        return x, y

    def m_to_row(self, x):
        return self.bev_h - (np.asarray(x) - self.near) / self.Sy

    def _bottom_col(self, fit):
        return float(np.polyval(fit, self.bev_h - 1))

    def _far_x(self, ret, fit):
        """Forward distance (m) of the topmost pixel actually used by this fit."""
        inds = ret["left_lane_inds"] if fit is ret["left_fit"] else ret["right_lane_inds"]
        return float(self.px_to_m(0, ret["nonzeroy"][inds].min())[0])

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
          'left_fit', 'right_fit', 'center_fit': BEV-pixel polynomials (may be None)
          'binary_warped', 'ret', 'Minv', 'lane_width', 'mode', 'diag' for debugging
        """
        binary_warped, self.M, self.Minv = perspective_transform(
            mask, self.src, (self.bev_h, self.bev_w))

        # seed the window search from the smoothed lines of previous frames
        prev_l, prev_r = self.left.get_fit(), self.right.get_fit()
        lane_px = self.lane_width / self.Sx
        left_base = self._bottom_col(prev_l) if prev_l is not None else None
        right_base = self._bottom_col(prev_r) if prev_r is not None else None
        if left_base is None and right_base is not None:
            left_base = right_base - lane_px
        if right_base is None and left_base is not None:
            right_base = left_base + lane_px

        # Keep search radius tight so missing inner paint doesn't reach outside the track
        ret = lane_fit(binary_warped, left_base=left_base, right_base=right_base,
                       base_search=max(0.35 * lane_px, 30))

        diag = {"n_left": 0, "n_right": 0, "far_left": None, "far_right": None, "rejected": []}
        left_fit = ret["left_fit"] if ret else None
        right_fit = ret["right_fit"] if ret else None
        if ret is None:
            diag["rejected"].append("no_fit")
        else:
            diag["n_left"] = len(ret["left_lane_inds"])
            diag["n_right"] = len(ret["right_lane_inds"])

        # 1. Reject massive off-track gray blobs / curbs (real painted lines are < ~3500 px)
        MAX_LINE_PIX = 3800
        if left_fit is not None and diag["n_left"] > MAX_LINE_PIX:
            diag["rejected"].append("blob_left")
            left_fit = None
        if right_fit is not None and diag["n_right"] > MAX_LINE_PIX:
            diag["rejected"].append("blob_right")
            right_fit = None

        # observed extent per fit; keyed by object id so it survives side relabelling
        far = {id(f): self._far_x(ret, f) for f in (left_fit, right_fit) if f is not None}

        # 2. Re-label single-line detections by matching previous frame's side
        left_fit, right_fit = self._assign_sides(left_fit, right_fit)

        # 3. Reject lines outside ego-lane bounds and immediately reset history so noise isn't seeded
        for side, fit in (("left", left_fit), ("right", right_fit)):
            if fit is not None and not self._in_own_lane(fit, side):
                diag["rejected"].append(f"own_{side}")
                (self.left if side == "left" else self.right).reset()
                if side == "left":
                    left_fit = None
                else:
                    right_fit = None

        # 4. Pair check: if lines cross/diverge, keep the one closest to its geometric prior
        if left_fit is not None and right_fit is not None:
            x_common = min(far[id(left_fit)], far[id(right_fit)])
            if not self._plausible_pair(left_fit, right_fit, x_common):
                diag["rejected"].append("pair")
                exp_l = self._bottom_col(prev_l) if prev_l is not None else (self.bev_w / 2 - 0.5 * lane_px)
                exp_r = self._bottom_col(prev_r) if prev_r is not None else (self.bev_w / 2 + 0.5 * lane_px)
                err_l = abs(self._bottom_col(left_fit) - exp_l)
                err_r = abs(self._bottom_col(right_fit) - exp_r)
                if err_l <= err_r:
                    right_fit = None
                else:
                    left_fit = None

        far_l = far.get(id(left_fit)) if left_fit is not None else None
        far_r = far.get(id(right_fit)) if right_fit is not None else None
        seen = [f for f in (far_l, far_r) if f is not None]
        x_cap = min(seen) + 0.5 if seen else None
        diag["far_left"], diag["far_right"] = far_l, far_r

        if left_fit is not None and right_fit is not None:
            self._update_lane_width(left_fit, right_fit, x_cap)

        for line, fit in ((self.left, left_fit), (self.right, right_fit)):
            if fit is not None:
                line.add_fit(fit)
            else:
                line.miss(self.max_misses)

        # 5. Bridge 1-2 frame dashed-line gaps using smoothed history without holding onto stale tracks
        MAX_COAST = 2
        sm_l = self.left.get_fit() if (left_fit is not None or self.left.misses <= MAX_COAST) else None
        sm_r = self.right.get_fit() if (right_fit is not None or self.right.misses <= MAX_COAST) else None

        if x_cap is None and (sm_l is not None or sm_r is not None):
            x_cap = self.max_ahead

        out = {
            "left_fit": sm_l, "right_fit": sm_r, "center_fit": None,
            "binary_warped": binary_warped, "ret": ret, "Minv": self.Minv,
            "lane_width": self.lane_width, "waypoints": None, "mode": "lost",
            "diag": diag,
        }
        if sm_l is not None and sm_r is not None:
            out["mode"] = "both"
            out["center_fit"] = (sm_l + sm_r) / 2  # debug drawing only
            out["waypoints"] = self._sample_center(*self._center_from_both(sm_l, sm_r, x_cap), x_cap)
        elif sm_l is not None or sm_r is not None:
            out["mode"] = "left" if sm_l is not None else "right"
            fit = sm_l if sm_l is not None else sm_r
            out["waypoints"] = self._sample_center(*self._offset_line(fit, sm_l is not None, x_cap), x_cap)
        out["source"] = "legacy"
        rows, cols = np.nonzero(binary_warped)
        P = np.stack(self.px_to_m(cols, rows), axis=1)
        legacy_mode, legacy_wp = out["mode"], out["waypoints"]
        arc = self.arc.update(P, self.lane_width)
        if arc is not None:
            s = np.arange(0.0, arc["s_end"], 0.1)
            xy = arc_points(arc["params"], self.near, s)
            wp = self._sample_center(xy[:, 0], xy[:, 1], x_cap=xy[-1, 0])
            if wp is not None:
                out.update(waypoints=wp, mode=arc["mode"], source="arc", arc=arc, legacy_waypoints=legacy_wp)
                w = arc["width_meas"]
                if w is not None and abs(w - self.lane_width_prior) <= self.lane_width_tol * self.lane_width_prior:
                    self.lane_width += self.lane_width_alpha * (w - self.lane_width)
        elif legacy_mode == "both" and legacy_wp is not None and self.arc.params is None:
            self.arc.init_from_points(legacy_wp)       # lock on only from a two-line frame
        return out

    # ---- helpers --------------------------------------------------------------------------
    def _assign_sides(self, left_fit, right_fit):
        """
        Never let a single-line detection jump across the vehicle centerline
        and overwrite the opposite side's history.
        """
        if (left_fit is None) == (right_fit is None):
            return left_fit, right_fit

        fit = left_fit if left_fit is not None else right_fit
        col = self._bottom_col(fit)
        mid = self.bev_w / 2.0

        # Check lateral position at bottom of BEV (positive y = left of car, negative y = right of car)
        _, y_m = self.px_to_m(col, float(self.bev_h - 1))

        prev_l, prev_r = self.left.get_fit(), self.right.get_fit()
        dl = abs(col - self._bottom_col(prev_l)) if prev_l is not None else float("inf")
        dr = abs(col - self._bottom_col(prev_r)) if prev_r is not None else float("inf")
        tol = 0.35 * (self.lane_width / self.Sx)

        if dl < tol and dl < dr and y_m > -0.25 * self.lane_width:
            return fit, None
        if dr < tol and dr < dl and y_m < 0.25 * self.lane_width:
            return None, fit

        # Cold-start / no prior: assign strictly by which side of the vehicle center it lies on
        if y_m >= 0.0:
            return fit, None
        return None, fit
    def _in_own_lane(self, fit, side, inside=0.25, outside=0.72):
        """
        Car center to lane line is ~0.50 lane widths when centered.
        inside=0.25 allows crossing up to 0.25w over the line;
        outside=0.72 blocks parallel curbs/gray objects outside the track (~0.85w - 1.2w+).
        """
        eval_row = max(0.0, float(self.m_to_row(self.near + 0.5)))
        slope = abs(2 * fit[0] * eval_row + fit[1])
        if slope > 1.2:
            return True
        _, y_left = self.px_to_m(float(np.polyval(fit, eval_row)), eval_row)
        offset = y_left if side == "left" else -y_left
        return -inside * self.lane_width <= offset <= outside * self.lane_width

    def _fit_points(self, fit, step=0.1, x_max=None):
        """Dense (x fwd, y left) samples of a BEV polynomial, from the BEV's near edge outwards."""
        top = self.max_ahead + 1.0 if x_max is None else min(max(x_max, self.near + 0.5), self.max_ahead + 1.0)
        xs = np.arange(self.near, top + 1e-6, step)
        rows = self.m_to_row(xs)
        return self.px_to_m(np.polyval(fit, rows), rows)

    def _pair_widths(self, left_fit, right_fit, x_max):
        """Distance from each point on the left line to the nearest point on the right line (m)."""
        l = np.stack(self._fit_points(left_fit, x_max=x_max), axis=1)
        r = np.stack(self._fit_points(right_fit, x_max=x_max), axis=1)
        return self._nearest(l, r)[0]

    def _plausible_pair(self, left_fit, right_fit, x_max, lo=0.65, hi=1.35):
        """Compare lateral y-separation at matching forward x-coordinates."""
        if self._bottom_col(right_fit) <= self._bottom_col(left_fit):  # crossed (col 0 = left)
            return False
        top = min(max(x_max, self.near + 1.0), self.max_ahead)
        xs = np.arange(self.near, top + 1e-6, 0.25)
        rows = self.m_to_row(xs)
        _, yl = self.px_to_m(np.polyval(left_fit, rows), rows)
        _, yr = self.px_to_m(np.polyval(right_fit, rows), rows)
        widths = yl - yr
        p10, p90 = np.percentile(widths, [10, 90])
        return bool(p10 > lo * self.lane_width and p90 < hi * self.lane_width)
        
    def _update_lane_width(self, left_fit, right_fit, x_max):
        width = float(np.median(self._pair_widths(left_fit, right_fit, min(self.near + 4.0, x_max))))
        if abs(width - self.lane_width_prior) <= self.lane_width_tol * self.lane_width_prior:
            self.lane_width += self.lane_width_alpha * (width - self.lane_width)

    def _offset_line(self, fit, is_left, x_max=None):
        """Shift a single lane line by half the lane width along its normal toward the centre."""
        x, y = self._fit_points(fit, x_max=x_max)
        dx, dy = np.gradient(x), np.gradient(y)
        norm = np.hypot(dx, dy)
        # unit normal pointing to the right of the direction of travel: (dy, -dx)
        nx, ny = dy / norm, -dx / norm
        sign = 1.0 if is_left else -1.0
        half = self.lane_width / 2
        return x + sign * half * nx, y + sign * half * ny

    def _center_from_both(self, fl, fr, x_max):
        """Offset each line inward by half a width and average."""
        xl, yl = self._offset_line(fl, True, x_max)
        xr, yr = self._offset_line(fr, False, x_max)
        _, j = self._nearest(np.stack((xl, yl), 1), np.stack((xr, yr), 1))
        return 0.5 * (xl + xr[j]), 0.5 * (yl + yr[j])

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
        return np.stack((xs[keep], ys[keep]), axis=1)