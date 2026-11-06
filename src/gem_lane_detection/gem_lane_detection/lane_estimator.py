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

    # ---- main entry point -----------------------------------------------------------------
    def update(self, mask):
        """
        mask: binary lane mask in camera image space ({0,1} or {0,255})
        Returns dict with
          'waypoints': (N, 2) array of (x fwd, y left) in metres, or None if the lane is lost
          'left_fit', 'right_fit', 'center_fit': BEV-pixel polynomials (may be None)
          'binary_warped', 'ret', 'Minv', 'lane_width', 'mode' for debugging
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
        # cold start (both None): lane_fit searches the left / right halves of the BEV
        ret = lane_fit(binary_warped, left_base=left_base, right_base=right_base,
                       base_search=max(0.35 * lane_px, 30))

        left_fit = ret["left_fit"] if ret else None
        right_fit = ret["right_fit"] if ret else None
        if left_fit is not None and right_fit is not None and not self._plausible_pair(left_fit, right_fit):
            # lines cross or diverge: keep the one backed by more pixels
            if len(ret["left_lane_inds"]) >= len(ret["right_lane_inds"]):
                right_fit = None
            else:
                left_fit = None
        left_fit, right_fit = self._assign_sides(left_fit, right_fit)

        # the car is in its lane, so its left line is on its left within about a lane width (and
        # likewise right). Anything else belongs to a neighbouring lane: drop it and forget its
        # history so the next search is not seeded there.
        for side, fit in (("left", left_fit), ("right", right_fit)):
            if fit is not None and not self._in_own_lane(fit, side):
                (self.left if side == "left" else self.right).reset()
                if side == "left":
                    left_fit = None
                else:
                    right_fit = None

        if left_fit is not None and right_fit is not None:
            self._update_lane_width(left_fit, right_fit)

        for line, fit in ((self.left, left_fit), (self.right, right_fit)):
            if fit is not None:
                line.add_fit(fit)
            else:
                line.miss(self.max_misses)

        # only trust a line for steering if it was seen in this frame
        sm_l = self.left.get_fit() if left_fit is not None else None
        sm_r = self.right.get_fit() if right_fit is not None else None

        out = {
            "left_fit": sm_l, "right_fit": sm_r, "center_fit": None,
            "binary_warped": binary_warped, "ret": ret, "Minv": self.Minv,
            "lane_width": self.lane_width, "waypoints": None, "mode": "lost",
        }
        if sm_l is not None and sm_r is not None:
            out["mode"] = "both"
            out["center_fit"] = (sm_l + sm_r) / 2
            out["waypoints"] = self._sample_center(*self._fit_points(out["center_fit"]))
        elif sm_l is not None or sm_r is not None:
            out["mode"] = "left" if sm_l is not None else "right"
            x, y = self._offset_line(sm_l if sm_l is not None else sm_r, is_left=sm_l is not None)
            out["waypoints"] = self._sample_center(x, y)
        return out

    # ---- helpers --------------------------------------------------------------------------
    def _assign_sides(self, left_fit, right_fit):
        """
        lane_fit labels lines by where its search started. When only one line was found,
        re-label it by matching the bottom column to the previous frame's lines.
        """
        if (left_fit is None) == (right_fit is None):
            return left_fit, right_fit
        fit = left_fit if left_fit is not None else right_fit
        col = self._bottom_col(fit)
        prev_l, prev_r = self.left.get_fit(), self.right.get_fit()
        d_l = abs(col - self._bottom_col(prev_l)) if prev_l is not None else np.inf
        d_r = abs(col - self._bottom_col(prev_r)) if prev_r is not None else np.inf
        if np.isinf(d_l) and np.isinf(d_r):
            # no history: a line left of the car's centre is the left line
            is_left = col < self.bev_w / 2
        else:
            is_left = d_l < d_r
        return (fit, None) if is_left else (None, fit)

    def _in_own_lane(self, fit, side, inside=0.15, outside=0.85):
        """
        Lateral offset of the line at the BEV's near edge, measured outward from the car's centre
        line, must be within [-inside, outside] lane widths. Allows the car to sit up to ~0.35 lane
        widths off-centre (or on the line) without accepting the neighbouring lane's lines.
        """
        _, y_left = self.px_to_m(self._bottom_col(fit), self.bev_h - 1)
        offset = y_left if side == "left" else -y_left
        return -inside * self.lane_width <= offset <= outside * self.lane_width

    def _plausible_pair(self, left_fit, right_fit, lo=0.5, hi=1.6):
        """Both lines must stay roughly a lane width apart over the waypoint range."""
        rows = self.m_to_row(np.linspace(self.near, self.max_ahead, 10))
        width = (np.polyval(right_fit, rows) - np.polyval(left_fit, rows)) * self.Sx
        return bool(np.all(width > lo * self.lane_width) and np.all(width < hi * self.lane_width))

    def _update_lane_width(self, left_fit, right_fit):
        rows = self.m_to_row(np.linspace(self.near, min(self.near + 4.0, self.max_ahead), 10))
        width = np.median(np.polyval(right_fit, rows) - np.polyval(left_fit, rows)) * self.Sx
        if abs(width - self.lane_width_prior) <= self.lane_width_tol * self.lane_width_prior:
            self.lane_width += self.lane_width_alpha * (width - self.lane_width)

    def _fit_points(self, fit, step=0.1):
        """Dense (x fwd, y left) samples of a BEV polynomial, from the BEV's near edge outwards."""
        xs = np.arange(self.near, max(self.max_ahead, self.near) + 1.0 + 1e-6, step)
        cols = np.polyval(fit, self.m_to_row(xs))
        return self.px_to_m(cols, self.m_to_row(xs))

    def _offset_line(self, fit, is_left):
        """Shift a single lane line by half the lane width along its normal toward the centre."""
        x, y = self._fit_points(fit)
        dx, dy = np.gradient(x), np.gradient(y)
        norm = np.hypot(dx, dy)
        # unit normal pointing to the right of the direction of travel: (dy, -dx)
        nx, ny = dy / norm, -dx / norm
        sign = 1.0 if is_left else -1.0
        half = self.lane_width / 2
        return x + sign * half * nx, y + sign * half * ny

    def _sample_center(self, x, y):
        """Resample a dense centreline to waypoints `spacing` m apart (arc length), within range."""
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate(([0.0], np.cumsum(seg)))
        s_new = np.arange(0.0, s[-1], self.spacing)
        xs, ys = np.interp(s_new, s, x), np.interp(s_new, s, y)
        keep = (xs >= self.min_ahead - 1e-6) & (xs <= self.max_ahead + 1e-6)
        if keep.sum() < 2:
            return None
        return np.stack((xs[keep], ys[keep]), axis=1)
