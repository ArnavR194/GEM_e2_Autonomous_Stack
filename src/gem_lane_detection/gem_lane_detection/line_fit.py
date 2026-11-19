"""
Sliding-window lane fitting in the bird's-eye view (BEV).

Ported from MP1 line_fit.py. Changes for the real car:
  * lane_fit() returns whichever line it found (left_fit / right_fit may be None) instead of
    failing when one side is missing
  * the window search can be seeded from the previous frame's line positions, which stops it
    locking onto a neighbouring lane's paint
  * visualisation helpers use the real image / BEV sizes instead of hard-coded 1280x720
"""
import numpy as np
import cv2


def perspective_transform(img, src, out_size=None):
    """
    Get bird's eye view from input image.
    src: 4 image points (top-left, bottom-left, bottom-right, top-right of the BEV rectangle)
    out_size: (height, width) of the BEV image; defaults to the input size
    """
    height, width = out_size if out_size is not None else img.shape[:2]
    dst = np.float32([(0, 0), (0, height), (width, height), (width, 0)])
    M = cv2.getPerspectiveTransform(np.float32(src), dst)
    Minv = np.linalg.inv(M)
    warped_img = cv2.warpPerspective(img, M, (width, height), flags=cv2.INTER_NEAREST)
    return warped_img, M, Minv


class Line():
    def __init__(self, n):
        """
        n is the window size of the moving average
        """
        self.n = n
        self.detected = False
        self.misses = 0

        # Polynomial coefficients: x = A*y^2 + B*y + C
        # Each of A, B, C is a "list-queue" with max length n
        self.A = []
        self.B = []
        self.C = []
        # Average of above
        self.A_avg = 0.
        self.B_avg = 0.
        self.C_avg = 0.

    def get_fit(self):
        if not self.A:
            return None
        return np.array([self.A_avg, self.B_avg, self.C_avg])

    def reset(self):
        self.__init__(self.n)

    def add_fit(self, fit_coeffs):
        """
        Gets most recent line fit coefficients and updates internal smoothed coefficients
        fit_coeffs is a 3-element list of 2nd-order polynomial coefficients
        """
        self.detected = True
        self.misses = 0

        # Coefficient queue full?
        q_full = len(self.A) >= self.n

        # Append line fit coefficients
        self.A.append(fit_coeffs[0])
        self.B.append(fit_coeffs[1])
        self.C.append(fit_coeffs[2])

        # Pop from index 0 if full
        if q_full:
            _ = self.A.pop(0)
            _ = self.B.pop(0)
            _ = self.C.pop(0)

        # Simple average of line coefficients
        self.A_avg = np.mean(self.A)
        self.B_avg = np.mean(self.B)
        self.C_avg = np.mean(self.C)

        return (self.A_avg, self.B_avg, self.C_avg)

    def miss(self, max_misses):
        """Record a frame without this line; forget the history after max_misses in a row."""
        self.detected = False
        self.misses += 1
        if self.misses > max_misses:
            self.reset()


def _histogram_peak(histogram, lo, hi, min_count):
    lo, hi = max(int(lo), 0), min(int(hi), histogram.shape[0])
    if hi <= lo:
        return None
    idx = int(np.argmax(histogram[lo:hi])) + lo
    return idx if histogram[idx] >= min_count else None


def _nearest_peak(histogram, lo, hi, centre, min_count, smooth=9):
    """
    Column of the histogram peak in [lo, hi) closest to `centre`. Used on a cold start: the car's
    own lane lines are the nearest ones, not necessarily the strongest (a neighbouring lane's
    edge line can have more paint in view).
    """
    lo, hi = max(int(lo), 0), min(int(hi), histogram.shape[0])
    if hi <= lo:
        return None
    raw = histogram[lo:hi]
    h = np.convolve(raw, np.ones(smooth) / smooth, mode="same")
    r = smooth // 2
    # a thin line's smoothed peak can sit a pixel or two off the paint, so test the raw count
    # anywhere within the smoothing window
    peaks = [i for i in range(1, len(h) - 1)
             if h[i] >= h[i - 1] and h[i] > h[i + 1] and raw[max(i - r, 0):i + r + 1].max() >= min_count]
    if not peaks:
        return None
    best = min(peaks, key=lambda i: abs(lo + i - centre))
    # refine on the raw histogram around the smoothed peak
    a, b = max(best - smooth, 0), min(best + smooth + 1, len(h))
    return lo + a + int(np.argmax(histogram[lo + a:lo + b]))


def lane_fit(binary_warped, nwindows=20, margin=30, minpix=10, min_fit_pix=50,
             left_base=None, right_base=None, base_search=60, min_peak=12):
    """
    Finds lane lines using a sliding window approach with:
    1. Momentum-based tracking (handles dashed paint / gaps).
    2. Overlap prevention (windows physically cannot cross).
    3. Either line may be missing.
    4. Wide-blob rejection inside each window slice so off-track gray patches are ignored.
    """
    height, width = binary_warped.shape[:2]
    # Search bottom 75% so dashed-line gaps near the bottom edge still seed properly  # <-- CHANGED
    histogram = np.sum(binary_warped[height // 4:, :] > 0, axis=0)

    midpoint = width // 2
    if left_base is not None:
        leftx_base = _histogram_peak(histogram, left_base - base_search, left_base + base_search, min_peak)
    else:
        leftx_base = _nearest_peak(histogram, 0, midpoint, midpoint, min_peak)
    if right_base is not None:
        rightx_base = _histogram_peak(histogram, right_base - base_search, right_base + base_search, min_peak)
    else:
        rightx_base = _nearest_peak(histogram, midpoint, width, midpoint, min_peak)

    # both seeds landed on the same paint: keep only the side it is closest to
    if leftx_base is not None and rightx_base is not None and rightx_base - leftx_base < 2 * margin:
        if abs(leftx_base - midpoint) > abs(rightx_base - midpoint) or right_base is None:
            rightx_base = None
        else:
            leftx_base = None

    window_height = int(height / nwindows)

    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    def track(x_current, other=None):
        """Slide windows up from x_current; returns (pixel indices, window centres)."""
        inds_all, centres = [], []
        momentum = 0
        if x_current is None:
            return np.array([], dtype=int), centres
        for window in range(nwindows):
            win_y_low = height - (window + 1) * window_height
            win_y_high = height - window * window_height

            # do not let this window wander onto the other line's track
            if other is not None and window < len(other) and abs(x_current - other[window]) < 2 * margin:
                break

            good_inds = ((nonzerox >= x_current - margin) & (nonzerox <= x_current + margin) &
                         (nonzeroy >= win_y_low) & (nonzeroy <= win_y_high)).nonzero()[0]

            if len(good_inds) > minpix:
                xs_win = nonzerox[good_inds]
                # Reject wide gray blobs/patches inside a window slice (a lane stripe is narrow)  # <-- CHANGED
                if (xs_win.max() - xs_win.min()) > 28:
                    x_current += momentum
                else:
                    new_x = int(np.mean(xs_win))
                    momentum = int(0.6 * (new_x - x_current) + 0.4 * momentum)
                    x_current = new_x
                    inds_all.append(good_inds)
            else:
                x_current += momentum
            centres.append(x_current)
            if x_current < -margin or x_current > width + margin:
                break
        inds = np.concatenate(inds_all) if inds_all else np.array([], dtype=int)
        return inds, centres

    left_lane_inds, left_centres = track(leftx_base)
    right_lane_inds, _ = track(rightx_base, left_centres or None)

    def fit_poly_safe(inds):
        if len(inds) < min_fit_pix:
            return None
        y, x = nonzeroy[inds], nonzerox[inds]
        # a line seen over only a few rows gives a wild quadratic: fall back to linear
        deg = 2 if (y.max() - y.min()) > height / 3 else 1
        try:
            fit = np.polyfit(y, x, deg)
        except (np.linalg.LinAlgError, ValueError):
            return None
        return np.pad(fit, (3 - len(fit), 0))

    left_fit = fit_poly_safe(left_lane_inds)
    right_fit = fit_poly_safe(right_lane_inds)

    if left_fit is None and right_fit is None:
        return None

    ploty = np.linspace(0, height - 1, height)

    ret = {
        'left_fit': left_fit,
        'right_fit': right_fit,
        'ploty': ploty,
        'nonzerox': nonzerox,
        'nonzeroy': nonzeroy,
        'left_lane_inds': left_lane_inds,
        'right_lane_inds': right_lane_inds
    }

    return ret

def _polyline(fit, height):
    """BEV (col, row) points of a fit: a polynomial col = f(row), or an (N, 2) polyline as-is."""
    fit = np.asarray(fit, dtype=float)
    if fit.ndim == 2:
        return fit
    ploty = np.linspace(0, height - 1, height)
    return np.stack((np.polyval(fit, ploty), ploty), axis=1)


def final_viz(undist, fits, m_inv, bev_size, colors=None):
    """
    Lane line fits (BEV pixels) warped back and overlaid on the camera image.
    fits: list of polynomials col = f(row) or (N, 2) (col, row) polylines; None entries are skipped
    bev_size: (height, width) of the BEV image the fits live in
    """
    bev_h, bev_w = bev_size
    colors = colors or [(255, 0, 0), (0, 255, 255), (0, 0, 255)]

    color_warp = np.zeros((bev_h, bev_w, 3), dtype='uint8')
    valid = [_polyline(f, bev_h) for f in fits if f is not None]
    if len(valid) >= 2:
        # fill between the outermost lines
        cv2.fillPoly(color_warp, [np.vstack((valid[0], valid[-1][::-1])).astype(np.int32)], (0, 255, 0))
    for fit, color in zip(fits, colors):
        if fit is None:
            continue
        pts = _polyline(fit, bev_h).astype(np.int32)
        cv2.polylines(color_warp, [pts], isClosed=False, color=color, thickness=6)

    newwarp = cv2.warpPerspective(color_warp, m_inv, (undist.shape[1], undist.shape[0]))
    undist = np.array(undist, dtype=np.uint8)
    return cv2.addWeighted(undist, 1, newwarp, 0.4, 0)


def bev_viz(binary_warped, ret, fits, colors=None):
    """BEV mask with the pixels used for each line and the fitted curves drawn on top."""
    colors = colors or [(255, 0, 0), (0, 255, 255), (0, 0, 255)]
    out = cv2.cvtColor((binary_warped > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR) // 2
    if ret is not None:
        nzx, nzy = ret['nonzerox'], ret['nonzeroy']
        out[nzy[ret['left_lane_inds']], nzx[ret['left_lane_inds']]] = (255, 120, 120)
        out[nzy[ret['right_lane_inds']], nzx[ret['right_lane_inds']]] = (120, 120, 255)
    for fit, color in zip(fits, colors):
        if fit is None:
            continue
        pts = _polyline(fit, out.shape[0]).astype(np.int32)
        cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2)
    return out
