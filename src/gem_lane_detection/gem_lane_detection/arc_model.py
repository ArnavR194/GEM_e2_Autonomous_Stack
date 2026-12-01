"""
Lane lines as circular arcs (straight lines included) in the vehicle frame (x fwd, y left, metres).

The track is a straight plus two tight loops (lane centre radius ~5 m), so a lane line in the BEV is either a line or
a circular arc that can run sideways across the image. A polynomial col = f(row) cannot represent
that; the algebraic circle

    f(p) = A |p|^2 + B x + C y + D = 0,   normalised so that B^2 + C^2 - 4 A D = 1

can, and it degrades smoothly to a straight line as A -> 0 (Pratt 1987, Chernov 2010).
Conventions used throughout:
  * params g = (A, B, C, D) are normalised as above and signed so that f(car origin) = D < 0:
    the car is on the negative side of every line
  * |grad f| = 1 on the curve, so grad f is the unit normal pointing AWAY from the car side,
    and the lane centre is reached by moving against it
  * the signed curvature along the curve is 2A (positive = bending toward the car side)
"""
import numpy as np

_EPS = 1e-9


def pratt_fit(pts):
    """Algebraic circle/line fit (Pratt, SVD form). pts: (N, 2). Returns g or None."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 5:
        return None
    m = pts.mean(axis=0)
    X = pts - m
    Z = (X ** 2).sum(axis=1)
    M = np.column_stack([Z, X[:, 0], X[:, 1], np.ones(len(X))])
    try:
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    V = Vt.T
    if S[3] / S[0] < 1e-12:
        a = V[:, 3]
    else:
        Y = V @ np.diag(S) @ V.T
        Binv = np.array([[0, 0, 0, -0.5], [0, 1, 0, 0], [0, 0, 1, 0], [-0.5, 0, 0, 0]])
        evals, evecs = np.linalg.eig(Y @ Binv @ Y)
        a = evecs[:, np.argsort(evals.real)[1]].real  # smallest positive eigenvalue
        a = V @ np.diag(1.0 / S) @ V.T @ a
    A, B, C, D = a
    # undo the centring: f(p) = A|p - m|^2 + B(px - mx) + C(py - my) + D
    g = np.array([A, B - 2 * A * m[0], C - 2 * A * m[1], A * (m @ m) - B * m[0] - C * m[1] + D])
    return normalise(g)


def normalise(g):
    """Scale to B^2 + C^2 - 4AD = 1 and sign so the car origin is on the negative side."""
    g = np.asarray(g, dtype=float)
    disc = g[1] ** 2 + g[2] ** 2 - 4 * g[0] * g[3]
    if not np.isfinite(disc) or disc <= _EPS:
        return None
    g = g / np.sqrt(disc)
    return -g if g[3] > 0 else g


def signed_distance(g, pts):
    """Exact signed Euclidean distance from pts (N, 2) to the curve (negative = car side)."""
    pts = np.atleast_2d(pts)
    P = g[0] * (pts ** 2).sum(axis=1) + g[1] * pts[:, 0] + g[2] * pts[:, 1] + g[3]
    return 2 * P / (1 + np.sqrt(np.maximum(1 + 4 * g[0] * P, 0.0)))


def normal(g, pts):
    """Unit normal (grad f) at pts on or near the curve, pointing away from the car side."""
    pts = np.atleast_2d(pts)
    n = 2 * g[0] * pts + g[1:3]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), _EPS)


def foot_point(g):
    """Point of the curve closest to the car origin, and the (positive) distance to it."""
    d = -signed_distance(g, np.zeros((1, 2)))[0]
    u = g[1:3] / max(np.hypot(g[1], g[2]), _EPS)  # grad f at the origin, normalised
    return d * u, d


def sample(g, s_max=20.0, step=0.1):
    """
    Points along the curve from its foot point, in the direction the car is facing.
    Returns (N, 2) points and (N, 2) unit normals.
    """
    p0, _ = foot_point(g)
    n0 = normal(g, p0[None])[0]
    t0 = np.array([-n0[1], n0[0]])
    if t0[0] < 0:
        t0 = -t0
    k = 2 * g[0]  # signed curvature: bends toward -n0 when k > 0
    s = np.arange(0.0, s_max + 1e-9, step)
    along = s * np.sinc(k * s / np.pi)                      # sin(ks) / k
    across = 0.5 * k * s ** 2 * np.sinc(k * s / (2 * np.pi)) ** 2  # (1 - cos(ks)) / k
    pts = p0 + np.outer(along, t0) - np.outer(across, n0)
    return pts, normal(g, pts)


def offset(g, delta):
    """Params of the curve shifted by `delta` metres toward the car side (concentric arc)."""
    A, B, C, D = g
    if abs(A) < 1e-6:
        return normalise(np.array([0.0, B, C, D + delta]))
    c = np.array([-B, -C]) / (2 * A)
    R = 1.0 / (2 * abs(A))
    # A > 0: the car is inside the circle, so moving toward it shrinks the radius
    R2 = R - delta if A > 0 else R + delta
    if R2 <= 0.5:
        return None
    sgn = np.sign(A)
    return normalise(np.array([sgn / (2 * R2), -sgn * c[0] / R2, -sgn * c[1] / R2,
                               sgn * (c @ c - R2 ** 2) / (2 * R2)]))


def _circle_3pt(p):
    """Normalised params of the circle (or line) through 3 points, or None if degenerate."""
    M = np.column_stack([(p ** 2).sum(axis=1), p, np.ones(3)])
    _, _, Vt = np.linalg.svd(M)  # 3x4 system: the null space is the curve
    return normalise(Vt[-1])


def ransac_fit(pts, iters=60, tol=0.10, rng=None):
    """Best-supported circle through 3 random points (seeded, so results are repeatable)."""
    rng = rng or np.random.default_rng(0)
    best, best_n = None, 0
    for _ in range(iters):
        g = _circle_3pt(pts[rng.choice(len(pts), 3, replace=False)])
        if g is None or abs(g[0]) > 0.25:  # tighter than 2 m radius: not a lane line
            continue
        n = int((np.abs(signed_distance(g, pts)) < tol).sum())
        if n > best_n:
            best, best_n = g, n
    return best


def robust_fit(pts, thresholds=(0.30, 0.15, 0.08), min_pts=40):
    """Pratt fit with iterative trimming of outliers. Returns (g, inlier mask) or (None, None)."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < min_pts:
        return None, None
    g = pratt_fit(pts)
    # a plain least-squares start is dragged off by clutter; fall back to RANSAC
    if g is None or (np.abs(signed_distance(g, pts)) < thresholds[0]).mean() < 0.7:
        g = ransac_fit(pts)
    for t in thresholds:
        if g is None:
            return None, None
        keep = np.abs(signed_distance(g, pts)) < t
        if keep.sum() < min_pts:
            return None, None
        g = pratt_fit(pts[keep])
    if g is None:
        return None, None
    return g, np.abs(signed_distance(g, pts)) < thresholds[-1]
