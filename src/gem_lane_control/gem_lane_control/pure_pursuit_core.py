"""
Pure pursuit on the camera lane path. No ROS in here so it can be unit-tested and replayed offline.

The maths follows gem_gnss_control/pure_pursuit.py (lookahead that grows with speed,
kappa = 2 sin(alpha) / ld, front2steer wheel-angle map, +-35 deg clamp). The difference is the
input: the path comes from /lane/path in base_link, not GPS waypoints in a map frame, so
the vehicle is always at the origin facing +x and no localisation is needed.

Frames: base_link is x forward, y left, midway between the axles. Pure pursuit is defined about
the rear axle, so every waypoint is shifted by +rear_axle_offset in x first.
"""
import math

import numpy as np
import scipy.signal as signal


class PID:
    """Same as gem_gnss_control.pure_pursuit.PID."""
    def __init__(self, kp, ki, kd, wg=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.wg = wg
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def reset(self):
        self.iterm = 0
        self.last_e = 0
        self.last_t = None

    def get_control(self, t, e):
        if self.last_t is None:
            dt = 0.0
            de = 0.0
        else:
            dt = t - self.last_t
            de = (e - self.last_e) / dt if dt > 0.0 else 0.0

        self.iterm += e * dt
        if self.wg is not None:
            self.iterm = max(min(self.iterm, self.wg), -self.wg)

        self.last_e = e
        self.last_t = t

        return self.kp * e + self.ki * self.iterm + self.kd * de


class OnlineFilter:
    """
    gem_gnss_control.pure_pursuit.OnlineFilter (Butterworth low-pass on speed), except that the
    filter starts at the first sample. The original's lfilter_zi state is the steady state for an
    input of 1.0, so a stopped car read ~1 m/s for the first second after the node started.
    """
    def __init__(self, cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        self.b, self.a = signal.butter(order, normal_cutoff, btype='low', analog=False)
        self.zi = signal.lfilter_zi(self.b, self.a)
        self.z = None

    def get_data(self, data):
        if self.z is None:
            self.z = self.zi * data
        filted, self.z = signal.lfilter(self.b, self.a, [data], zi=self.z)
        return filted[0]


def front2steer(f_angle):
    """Front wheel angle (deg) -> steering wheel angle (deg), from gem_gnss_control."""
    f_angle = max(min(f_angle, 35), -35)
    angle = abs(f_angle)
    steer_angle = -0.1084 * angle ** 2 + 21.775 * angle
    return round(steer_angle if f_angle >= 0 else -steer_angle, 2)


_STEER_A, _STEER_B = -0.1084, 21.775  # front2steer: steer = A f^2 + B f  (deg, |f| <= 35)


def steer2front(steer_deg):
    """Inverse of front2steer: steering wheel angle (deg) -> front wheel angle (deg)."""
    s = abs(steer_deg)
    s_max = _STEER_A * 35.0 ** 2 + _STEER_B * 35.0
    if s >= s_max:
        f = 35.0
    else:
        f = (_STEER_B - math.sqrt(_STEER_B ** 2 + 4 * _STEER_A * s)) / (-2 * _STEER_A)
    return f if steer_deg >= 0 else -f


def lookahead_distance(speed, look_ahead, speed_gain=2.0, speed_offset=2.5):
    """Lookahead grows with speed above speed_offset, as in gem_gnss_control."""
    return look_ahead + max(0.0, speed - speed_offset) * speed_gain


def find_target(path_xy, ld):
    """
    Point on the path at distance ld from the origin (the rear axle), interpolated between the two
    waypoints that straddle the lookahead circle (as in MP2, rather than snapping to a waypoint).

    path_xy: (N, 2) waypoints in the rear-axle frame, ordered away from the car
    Returns (target_xy, actual_ld). If the whole path is inside the circle the last point is used;
    if it is all outside, the first point is used. actual_ld is that point's distance.
    """
    d = np.hypot(path_xy[:, 0], path_xy[:, 1])
    ahead = path_xy[:, 0] > 0
    if not ahead.any():
        return None, None
    idx = np.nonzero((d[:-1] < ld) & (d[1:] >= ld) & ahead[1:])[0]
    if len(idx):
        i = idx[0]
        p0, p1 = path_xy[i], path_xy[i + 1]
        # solve |p0 + t (p1 - p0)| = ld for t in [0, 1]
        v = p1 - p0
        a = v @ v
        b = 2 * p0 @ v
        c = p0 @ p0 - ld ** 2
        disc = max(b * b - 4 * a * c, 0.0)
        t = (-b + math.sqrt(disc)) / (2 * a) if a > 0 else 0.0
        target = p0 + min(max(t, 0.0), 1.0) * v
        return target, float(np.hypot(*target))
    if d[ahead].max() < ld:
        target = path_xy[np.nonzero(ahead)[0][-1]]
    else:
        target = path_xy[np.nonzero(ahead)[0][0]]
    return target, float(np.hypot(*target))


def pure_pursuit_steer(path_base_link, speed, look_ahead, wheelbase, rear_axle_offset,
                       min_speed_for_steer=0.0):
    """
    path_base_link: (N, 2) waypoints (x fwd, y left) in base_link
    Returns dict with steering_wheel_deg (positive = left, PACMod convention used by
    gem_gnss_control), front_wheel_deg, curvature, target (rear-axle frame), ld; or None if the
    path has no point ahead of the car.
    """
    path = np.array(path_base_link, dtype=float)
    path[:, 0] += rear_axle_offset
    ld = lookahead_distance(speed, look_ahead)
    target, ld_used = find_target(path, ld)
    if target is None or ld_used < 1e-3:
        return None
    alpha = math.atan2(target[1], target[0])
    # gem_gnss_control zeroes curvature below 0.2 m/s; the camera path is valid at a standstill,
    # so steer from rest by default (min_speed_for_steer = 0) to start lined up with the lane
    curvature = 0.0 if speed < min_speed_for_steer else 2.0 * math.sin(alpha) / ld_used
    front = math.degrees(math.atan(wheelbase * curvature))
    return {
        "steering_wheel_deg": front2steer(front),
        "front_wheel_deg": max(min(front, 35.0), -35.0),
        "curvature": curvature,
        "target": target,
        "ld": ld_used,
    }


def path_offset_heading(path_base_link, fit_length=5.0, max_rms=0.02):
    """
    (cross-track error, heading error) of base_link relative to the path, or None.

    cross-track: signed distance (m, + = path is LEFT of the car) from base_link to the path,
    extrapolated back from the first `fit_length` metres of waypoints (the camera path starts
    ~3 m ahead). The near path is fitted with a circle (a line if nearly straight), so on a loop
    the estimate is the radial offset from the lane centre.
    heading: angle (rad, + = path heads LEFT of the car's x axis) of the path's tangent at that
    nearest point.

    Only meaningful where the path has constant curvature: across a straight-to-loop transition
    the extrapolated circle misses the car by up to ~1 m (simulation). So None is returned when
    the circle does not fit the near path to within `max_rms` metres, or with too few points.
    """
    P = np.asarray(path_base_link, dtype=float)
    if len(P) < 3:
        return None
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))
    P = P[s <= fit_length]
    if len(P) < 3:
        return None
    # straight first (a circle fit is degenerate on collinear points), else a circle
    d = P[-1] - P[0]
    d = d / max(np.hypot(*d), 1e-9)
    n = np.array([-d[1], d[0]])
    rms = math.sqrt(np.mean(((P - P[0]) @ n) ** 2))
    foot = P[0] - (P[0] @ d) * d
    tangent = d
    if rms > 0.5 * max_rms:
        # algebraic circle fit x^2 + y^2 + D x + E y + F = 0, centred for conditioning
        m = P.mean(axis=0)
        Q = P - m
        A = np.column_stack((Q, np.ones(len(Q))))
        sol, *_ = np.linalg.lstsq(A, -(Q ** 2).sum(axis=1), rcond=None)
        c = -0.5 * sol[:2]
        r2 = c @ c - sol[2]
        if r2 <= 0:
            return None
        r = math.sqrt(r2)
        rms = math.sqrt(np.mean((np.hypot(*(Q - c).T) - r) ** 2))
        c = c + m
        dist = np.hypot(*c)
        if dist < 1e-6:
            return None
        foot = c * (1 - r / dist)          # point of the circle nearest the car
        radial = foot - c
        tangent = np.array([-radial[1], radial[0]])
        if tangent @ (P[-1] - P[0]) < 0:   # point it the way the path runs
            tangent = -tangent
    if rms > max_rms:
        return None
    # which side: the foot point's lateral coordinate, with its sign
    xte = float(np.hypot(*foot) * np.sign(foot[1])) if abs(foot[1]) > 1e-9 else 0.0
    return xte, float(math.atan2(tangent[1], tangent[0]))


def cross_track_error(path_base_link, fit_length=5.0, max_rms=0.02):
    """Signed cross-track error (m, + = path LEFT of the car) or None; see path_offset_heading."""
    r = path_offset_heading(path_base_link, fit_length, max_rms)
    return None if r is None else r[0]


class SteerGainAdapter:
    """
    Learns how much more (or less) to steer in curves than pure pursuit asks for.

    Pure pursuit has no integral action: if the car turns less than commanded (front2steer map
    off at large angles, tyre slip on the ~5 m loops, steering not reaching the command), it
    settles outside the curve, by ~0.4 m at 90% and ~0.8 m at 80% of the commanded turn
    (closed-loop simulation), whatever the lookahead. This scales the front wheel angle by a gain
    that grows while the car sits outside a curve and shrinks while it sits inside:

        gain += rate * cross_track_error * sign(curvature) * dt     (only in curves, while moving)

    On straights the steering is ~0, so the gain has no effect there, and it is not updated.

    It only learns in a steady turn: the commanded curvature must have stayed within
    `steady_tolerance` of its recent average for `steady_time` seconds. The camera cannot see the
    first ~3 m, so the cross-track error is extrapolated from the path ahead; entering a loop that
    path is already an arc while the car is still on the straight, and the estimate is off by up
    to ~1 m. Once the turn is steady the car is on the arc and the estimate is right.
    """
    def __init__(self, rate=0.15, lo=0.8, hi=1.5, min_curvature=1 / 15.0, min_speed=0.5,
                 steady_time=1.5, steady_tolerance=0.15):
        self.rate, self.lo, self.hi = rate, lo, hi
        self.min_curvature, self.min_speed = min_curvature, min_speed
        self.steady_time, self.steady_tolerance = steady_time, steady_tolerance
        self.gain = 1.0
        self._k_avg = 0.0
        self._steady_for = 0.0

    def update(self, cross_track, curvature, speed, dt):
        if dt <= 0.0:
            return self.gain
        # how long the turn has been steady (curvature close to its ~1 s running average)
        a = min(1.0, dt / 1.0)
        self._k_avg += a * (curvature - self._k_avg)
        steady = (abs(curvature) >= self.min_curvature
                  and abs(curvature - self._k_avg) <= self.steady_tolerance * abs(curvature))
        self._steady_for = self._steady_for + dt if steady else 0.0
        if (self.rate <= 0.0 or cross_track is None or speed < self.min_speed
                or self._steady_for < self.steady_time):
            return self.gain
        self.gain += self.rate * cross_track * math.copysign(1.0, curvature) * dt
        self.gain = min(max(self.gain, self.lo), self.hi)
        return self.gain


def curvature_speed_limit(curvature, max_lat_accel, v_max):
    """Slow down for the loops: v <= sqrt(a_lat / |kappa|)."""
    if abs(curvature) < 1e-6:
        return v_max
    return min(v_max, math.sqrt(max_lat_accel / abs(curvature)))


class PathMemory:
    """
    The last lane path, carried along with the car while no new one arrives.

    Every control tick advance() integrates the car's own motion (reported speed and front wheel
    angle, kinematic bicycle model) since the path was received, and current() returns the path
    re-expressed in today's base_link. So when the lane is lost on a curve, the remembered path
    keeps curving with the car instead of sliding straight back.

      path age <= fresh_timeout                -> "track"  (normal)
      older, driven <= coast_distance since    -> "coast"  (remembered path, reduced speed)
      otherwise / no path yet                  -> "stop"

    The budget is distance driven, not time: a car that is stopped (or creeping) while the lane is
    missing does not run it down, and a car that keeps rolling cannot drive far blind.
    track_run_1: every lane-loss gap was bridged within 1.6-3.5 m of driving.
    """
    def __init__(self, wheelbase, fresh_timeout=0.3, coast_distance=4.0):
        self.wheelbase = wheelbase
        self.fresh_timeout = fresh_timeout
        self.coast_distance = coast_distance
        self.path = None
        self.stamp = None
        self.pose = np.zeros(3)  # (x, y, yaw) of the car now, in the frame the path was given in
        self.driven = 0.0

    def set_path(self, path_xy, stamp):
        self.path = np.array(path_xy, dtype=float)
        self.stamp = stamp
        self.pose[:] = 0.0
        self.driven = 0.0

    def advance(self, speed, front_wheel_rad, dt):
        if self.path is None or dt <= 0.0:
            return
        ds = speed * dt
        dyaw = ds * math.tan(front_wheel_rad) / self.wheelbase
        mid = self.pose[2] + 0.5 * dyaw
        self.pose += (ds * math.cos(mid), ds * math.sin(mid), dyaw)
        self.driven += abs(ds)

    def current(self, now):
        """(state, path in the current base_link or None, path age in s or None)."""
        if self.path is None:
            return "stop", None, None
        age = max(0.0, now - self.stamp)
        if age > self.fresh_timeout and self.driven > self.coast_distance:
            return "stop", None, age
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        d = self.path - (x, y)
        path = np.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), axis=1)
        return ("track" if age <= self.fresh_timeout else "coast"), path, age
