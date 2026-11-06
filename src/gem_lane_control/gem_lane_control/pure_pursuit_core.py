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
    """Same as gem_gnss_control.pure_pursuit.OnlineFilter (Butterworth low-pass on speed)."""
    def __init__(self, cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        self.b, self.a = signal.butter(order, normal_cutoff, btype='low', analog=False)
        self.z = signal.lfilter_zi(self.b, self.a)

    def get_data(self, data):
        filted, self.z = signal.lfilter(self.b, self.a, [data], zi=self.z)
        return filted[0]


def front2steer(f_angle):
    """Front wheel angle (deg) -> steering wheel angle (deg), from gem_gnss_control."""
    f_angle = max(min(f_angle, 35), -35)
    angle = abs(f_angle)
    steer_angle = -0.1084 * angle ** 2 + 21.775 * angle
    return round(steer_angle if f_angle >= 0 else -steer_angle, 2)


def lookahead_distance(speed, look_ahead, speed_gain=2.0, speed_offset=2.5):
    """Lookahead grows with speed above speed_offset, as in gem_gnss_control."""
    return look_ahead + max(0.0, speed - speed_offset) * speed_gain


def dead_reckon(path_xy, distance):
    """
    Approximate a path received `distance` metres ago in the current vehicle frame, assuming the
    car drove straight. Used only for the short hold window after the lane is lost.
    """
    out = np.array(path_xy, dtype=float)
    out[:, 0] -= distance
    return out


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


def curvature_speed_limit(curvature, max_lat_accel, v_max):
    """Slow down for the loops: v <= sqrt(a_lat / |kappa|)."""
    if abs(curvature) < 1e-6:
        return v_max
    return min(v_max, math.sqrt(max_lat_accel / abs(curvature)))


class PathWatchdog:
    """
    Decides what to do with the latest lane path given its age (CONTEXT: hold the last path
    ~0.5 s and slow, then stop).

      age <= fresh_timeout                  -> "track"  (normal)
      fresh_timeout < age <= hold_timeout   -> "hold"   (dead-reckoned last path, reduced speed)
      age > hold_timeout or no path yet     -> "stop"
    """
    def __init__(self, fresh_timeout=0.3, hold_timeout=0.5):
        self.fresh_timeout = fresh_timeout
        self.hold_timeout = hold_timeout

    def state(self, age):
        if age is None or age > self.hold_timeout:
            return "stop"
        if age > self.fresh_timeout:
            return "hold"
        return "track"
