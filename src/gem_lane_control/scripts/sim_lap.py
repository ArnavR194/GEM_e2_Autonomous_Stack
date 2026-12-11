"""
Closed-loop lap sim of the real lane_pure_pursuit node (any git version), ROS mocked, no ROS needed.

  python scripts/sim_lap.py PKG_DIR [--set key=val ...] [--trials N] [--scen nominal ...] [-v]
  e.g. python scripts/sim_lap.py . --set desired_speed=2.0 look_ahead=5.0

PKG_DIR is a gem_lane_control package directory (config/e2_lane_pp.yaml is loaded, --set overrides).
To compare an old version: git archive <commit> src/gem_lane_control | tar -x -C /tmp/old

Models
  course   straights, a 6 m loop, a 10 m curve and a 270 deg 5 m loop (e2_run2 loop radius: median
           5.0 m, 10-90% 4.2-6.7 m)
  camera   15 Hz, 0.12 s latency; centre line from 3 m ahead, cut to a length drawn from the arc
           lane model's real path lengths on e2_run2 (sim_data/real_pathlen.npz, tight-curve and
           other frames); correlated offset / heading / curvature errors; lane-loss gaps at the
           e2_run2 rate with real lengths (sim_data/real_gaps_frames.npy); 1% outlier frames
           (e2_run2: 99th percentile frame-to-frame jump 1.5 m). Calibration check: 17-22% of
           loop paths shorter than 4 m vs 18% on e2_run2
  PACMod   steering rate limit 4 rad/s + 0.08 s lag, brake lag 0.25 s, shift needs brake > 0.5,
           crude e2 longitudinal model (starts from rest on 0.25-0.45 throttle only, as noted in
           gem_gnss_control), joystick trigger reading 0.5 until first touched (Linux)
Scenarios (SCEN): untouched trigger, operator brake pull, 15% understeer, 0.15 m camera offset,
2x noise, 0.25 s latency, flipped steering report.
The longitudinal model is a guess: trust the comparisons between versions, not absolute numbers.
"""
import os
import argparse, importlib, math, sys, types
import numpy as np
import yaml

# ---------------------------------------------------------------- ROS mocks
T = [0.0]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sim_data')
class Msg:
    def __init__(self, **kw): self.__dict__.update(kw)
    def __getattr__(self, k):
        if k.startswith('__'): raise AttributeError(k)
        v = Msg(); setattr(self, k, v); return v
def mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
class Stamp:
    def __init__(self, ns): self.nanoseconds = ns
    def __sub__(self, o): return Stamp(self.nanoseconds - o.nanoseconds)
    def to_msg(self): return None
class Clock:
    def now(self): return Stamp(int(round(T[0] * 1e9)))
class Log:
    def __init__(self): self.lines = []
    def info(self, m, **kw): self.lines.append((round(T[0], 2), "I", m))
    def warn(self, m, **kw): self.lines.append((round(T[0], 2), "W", m))
    error = warn
class Pub:
    def __init__(self, topic): self.topic = topic; self.last = None; self.n = 0
    def publish(self, m): self.last = m; self.n += 1
class Node:
    OVR = {}
    def __init__(self, name): self._p = {}; self._subs = {}; self._pubs = {}; self._log = Log()
    def declare_parameter(self, n, v): self._p[n] = Node.OVR.get(n, v)
    def get_parameter(self, n): return types.SimpleNamespace(value=self._p[n])
    def create_subscription(self, t, topic, cb, q): self._subs[topic] = cb
    def create_publisher(self, t, topic, q): p = Pub(topic); self._pubs[topic] = p; return p
    def create_timer(self, *a): return None
    def get_clock(self): return Clock()
    def get_logger(self): return self._log
mod("rclpy", init=None, shutdown=None, ok=lambda: True, SignalHandlerOptions=types.SimpleNamespace(NO=0))
mod("rclpy.node", Node=Node)
mod("rclpy.qos", qos_profile_sensor_data=None)
mod("rclpy.time", Time=types.SimpleNamespace(from_msg=lambda m: types.SimpleNamespace(nanoseconds=int(round(m * 1e9)))))
for n in ("std_msgs.msg", "nav_msgs.msg", "geometry_msgs.msg", "pacmod2_msgs.msg"):
    mod(n, **{k: Msg for k in ("Bool Float32 String Path PointStamped PositionWithSpeed VehicleSpeedRpt "
                               "GlobalCmd SystemCmdFloat SystemCmdInt GlobalRpt SystemRptFloat SystemRptInt").split()})

# ---------------------------------------------------------------- course
def make_course(segs, ds=0.05):
    x, y, h = 0.0, 0.0, 0.0
    pts = [(x, y)]
    for length, kappa in segs:
        for _ in range(int(round(length / ds))):
            h += kappa * ds
            x += ds * math.cos(h); y += ds * math.sin(h)
            pts.append((x, y))
    P = np.array(pts)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))
    return P, s
R6, R10, R5 = 6.0, 10.0, 5.0
COURSE = [(12, 0), (math.pi * R6, 1 / R6), (10, 0), (math.pi / 2 * R10, -1 / R10), (8, 0),
          (1.5 * math.pi * R5, 1 / R5), (15, 0)]

def signed_offset(P, s, xy, i0):
    lo, hi = max(0, i0 - 40), min(len(P) - 1, i0 + 200)
    d = np.hypot(*(P[lo:hi] - xy).T)
    i = lo + int(np.argmin(d))
    j = min(i + 1, len(P) - 1); k = max(j - 1, 0)
    t = P[j] - P[k]; t = t / max(np.hypot(*t), 1e-9)
    r = xy - P[i]
    return float(t[0] * r[1] - t[1] * r[0]), i   # + = car LEFT of the lane centre

# ---------------------------------------------------------------- sim
def load_cfg(pkg):
    with open(f"{pkg}/config/e2_lane_pp.yaml") as f:
        p = yaml.safe_load(f)["lane_pure_pursuit"]["ros__parameters"]
    flat = {}
    for k, v in p.items():
        if isinstance(v, dict):
            for k2, v2 in v.items(): flat[f"{k}/{k2}"] = v2
        else: flat[k] = v
    return flat

def run(pkg, overrides=None, seed=0, trigger_untouched=True, understeer=1.0, lat_bias=0.0,
        noise=1.0, drop_rate=0.0, pull=None, rpt_sign=1.0, real_gaps=True, outlier_rate=0.01, empirical=True, enable_delay=0.0, start_min=0.25, steer_rate_max=4.0, gaps=((30.0, 0.8),), seconds=90.0, latency=0.12, verbose=False):
    rng = np.random.default_rng(seed)
    cfg = load_cfg(pkg); cfg.update(overrides or {})
    Node.OVR = cfg
    sys.path.insert(0, pkg)
    for m in [m for m in sys.modules if m.startswith("gem_lane_control")]: del sys.modules[m]
    lpp = importlib.import_module("gem_lane_control.lane_pure_pursuit")
    core = importlib.import_module("gem_lane_control.pure_pursuit_core")
    sys.path.pop(0)
    lpp.LanePurePursuit._init_joystick = lambda self: object()
    T[0] = 0.0
    n = lpp.LanePurePursuit()
    n.check_joystick_enable = lambda: 1 if 0.5 <= T[0] < 0.55 else 2
    P, S = make_course(COURSE)
    L = S[-1]
    # vehicle: rear axle pose
    WB, RAO = 1.75, 0.87
    x, y, h = -RAO, 0.0, 0.0
    v, gear, brake_act, steer_wheel, enabled = 0.0, 2, 0.0, 0.0, False
    idx = 0
    frames = []           # (deliver_time, stamp, path)
    dt = 0.01
    k = 0
    hist = []
    gap_until = -1
    REAL_GAPS = np.load(os.path.join(DATA, 'real_gaps_frames.npy')) / 30.0  # e2_run2, 30 fps
    gap_rate = len(REAL_GAPS) / 170.0   # gaps per second of driving on e2_run2 (170 s)
    PATHLEN = []
    RL = np.load(os.path.join(DATA, 'real_pathlen.npz'))   # e2_run2 arc-model path lengths
    KAPPA = np.concatenate(([0.0], np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(P, axis=0).T[::-1])))) / np.diff(S)[1:], [0.0]))
    # correlated detection error (offset, heading) - frame-to-frame jitter on top
    off_err, head_err = 0.0, 0.0
    trig = 0.5 if trigger_untouched else 0.0
    g_n, en_since = 0, None
    while T[0] < seconds:
        t = T[0]
        bl = np.array([x + RAO * math.cos(h), y + RAO * math.sin(h)])
        e, idx = signed_offset(P, S, bl, idx)
        if S[idx] > L - 6.0:
            break
        # ---- camera at 15 Hz
        if k % 7 == 0:
            for g0, gl in gaps:
                if abs(t - g0) < 1e-3 or (g0 <= t < g0 + 0.011):
                    gap_until = t + gl
            off_err += -off_err * 0.2 + rng.normal(0, 0.03 * noise)
            head_err += -head_err * 0.2 + rng.normal(0, math.radians(0.8) * noise)
            if real_gaps and t >= gap_until and v > 0.2 and rng.random() < gap_rate * 7 * dt:
                gap_until = t + float(rng.choice(REAL_GAPS))
            seen = t >= gap_until and rng.random() > drop_rate
            if seen:
                ahead = P[idx: idx + 400: 5] - bl
                c, s_ = math.cos(h), math.sin(h)
                xb = c * ahead[:, 0] + s_ * ahead[:, 1]
                yb = -s_ * ahead[:, 0] + c * ahead[:, 1]
                vis = (xb > 3.0) & (xb < 9.5) & (np.abs(yb) < np.minimum(5.0, 1.09 * xb))  # bev_config.json region + image edge
                # contiguous visible run from the start
                if empirical:
                    # arc-model output as measured on e2_run2: centre line from 3 m, real length
                    first = int(np.argmax(xb > 3.0)) if (xb > 3.0).any() else len(xb)
                    k_here = KAPPA[min(idx + 60, len(KAPPA) - 1)]
                    Lf = float(rng.choice(RL['tight'] if k_here > 1 / 8 else RL['other']))
                    vis = np.zeros_like(vis); vis[first:first + max(2, int(Lf / 0.25)) + 1] = True
                if vis.sum() >= 4:
                    first = np.argmax(vis)
                    run_end = first + np.argmin(np.append(vis[first:], False))
                    xb, yb = xb[first:run_end], yb[first:run_end]
                    if len(xb) >= 4 and math.hypot(xb[-1] - xb[0], yb[-1] - yb[0]) > 1.5:
                        ch, sh = math.cos(head_err), math.sin(head_err)
                        xr = ch * xb - sh * yb; yr = sh * xb + ch * yb
                        k_err = rng.normal(0, 0.01 * noise)   # arc model: smooth curve, per-frame curvature error
                        yr = yr + off_err + lat_bias + 0.5 * k_err * (xr - xr[0]) ** 2 + rng.normal(0, 0.005 * noise, len(yr))
                        if rng.random() < outlier_rate:   # e2_run2: 1% of frames jump ~1.5 m (clutter / wrong line)
                            yr = yr + rng.choice([-1, 1]) * rng.uniform(1.0, 1.8)
                        PATHLEN.append((float(np.hypot(*np.diff(np.stack((xr, yr), 1), axis=0).T).sum()), S[idx]))
                        frames.append((t + latency, t, np.stack((xr, yr), 1)))
        while frames and frames[0][0] <= t + 1e-9:
            _, stamp, path = frames.pop(0)
            n._subs['/lane/path'](Msg(poses=[Msg(pose=Msg(position=Msg(x=float(a), y=float(b))))
                                             for a, b in path], header=Msg(stamp=stamp)))
        # ---- reports
        if k % 3 == 0:
            n._subs['/pacmod/vehicle_speed_rpt'](Msg(vehicle_speed=v))
        if k % 5 == 0:
            n._subs['/pacmod/enabled'](Msg(data=enabled))
            n._subs['/pacmod/brake_rpt'](Msg(output=brake_act))
            n._subs['/pacmod/shift_rpt'](Msg(output=gear))
            if '/pacmod/steering_rpt' in n._subs:
                n._subs['/pacmod/steering_rpt'](Msg(output=rpt_sign * math.radians(steer_wheel)))
            if pull is not None and pull <= t < pull + 0.6:
                trig = 1.0
            elif pull is not None and t >= pull + 0.6:
                trig = 0.0
            n._subs['/joystick/brake_value'](Msg(data=trig))
            n.control_loop()
            gp = n._pubs['/pacmod/global_cmd']; g = gp.last
            fresh, g_n = gp.n > g_n, gp.n
            if g is not None and not g.enable and fresh:
                enabled, en_since = False, None
            elif g is not None and g.enable and fresh:
                en_since = t if en_since is None else en_since
                # PACMod enables only after the enable command kept arriving for enable_delay s
                enabled = enabled or t - en_since >= enable_delay
            elif not enabled:
                en_since = None
        # ---- actuators
        bc = n._pubs['/pacmod/brake_cmd'].last; ac = n._pubs['/pacmod/accel_cmd'].last
        gc = n._pubs['/pacmod/shift_cmd'].last; sc = n._pubs['/pacmod/steering_cmd'].last
        bcmd = bc.command if (bc and enabled) else 0.0
        acc = ac.command if (ac and enabled) else 0.0
        brake_act += (bcmd - brake_act) * min(1.0, dt / 0.25)
        if sc is not None and enabled:
            tgt = math.degrees(sc.angular_position)
            step = (tgt - steer_wheel) * min(1.0, dt / 0.08)
            # PACMod follows the commanded rate limit up to what the hardware does (steer_rate_max)
            lim = math.degrees(min(steer_rate_max, getattr(sc, 'angular_velocity_limit', 4.0) or 4.0)) * dt
            steer_wheel += max(-lim, min(lim, step))
        if gc is not None and enabled and gc.command == 3 and brake_act > 0.5:
            gear = 3
        if gc is not None and enabled and gc.command == 2 and brake_act > 0.5:
            gear = 2
        if gear == 3 and brake_act < 0.1:
            if v < 0.05:
                # from rest only on start_min..start_min+0.2 (gem_gnss_control: 0.3 yes, 0.5 no)
                v += 0.3 * dt if start_min <= acc <= start_min + 0.2 else 0.0
            else:
                v += (2.0 * (acc - 0.25) - 0.15 * v) * dt
        v = max(0.0, v - 3.0 * brake_act * dt)
        front = math.radians(core.steer2front(steer_wheel) if hasattr(core, 'steer2front')
                             else _steer2front(steer_wheel)) * understeer
        h += v * math.tan(front) / WB * dt
        x += v * math.cos(h) * dt; y += v * math.sin(h) * dt
        if k % 5 == 0:
            cmd_deg = math.degrees(sc.angular_position) if sc is not None else 0.0
            hist.append((t, v, e, cmd_deg, acc, bcmd, S[idx], steer_wheel))
        T[0] = round(T[0] + dt, 6); k += 1
    H = np.array([r[:8] for r in hist], dtype=float)
    out = summarize(H[:, :7], L, n, verbose)
    out.update(turn_metrics(H))
    loop = [l for l, ss in PATHLEN if 66.0 < ss < 64.6 + 1.5 * math.pi * R5 - 2]
    out['loop_short'] = float(np.mean(np.array(loop) < 4.0)) if loop else float('nan')
    return out

def _steer2front(steer_deg):
    A, B = -0.1084, 21.775
    s = abs(steer_deg)
    f = 35.0 if s >= A * 35 ** 2 + B * 35 else (B - math.sqrt(B * B + 4 * A * s)) / (-2 * A)
    return f if steer_deg >= 0 else -f

def turn_metrics(H):
    """
    How late the car turns into each curve of COURSE:
      turn_lag_m   distance past the curve start where the real steering wheel first reaches half
                   the angle the curve needs (negative = starts turning before the curve)
      entry_out_m  worst offset to the OUTSIDE of the curve in its first 6 m
    Averaged over the curves the car reached.
    """
    t, v, e, cmd, acc, brk, s, wheel = H.T
    lags, outs, s0 = [], [], 0.0
    for length, kappa in COURSE:
        if kappa != 0.0 and s[-1] > s0 + 6.0:
            need = _front2steer(math.degrees(math.atan(1.75 * abs(kappa))))
            near = (s >= s0 - 6.0) & (s <= s0 + length)
            hit = np.nonzero(near & (np.sign(kappa) * wheel >= 0.5 * need))[0]
            if len(hit):
                lags.append(s[hit[0]] - s0)
            win = (s >= s0) & (s <= s0 + 6.0)
            if win.any():
                outs.append(float(np.max(-np.sign(kappa) * e[win])))
        s0 += length
    return dict(turn_lag_m=float(np.mean(lags)) if lags else float('nan'),
                entry_out_m=float(np.mean(outs)) if outs else float('nan'))


def _front2steer(f):
    return -0.1084 * f * f + 21.775 * f


def summarize(H, L, n, verbose):
    t, v, e, cmd, acc, brk, s = H.T
    moving = np.nonzero(v > 0.3)[0]
    t_move = t[moving[0]] if len(moving) else float('nan')
    pre = cmd[: moving[0] + 1] if len(moving) else cmd
    wiggle = float(np.abs(np.diff(pre)).sum()) if len(pre) > 1 else 0.0
    mv = v > 0.3
    done = s[-1] >= L - 6.5
    r = dict(t_move=t_move, wiggle_deg=wiggle,
             rms_e=float(np.sqrt(np.mean(e[mv] ** 2))) if mv.any() else float('nan'),
             max_e=float(np.max(np.abs(e[mv]))) if mv.any() else float('nan'),
             off=float(np.mean(np.abs(e[mv]) > 0.75)) if mv.any() else float('nan'),
             vmean=float(np.mean(v[mv])) if mv.any() else 0.0,
             t_end=float(t[-1]) if done else float('nan'), dist=float(s[-1]),
             stops=int(np.sum((v[1:] < 0.05) & (v[:-1] >= 0.05))),
             steer_rate=float(np.mean(np.abs(np.diff(cmd[mv])))) * 20 if mv.sum() > 2 else 0.0)
    if verbose:
        for l in n._log.lines[:60]: print("   ", l)
    r['H'] = H
    return r

def fmt(r):
    return (f"move {r['t_move']:5.2f}s wiggle {r['wiggle_deg']:6.0f}deg | rms {r['rms_e']:.2f} "
            f"max {r['max_e']:.2f} off>0.75 {100*r['off']:4.1f}% | v {r['vmean']:.2f} m/s "
            f"lap {r['t_end']:5.1f}s dist {r['dist']:5.1f} stops {r['stops']} steer-rate {r['steer_rate']:.0f}deg/s"
            + (f" | turn lag {r['turn_lag_m']:+.2f} m entry drift {r['entry_out_m']:.2f} m" if 'turn_lag_m' in r else ""))

SCEN = {
    "nominal":        dict(),
    "pull@4s":        dict(pull=4.0),
    "trigger_ok":     dict(trigger_untouched=False),
    "understeer0.85": dict(understeer=0.85, trigger_untouched=False),
    "bias+0.15m":     dict(lat_bias=0.15, trigger_untouched=False),
    "noisy2x":        dict(noise=2.0, drop_rate=0.08, trigger_untouched=False),
    "latency0.25":    dict(latency=0.25, trigger_untouched=False),
    "slow_enable":    dict(enable_delay=0.4, trigger_untouched=False),
    "needs0.45":      dict(start_min=0.45, trigger_untouched=False),
    "rpt_sign_flip":  dict(rpt_sign=-1.0, trigger_untouched=False, gaps=((30.0, 0.8), (50.0, 1.0))),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg"); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--trials", type=int, default=3); ap.add_argument("--scen", nargs="*")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        kk, vv = kv.split("="); ov[kk] = yaml.safe_load(vv)
    for name in (a.scen or SCEN):
        rs = [run(a.pkg, ov, seed=sd, verbose=a.v and sd == 0, **SCEN[name]) for sd in range(a.trials)]
        agg = {k: float(np.nanmean([r[k] for r in rs])) if not all(np.isnan(r[k]) for r in rs) else float('nan')
               for k in rs[0] if k != 'H'}
        print(f"{name:15s} {fmt(agg)}")
