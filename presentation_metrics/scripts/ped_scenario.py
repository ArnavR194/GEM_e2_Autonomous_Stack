"""End-to-end check: corridor geometry (detector) + StopLogic with production config."""
import sys, random
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src') + '/'
sys.path[:0] = [R + 'gem_stop_logic', R + 'gem_pedestrian_sign_detection']
from gem_stop_logic.fsm import Config, Detection, DetectionFrame, StopLogic
from gem_pedestrian_sign_detection.geometry import classify_person, path_lateral_at

def run(peds, bystanders=(), sign_at=None, drop=0.1, seed=0, T=60, path=None, cruise=1.5, verbose=False):
    """peds: (start_time, world_x, y0, vy) walking across; car starts at x=0."""
    random.seed(seed)
    fsm = StopLogic(Config(cruise_speed_mps=cruise))
    x, v, t, dt = 0.0, 0.0, 0.0, 0.05
    frame = None; log = []; last_state = None; stop_x = None; ids = {}
    nid = [0]
    while t < T:
        t = round(t + dt, 3)
        if abs(t * 10 - round(t * 10)) < 1e-6 and random.random() > drop:   # 10 Hz detector, drops
            objs = []
            for i, (t0, px, y0, vy) in enumerate(peds):
                if t < t0: continue
                y = y0 + vy * (t - t0)
                fwd = px - x
                edge = (fwd - 0.394) * 1.21          # ZED at x=0.394, HFOV 101 deg (fx 263.8 / 640 px)
                lo, hi = y - 0.3, y + 0.3
                # YOLO still detects a person partly in view (>= 0.25 m of them); box cut at the image edge
                if not (1.4 < fwd < 25) or lo > edge - 0.25 or hi < -edge + 0.25:
                    continue
                lo, hi = max(lo, -edge), min(hi, edge)
                c = path_lateral_at(path, fwd)
                inp, near = classify_person(lo, hi, c, HW, 2.0)
                objs.append(Detection('person', f'person-{i}', 0.8, fwd, inp, near))
            for j, (px, y) in enumerate(bystanders):
                fwd = px - x
                if 0.5 < fwd < 25:
                    c = path_lateral_at(path, fwd)
                    inp, near = classify_person(y - 0.3, y + 0.3, c, HW, 2.0)
                    objs.append(Detection('person', f'by-{j}', 0.8, fwd, inp, near))
            if sign_at is not None and 1.0 < sign_at - x < 20:
                objs.append(Detection('stop_sign', 'sign-1', 0.9, sign_at - x, False, True))
            frame = DetectionFrame(t, tuple(objs))
        d = fsm.step(now=t, frame=frame, speed_mps=v, speed_stamp=t, lane_stamp=t)
        # controller: track target, brake 1.5 m/s^2, accelerate 0.5 m/s^2
        v = max(0.0, v - 1.5 * dt) if d.target_speed_mps < v else min(d.target_speed_mps, v + 0.5 * dt)
        x += v * dt
        if d.state != last_state:
            log.append((t, d.state.value, round(x, 2), d.pedestrians_crossed, d.reason))
            last_state = d.state
    return log, x

def show(name, log, x):
    print(f'--- {name}  (car ended at x={x:.1f} m)')
    for e in log: print('   t=%5.1f %-18s x=%6.2f crossed=%d  %s' % e)

# car cruises; ped 1 crosses at world x=12 from right to left starting t=4, ped 2 crosses 6 s later
two = [(4.0, 12.0, -4.0, 1.2), (12.0, 12.0, 4.0, -1.2)]
show('two pedestrians crossing separately', *run(two))
show('only one pedestrian crosses (must keep waiting)', *run(two[:1], T=40))
show('two crossing, 30% frame drops', *run(two, drop=0.3, seed=3))
show('stop sign at 15 m, nobody around', *run([], sign_at=15.0, T=30))
show('stop sign at 15 m, bystander 4.5 m to the side', *run([], bystanders=[(15.0, 4.5)], sign_at=15.0, T=30))
show('stop sign at 15 m (car stops at 12), two people cross 1 m in front of the bumper', *run([(14.0, 14.4, -4, 1.2), (20.0, 14.4, 4, -1.2)], sign_at=15.0, T=45))
show('stop sign, two people cross 3 m ahead of the stop point', *run([(14.0, 15.0, -4, 1.2), (20.0, 15.0, 4, -1.2)], sign_at=15.0, T=45))
# left curve radius 8 m: bystander standing straight ahead 9 m away (off the track on the outside)
import numpy as np
th = np.linspace(0.38, 1.2, 20); curve = np.c_[8*np.sin(th), 8 - 8*np.cos(th)]
show('curve: bystander straight ahead, off the track (path held fixed)', *run([], bystanders=[(9.0, 0.0)], path=curve, T=6))
show('same with the old straight corridor', *run([], bystanders=[(9.0, 0.0)], path=None, T=6))


print('\n######## simultaneous, opposite sides, from +-4 m at 1.2 m/s')
show('cruise: both cross at once 7 m ahead', *run([(4.0, 12.0, -4.0, 1.2), (4.0, 12.0, 4.0, -1.2)]))
show('cruise: 1.2 / 0.9 m/s, 30% frame drops', *run([(4.0, 12.0, -4.0, 1.2), (4.0, 12.0, 4.0, -0.9)], drop=0.3, seed=5))
# stop sign at 15 m: car stops with base_link at ~11.8, bumper at ~13.2; people start walking during the hold
for gap in (0.5, 1.0, 2.0, 3.0):
    x = 13.2 + gap
    for drop, seed in ((0.0, 0), (0.3, 1), (0.3, 2)):
        log, xe = run([(12.5, x, -4, 1.2), (12.5, x, 4, -1.2)], sign_at=15.0, T=40, drop=drop, seed=seed)
        st = [e for e in log if e[1] == 'YIELD_PEDESTRIANS']
        res = [e for e in log if e[0] > (st[0][0] if st else 99) and e[1] in ('RESUME', 'CRUISE')]
        print(f'stop sign, both cross {gap} m in front of the bumper, drops {drop:.0%} seed {seed}: '
              + (f'yield at t={st[0][0]:.1f}, resume at t={res[0][0]:.1f}' if st and res else
                 f'yield={bool(st)} resumed={bool(res)} end x={xe:.1f}  {log[-1]}'))
