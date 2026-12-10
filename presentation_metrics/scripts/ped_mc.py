"""Monte Carlo: two pedestrians crossing from opposite sides at once. Usage: python3 ped_mc.py out.json"""
import json, os, random, sys, io, contextlib
OUTF = sys.argv[1] if len(sys.argv) > 1 else 'peds_mc.json'
RES = []
HW = 1.3   # corridor half width (pedestrian_sign_detection.yaml)
sys.argv = ['x']
with contextlib.redirect_stdout(io.StringIO()):
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ped_scenario.py')).read())
for where in ('cruise', 'sign'):
    for gap in ((0.5, 1.0, 1.5, 2.0, 3.0) if where == 'sign' else (2.0, 4.0, 7.0)):
        ok = early = 0; waits = []
        for seed in range(50):
            rnd = random.Random(seed)
            v1, v2 = rnd.uniform(0.8, 1.6), rnd.uniform(0.8, 1.6)
            t0 = (12.5 if where == 'sign' else 4.0) + rnd.uniform(-0.5, 0.5)
            x = (13.2 + gap) if where == 'sign' else (5.5 + 1.4 + gap)   # cruise: car stops ~x 5.5
            peds = [(t0, x, -4.0, v1), (t0 + rnd.uniform(0, 0.6), x, 4.0, -v2)]
            log, xe = run(peds, sign_at=15.0 if where == 'sign' else None, T=45,
                          drop=rnd.uniform(0, 0.3), seed=seed)
            ys = [e for e in log if e[1] == 'YIELD_PEDESTRIANS']
            if not ys: continue
            rs = [e for e in log if e[0] > ys[0][0] and e[1] in ('RESUME', 'CRUISE')]
            out = max(t0 + (4 - 1.8) / v1 + 3.6 / v1, t0 + (4 - 1.8) / v2 + 3.6 / v2)  # both out of corridor
            if rs:
                ok += 1; waits.append(rs[0][0] - out)
                early += rs[0][0] < out
        w = sorted(waits)
        RES.append(dict(where=where, gap=gap, ok=ok, early=early, waits=waits))
        print(f'{where:6s} crossing {gap:.1f} m ahead of {"bumper" if where=="sign" else "stopped bumper"}: '
              f'resumed {ok}/50, resumed before both clear {early}, wait after clear: '
              f'median {w[len(w)//2]:.1f}s max {w[-1]:.1f}s' if w else f'{where} {gap}: none resumed')
json.dump(RES, open(OUTF, 'w'))
