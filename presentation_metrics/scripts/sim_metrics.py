"""Lap sim, two controller versions, 6 scenarios x 5 seeds -> pickle.
Usage: python3 sim_metrics.py SIM_LAP_SCRIPTS_DIR NEW_PKG OLD_PKG out.pkl
(PKG = a gem_lane_control package dir; get an old one with git archive <ref> src/gem_lane_control | tar -x -C /tmp/old)"""
import sys, pickle, numpy as np
sys.path.insert(0, sys.argv[1])          # dir containing sim_lap.py
import sim_lap
versions = {"MVP (night_lane_model)": sys.argv[2], "main (old controller)": sys.argv[3]}
scens = ["nominal", "trigger_ok", "noisy2x", "latency0.25", "bias+0.15m", "understeer0.85"]
out = {}
for vname, pkg in versions.items():
    for sc in scens:
        rs = []
        for seed in range(5):
            try:
                r = sim_lap.run(pkg, {}, seed=seed, **sim_lap.SCEN[sc])
            except Exception as ex:
                print("FAIL", vname, sc, seed, ex, flush=True); continue
            rs.append(r)
        out[(vname, sc)] = rs
        if rs:
            print(vname, sc, sim_lap.fmt({k: float(np.nanmean([r[k] for r in rs])) for k in rs[0] if k != 'H'}), flush=True)
pickle.dump(out, open(sys.argv[4], "wb"))
