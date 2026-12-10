#!/usr/bin/env bash
# Redraw every chart in ../charts from the saved data in ../data (seconds, no bags needed).
# Needs: pip install numpy matplotlib
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
$PY chart_static.py . ../charts ../data/peds_mc.json        # night_iou, pedestrians_two_crossing
$PY chart_sim.py    . ../charts ../data/sim.pkl             # sim_xte_lap, sim_robustness
$PY chart_extra.py  . ../charts ../data/sim.pkl ../data/peds_e2_run2.json   # sim_turn_in, stop_sign_range, pedestrian_replay
$PY chart_bags.py   . ../data ../charts                     # perception_bags, e2_run2_timeline
echo "charts written to $(cd ../charts && pwd)"
