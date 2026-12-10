# Presentation metrics

Charts and numbers for the final presentation, from the bags we have (track_run_1, e2_run2), the
lap sim and the pedestrian sim. **No bag yet has the controller driving**, so the real-car
cross-track / heading error is still missing: see "Final tallies from the MVP bag" below.

Where each chart comes from:
- **Recorded manual drives** (our perception code replayed on the bags): `perception_bags`,
  `e2_run2_timeline`, `stop_sign_range`, `pedestrian_replay`.
- **Simulation** (real controller / stop-logic code, simulated car, camera and pedestrians):
  `sim_xte_lap`, `sim_robustness`, `sim_turn_in`, `pedestrians_two_crossing`.
- **Real frames artificially darkened**: `night_iou`.

## Charts (`charts/`)

| Chart | Source | Headline |
|---|---|---|
| `sim_xte_lap.png` | lap sim, MVP controller | cross-track error RMS 0.13 m, worst 0.36 m over 5 laps; peaks at curve entries |
| `sim_robustness.png` | lap sim, 5 scenarios x 5 laps | never past 0.75 m from lane centre; worst 0.68 m with 15% understeer |
| `sim_turn_in.png` | lap sim, MVP vs previous controller (main) | turn-in lag 0.30 m vs 0.70 m; steering rate 81 vs 89 deg/s |
| `perception_bags.png` | analyze_run, detection replayed on every frame | lane path on 81-87% of frames; e2_run2 gaps <= 4.6 m (controller coasts 5 m) |
| `e2_run2_timeline.png` | same | lane losses cluster at the big circle with sun glare and the cone loop |
| `night_iou.png` | eval_night.py, held-out e2 lap 2 | ENet v3 night: 0.60 IoU at night vs 0.04 for classical |
| `stop_sign_range.png` | YOLO replay on e2_run2 | stop sign tracked from 10 m (depth range limit) to 2.4 m, both passes |
| `pedestrian_replay.png` | YOLO replay on e2_run2 | only people in the 1.3 m corridor make the car yield; bystanders ignored, sign stand filtered |
| `pedestrians_two_crossing.png` | stop-logic sim, 2 people from opposite sides at once | 395/400 resumed after both crossed, 0 early; the 5 misses keep waiting (0.5 m from bumper) |

Caveats worth saying out loud:
- Lap-sim numbers are a closed-loop sim of the real `lane_pure_pursuit` node (ROS mocked, camera
  noise / latency / lane gaps drawn from e2_run2). Trust comparisons, not absolute values.
- The previous controller has lower sim cross-track RMS (0.08 vs 0.13 m) but turns in 0.4 m later,
  which is what took the car off at the cone corners.
- Bags are manual drives. e2_run2 lap 1 is in ENet's training set; track_run_1 is unseen by v3.
- Night IoU uses rendered dusk/night frames (separate renderer from the training augmentation),
  not a real night recording.

## Numbers (`data/`)

- `data/<bag>_<detector>/summary.md`: per-run statistics from `analyze_run.py` (+ its own plots)
- `data/compare/compare.md`: the four runs side by side
- `data/sim.pkl`: lap-sim results (6 scenarios x 5 seeds, MVP and previous controller, with traces)
- `data/peds_mc.json`: two-pedestrian Monte Carlo; `data/peds_e2_run2.json`: YOLO replay records

## Redraw the charts

```
pip install numpy matplotlib
presentation_metrics/scripts/make_charts.sh
```

Regenerate the data (slow: needs the bags, torch, ultralytics, opencv, mcap, mcap-ros2-support):

```
cd src/gem_lane_control
python3 scripts/analyze_run.py analyze <bag_dir> --out ../../presentation_metrics/data/e2_run2_classical --replay-detection classical
python3 scripts/analyze_run.py analyze <bag_dir> --out ../../presentation_metrics/data/e2_run2_enet --replay-detection enet
cd ../../presentation_metrics/scripts
python3 sim_metrics.py ../../src/gem_lane_control/scripts ../../src/gem_lane_control /tmp/old/src/gem_lane_control ../data/sim.pkl
python3 ped_mc.py ../data/peds_mc.json
python3 replay_peds.py ../data/peds_e2_run2.json <e2_run2 bag dir>
```

## Final tallies from the MVP bag

Record an autonomous run with the MVP (`src/gem_lane_control/run_day.md` has the record command and
topic list; it must include `/lane_control/*`, `/pacmod/*`, `/behavior/status`, `/lane/path`), then:

```
cd src/gem_lane_control
python3 scripts/analyze_run.py analyze <mvp_bag> --out ../../presentation_metrics/data/mvp_run --label "MVP run"
python3 scripts/analyze_run.py compare ../../presentation_metrics/data/mvp_run ../../presentation_metrics/data/e2_run2_enet \
    --out ../../presentation_metrics/data/compare_mvp
```

`data/mvp_run/summary.md` then has the real-car numbers for the slides:

| Metric | Where in summary.md |
|---|---|
| cross-track error (RMS, p95, max) | `lateral.all_driving.xte_camera_m` (also per straight / curve) |
| heading error (RMS, p95) | `lateral.all_driving.heading_err_deg` |
| steering smoothness | `lateral.all_driving.steering` (rate, wiggle, reversals/s) |
| speed tracking | `longitudinal.speed_error_rms_m_s`, `speed_mean_m_s` |
| start-up time | `longitudinal.startup_s`, `startup_phases_s` |
| lane loss while driving | `perception_loss` |
| autonomy / takeovers | `system.autonomous_share_pct`, `takeovers` |
| stop signs / pedestrians | `system.stop_sign_stops`, `stop_logic_state_pct` |

`data/mvp_run/plots/` gets the cross-track and heading time series automatically.
