# gem_lane_control

Camera lane following for the GEM e2 (objective O3). It runs pure pursuit and a speed PID on the
waypoints from `gem_lane_detection`, and needs no GPS.

```
/lane/path (nav_msgs/Path, base_link) ──► lane_pure_pursuit ──► /pacmod/steering_cmd
/pacmod/vehicle_speed_rpt ─────────────►                    ──► /pacmod/accel_cmd, brake_cmd, shift_cmd
joystick LB+RB / LB, PACMod override ──►                    ──► /pacmod/global_cmd
```

## Run

```bash
colcon build --symlink-install --packages-select gem_lane_detection gem_lane_control
source install/setup.bash

# 1. dry run on a bag: computes everything, never commands PACMod
ros2 launch gem_lane_control lane_following.launch.py dry_run:=true use_sim_time:=true
ros2 bag play ros_bags/track_run_1 --clock          # another terminal
# RViz: /lane/path, /lane_control/target_point (base_link); echo /lane_control/state

# 2. on the car (drivers up first: sensor_init + dbw_only from basic_launch)
ros2 launch gem_lane_control lane_following.launch.py                    # classical detector, stops at stop signs
ros2 launch gem_lane_control lane_following.launch.py speed:=2.0         # cruise speed (m/s), no file edits
ros2 launch gem_lane_control lane_following.launch.py look_ahead:=5.0    # lookahead (m): longer turns in earlier, cuts corners
ros2 launch gem_lane_control lane_following.launch.py stop_signs:=false  # lane following only
ros2 launch gem_lane_control lane_following.launch.py detector:=enet     # SimpleENet
# speed: with stop signs on (default) the car cruises at min(desired_speed 2.5, the stop logic's
# cruise_speed_mps 1.0) = 1.0 m/s unless speed:=X is given, which sets both
# LB+RB on the joystick to enable PACMod (a short press is enough: the enable is re-sent until
# /pacmod/enabled reports true, for up to enable_retry_s = 3 s, else an error says what to check).
# Start-up is then the same every time (each step is
# logged as "phase A -> B after N s (why)" and published on /lane_control/phase):
#   ENGAGE (0.8 brake, shift to FORWARD) -> READY (lane path, stop-logic go-ahead, wheel on
#   target) -> RELEASE (brake off) -> LAUNCH (0.3 until the car moves, then +0.5/s up to 0.5)
#   -> RUN (speed control)
# LB to disengage; grabbing the wheel or pedals also disengages.
# Enabled but not moving for > 3 s: the controller logs why ("Not moving for N s: ...").
```

`dbw_joystick` starts `pacmod2_game_control` (manual joystick driving), which publishes its own
PACMod commands; don't run it alongside this controller. `ros2 topic info /pacmod/accel_cmd`
should list only `lane_pure_pursuit` as a publisher.

### Stop signs (`stop_signs:=true`, the default)

Also starts the YOLO detector (`gem_pedestrian_sign_detection`, `detect_people: false`, so stop
signs only) and `gem_stop_logic`, and sets the controller's `speed_limit_topic` to
`/behavior/target_speed`. The controller drives at min(lane speed, stop-logic speed), so:

- approaching a confirmed sign (3 of 5 frames, within 15 m) it slows on a distance cap and stops
  `stop_standoff_m` (3 m) short of the sign, holds 3 s, then ramps back up
- cruise speed becomes the stop logic's `cruise_speed_mps` (1.0 m/s) if that is below `desired_speed`
- the car **will not move while the stop logic is in `FAILSAFE`**: detector frames and the speed
  report must be newer than 0.5 s, and `/lane/path` newer than `lane_timeout_s` (6 s, so lane gaps
  are left to the controller's coasting below). Detector stalls (slow YOLO) brake the car,
  then it ramps back up. Watch `ros2 topic echo /behavior/status` and `/lane_control/state`
  (`stop_speed_limit` = stopped by the stop logic).

Parameters are in `config/e2_lane_pp.yaml`. `desired_speed` is **2.5 m/s** on the straights; the
loops are limited to about 2.2 m/s by `max_lat_accel` (1.0). Values were chosen with
`scripts/sim_lap.py` (see *Lap simulation* below); lower `desired_speed` for first tests if needed.

## What it does each tick (20 Hz)

1. **Lane memory** (`PathMemory`): the last `/lane/path` is kept and, every tick, moved through the
   car's own motion since it arrived (reported speed and the *commanded* front-wheel angle;
   kinematic bicycle model). The steering report is not used here: its sign is unverified on the
   e2, and flipped it turned the remembered path the wrong way through every lane gap (2.5 m off
   the lane in the lap sim).
   - path arrived ≤ 0.3 s ago: **track**. Measured from arrival, not the image stamp: with
     0.1-0.25 s camera latency the image age crossed 0.3 s every other frame, flipping to coast
     (0.8 m/s) and back, which kept the car slow and made it stop repeatedly in the sim.
   - older: **coast**. Follow the remembered path at `hold_speed` (0.8 m/s) for up to
     `coast_distance` (5 m) of driving. The budget is distance, not time, so a car that is stopped
     or creeping while the lane is missing does not use it up, and on a curve the path keeps
     curving with the car.
   - budget used up, or no path yet: **stop**
   On `e2_run2` (new track, low sun) the longest gaps with the arc lane model were 4.2-4.5 m.
   The old rule (hold 0.5 s, assume straight-line motion, then stop) left the car parked on
   curves: a stopped car keeps seeing the same view, so the lane never came back. On
   `track_run_1` every lane gap was bridged within 1.6-3.5 m of driving.
2. **Steering:** shift the waypoints to the rear axle (+0.87 m). Lookahead is
   `ld = 4 m + 2·max(0, v − 2.5)`. The target point is interpolated where the path crosses the
   lookahead circle. Then `κ = 2 sin α / ld`, `δ = atan(L κ)`, mapped to a steering-wheel angle with
   `front2steer` and clamped to ±35° at the wheels. All of this is the same maths as
   `gem_gnss_control`.
   **Curve steering gain (off, `steer_gain_rate: 0.0`):** in the lap sim calibrated on e2_run2 it
   made the rms offset worse in 6 of 6 configurations. When on, in a steady turn the front-wheel angle is multiplied by a gain that is
   learned from how far the car sits from the path (`SteerGainAdapter`, `/lane_control/steer_gain`,
   `/lane_control/cross_track`). Pure pursuit has no integral action, so a car that turns less
   than commanded settles outside the curve: in a closed-loop simulation of the ~5 m loops, 0.4 m
   outside at 90% of the commanded turn and 0.8 m at 80%, with the same result for any lookahead
   from 3 to 6 m. With the gain (rate 0.15) the offset is gone by the second lap and the first lap
   is never worse. It learns only after the curvature has been steady for 1.5 s, because the
   camera can't see the first 3 m and entering a loop the cross-track estimate is off by up to
   1 m. It cannot correct a centreline that lane detection places wrongly.

   **Lookahead:** 4 m from the rear axle (more only above 2.5 m/s); in the lap sim rms offset
   0.12 m vs 0.17-0.24 m at 5 m. A longer lookahead does not
   fix outward drift: it cuts the corner in transitions and makes the drift worse (offset grows
   with lookahead squared). Anything under ~3.9 m behaves the same, because the camera path starts
   3 m ahead of `base_link`.
3. **Target speed:** `min(desired_speed, √(a_lat_max / |κ|), hold speed, external limit)`. It
   slows for the loops and brakes gently if the car is more than 0.3 m/s over.
4. **Speed control:** `throttle_base` (0.3) plus a PID on the speed error (kp 0.4, ki 0.15,
   kd 0.05, integral clamped to +-0.225 throttle), at most 0.8 throttle per second up, Butterworth
   speed filter from `gem_gnss_control`. The GNSS controller's P-only PID (kp 0.6) runs its car at
   2.6 m/s; at our 0.8-1.5 m/s targets it asked for under 0.3 throttle once within 0.5 m/s, less
   than the e2 needs to keep rolling, so the car crawled or stalled after the launch.
   **Launch:** `launch_accel` (0.3, the e2's calibrated value: it starts on a sustained 0.3 but
   not 0.5) until the car moves, then the throttle ramps at 0.5/s up to `max_accel` until 70% of
   the target speed, then hands over to the PID without a jump. A stall in RUN (under 0.1 m/s for
   1 s) goes back to LAUNCH.
5. **Steering smoothing:** the steering-wheel target is low-pass filtered (`steer_filter_tau`,
   0.15 s). Below 0.2 m/s, changes smaller than 30 steering-wheel degrees (~1.4° at the wheels)
   are not sent, so the wheels don't hunt on lane-path noise before the car moves. Most of the
   wiggle is lane noise: replaying `e2_run2`, the commanded wheel rate with `main`'s sliding-window
   tracker was 32°/s median and 805°/s at the 95th percentile, vs 11°/s and 157°/s with the arc
   lane model.
6. **Joystick brake:** an untouched Xbox trigger reads 0.0 on Linux, which `joystick_command`
   turns into exactly 0.5 brake. That value is ignored until the trigger has moved once;
   otherwise the car tries to drive against half brake on startup.
7. **Stopping:** ramp the brake to 0.7 over 1.5 s, keep the last steering command, and once
   stopped **hold 0.6 brake in FORWARD**. The GNSS controller shifts to neutral here, but
   re-shifting needs more than 50% brake, which would block an automatic resume. When the lane
   comes back, it resumes on its own.

**Stop logic hook:** set `speed_limit_topic` to a `std_msgs/Float32` topic and the controller obeys
it. A limit of 0 brakes to a stop. If the topic goes silent for more than 0.5 s, the controller
also stops, as a fail-safe. Milestones 4–5 (stop sign, pedestrians) plug in here.

## Run statistics (presentation numbers)

Record every autonomous run, then turn the bag into statistics, a 20 Hz CSV and plots with
`scripts/analyze_run.py` (no ROS needed: `pip install numpy scipy matplotlib mcap mcap-ros2-support`).

```bash
# record (start before LB+RB so the startup is in it)
ros2 bag record -s mcap -o run_N \
  /zed/zed_node/rgb/camera_info /tf /tf_static \
  /pacmod/vehicle_speed_rpt /pacmod/steering_rpt /pacmod/steering_cmd /pacmod/accel_cmd \
  /pacmod/brake_cmd /pacmod/brake_rpt /pacmod/shift_rpt /pacmod/global_rpt /pacmod/enabled \
  /joystick/brake_value /lane/path /lane/status /lane_control/state /lane_control/phase \
  /lane_control/target_speed \
  /lane_control/cross_track /lane_control/heading_error /lane_control/curvature \
  /lane_control/steer_gain /behavior/status /perception/obstacles /navsatfix /insnavgeod
# add /zed/zed_node/rgb/image_rect_color for replays / ENet training (~1.7 GB per minute)

python3 scripts/analyze_run.py analyze run_N --out results/run_N --sections "cone loop:20-32"
python3 scripts/analyze_run.py compare results/run_M results/run_N --out results/compare
```

`analyze` writes `summary.md` / `summary.json`, `timeline.csv` (one row per 50 ms: speed, target,
steering command and report, cross-track and heading error, path offset and age, lane lost, state,
autonomous flag) and `plots/` (`overview.png`, `distributions.png`, `lane_gaps.png`). `compare`
makes a table and bar charts across runs (for example `main`'s tracker vs the arc model, classical
vs ENet).

### Run-day checklist (cross-track error and loss of perception)

Step-by-step commands for the car, with and without a GNSS reference lap: [run_day.md](run_day.md).

1. **Sensors up with GNSS.** `export VEHICLE_NAME=e2` before `sensor_init`: it also starts the
   Septentrio driver, and without the variable it loads the e4 config.
2. **Check that GNSS is good enough to be ground truth.** `ros2 topic hz /navsatfix` should show
   about 10 Hz. In `ros2 topic echo /navsatfix --once`, `status.status: 2` and
   `position_covariance[0]` and `[4]` under about 0.02 (sigma under ~0.15 m) mean RTK corrections:
   lane-level. `status: 0` with covariances around 1 or more is a standalone fix (1-2 m): the GNSS
   cross-track error is then meaningless, and `analyze` says so under `gnss`. The camera cross-track
   error and the loss-of-perception numbers don't need GNSS.
3. **Record one reference lap.** Drive one slow lap by hand, as centred in the lane as you can,
   **in the same direction as the autonomous runs** (the antenna is not on the centre line, so an
   opposite-direction lap shifts the reference by twice its offset). Record it with the same
   command as a run, e.g. `-o ref_lap`. Note when the lap starts and ends (s from the start of
   the recording) so `--reference-window` can leave out driving onto and off the track.
4. **Record every autonomous run** with the command above, started before LB+RB. One bag per
   attempt, failed ones included (`run_1`, `run_2`, ...).
5. **Analyze** (on a laptop, no ROS):
   ```bash
   python3 scripts/analyze_run.py analyze run_1 --out results/run_1 \
       --reference ref_lap --reference-window 10-80
   python3 scripts/analyze_run.py compare results/run_* --out results/all
   ```
   The numbers to report:
   - cross-track error, true: `lateral.all_driving.xte_gnss_m` (RMS, mean, 95th pct, max)
   - cross-track error, camera: `lateral.all_driving.xte_camera_m` (relative to the detected
     lane, so it misses detection errors)
   - loss of perception: `perception_loss` (time and distance with no lane path newer than
     0.3 s during autonomous driving: total, share, episodes, longest)
   - GNSS quality: `gnss` (fix type, horizontal sigma, `lane_level`)

   The reference lap is driven by a person, so the GNSS error includes how well that lap was
   centred (expect about ±0.1-0.2 m).

| group | statistic | from |
|---|---|---|
| perception | path availability, tracker mode (both / one line / lost), lane width, frame-to-frame path jump 5 m ahead, lane-loss gaps in metres driven, camera-to-path latency, detector time | `/lane/path`, `/lane/status` |
| loss of perception | time and distance with no lane path newer than 0.3 s during autonomous driving: total, share of the run, episodes, longest (whole bag when there is no PACMod data) | `/lane/path`, `/pacmod/*`, speed |
| GNSS | fix type shares, horizontal sigma (median, 95th pct), whether it is lane-level (95th pct ≤ 0.15 m) | `/navsatfix` |
| lateral | cross-track and heading error (RMS, mean, 95th pct, max), per section (straight / curve by path curvature, plus `--sections` windows) | `/lane_control/cross_track`, `heading_error`, `curvature` |
| lateral effort | front-wheel angle RMS, steering-wheel rate RMS / 95th pct, steering travel per metre, wiggle (RMS deviation from a 1 s average), reversals per second, actuator lag and error, lateral acceleration | `/pacmod/steering_cmd`, `steering_rpt`, speed |
| longitudinal | speed error RMS, mean speed, startup time (LB+RB to moving) and time in each start-up phase | `target_speed`, speed, `/pacmod/enabled`, `/lane_control/phase` |
| system | autonomous distance and share, takeovers (override, LB while moving) per km, lane-control states, stop-logic states and stop count | `/pacmod/*`, `/lane_control/state`, `/behavior/status` |

Control statistics only count autonomous driving: PACMod enabled, no override, faster than 0.3 m/s.

**The camera cross-track error is relative to the lane the car detected.** A detection error does
not show up in it. For true error, record GNSS (`/navsatfix`) while the camera drives, plus one slow,
carefully centred lap driven by hand as the reference, and pass that bag as `--reference`: the
cross-track error is then the GNSS distance to the reference lap (GNSS is used for evaluation
only, never for control). Detection accuracy itself: segmentation IoU on hand-checked held-out
frames (see `gem_lane_detection/README.md`).

Older bags without `/lane/path` (e.g. `e2_run2`): `--replay-detection classical|enet` runs lane
detection on the images first, for the perception statistics. On `e2_run2` with the arc model and
the classical detector: path in 87% of frames (both lines 42%, one line 45%), lane width median
3.13 m, path jump 5 m ahead 95th pct 0.16 m, 23 gaps with the longest 4.5 m of driving.

## Tests

```bash
python3 -m pytest test/                       # maths and run statistics: no ROS needed
python3 scripts/replay_on_bag.py ../../ros_bags/track_run_1 --out /tmp/replay.csv --detector classical
```

The unit tests check:
- a straight path gives zero steering
- the left/right sign convention
- pure pursuit on a circle through the rear axle returns that circle's curvature, which validates
  the rear-axle offset
- lookahead interpolation and end cases
- `front2steer` matches the GNSS controller
- the curvature speed limit
- lane memory: states by age and distance driven, and a remembered path staying on a curve
- `steer2front` inverts `front2steer`

`replay_on_bag.py` runs detection and the controller maths over a bag, using the recorded speed,
and reports what would have been commanded. It's open loop: a person was driving in the bag, so it
checks signs, jitter and lane-loss handling, not tracking.

Replay on `track_run_1`, 2471 frames, open loop:

Measured with the old 0.5 s hold (now **coast**; with coasting, `main`'s detector gives 98% track,
2% coast, 0% stop on this bag):

| detector | track | hold | stop | median \|steer\| | frame-to-frame change (median / 95th pct) |
|---|---|---|---|---|---|
| classical | 90% | 2% | 8% | 48° | 0.5° / 47° |
| SimpleENet (`simple_enet_gray_track.pth`) | 84% | 3% | 13% | 46° | 0.4° / 31° |

Steering is in steering-wheel degrees; 48° is about 2° at the front wheels. ENet's steering is
smoother, but it stops more often.

## Lap simulation

`scripts/sim_lap.py` runs the real `lane_pure_pursuit` node (ROS mocked, no ROS needed) around a
course with a 5 m loop, against a camera model calibrated on `e2_run2` (real path lengths, lane-gap
rate and lengths, outlier jumps; `scripts/sim_data/`) and PACMod / e2 models, in seven scenarios
(untouched trigger, operator brake pull, 15% understeer, 0.15 m camera offset, 2x noise, 0.25 s
latency, flipped steering report).

```bash
python3 scripts/sim_lap.py . --trials 3                       # this config
python3 scripts/sim_lap.py . --set desired_speed=2.0 look_ahead=5.0
git archive <commit> src/gem_lane_control | tar -x -C /tmp/old && python3 scripts/sim_lap.py /tmp/old/src/gem_lane_control
```

Results, 3 seeds per scenario (lap = time to finish the ~100 m course):

| version | moving after LB+RB | finished | lap | mean speed | rms / max offset |
|---|---|---|---|---|---|
| `arnav_lane_detec` (0bc092f) | never unless the brake trigger is pulled (6.8 s with a pull at 4 s) | 3/21 | 132 s | 0.88 m/s | 0.24 / 0.59 m |
| `arc_lane_control` (fe53c30) | 5.3 s | 21/21 | 115-132 s | 0.87 m/s | 0.27-0.34 / 0.85 m |
| this branch | 3.2 s | 21/21 | 50-54 s | 2.0 m/s | 0.07-0.28 / 0.58 m |

## Not yet verified

- **Not built with colcon or run under ROS 2:** there was no ROS on the dev machine. Check on the
  car's computer first, in dry run.
- **Closed-loop testing is simulation only** (`scripts/sim_lap.py`, below). Its longitudinal e2
  model is a guess; trust the comparisons, not the absolute numbers.
- **Steering jumps on re-acquire:** when the lane comes back after being lost, the commanded
  steering can jump by hundreds of degrees at the wheel. PACMod's `angular_velocity_limit`
  (4 rad/s) spreads that over about 2 s, and by then the car is normally stopped.
- **Coasting is open-loop:** for up to 4 m the car follows remembered geometry, with no camera
  confirmation. Odometry from the speed report and steering is accurate to tens of centimetres over
  that distance, but the remembered path itself may already be wrong. Lower `coast_distance` if
  the lane detection is unreliable.
