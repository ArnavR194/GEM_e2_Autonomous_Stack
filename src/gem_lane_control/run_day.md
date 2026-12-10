# Run day: recording autonomous runs for metrics

Goal: record every autonomous run so `scripts/analyze_run.py` can report

- **cross-track error**: how far the car is from the lane centre
  - *camera*: relative to the lane the car detected (always available)
  - *GNSS*: true error against a hand-driven reference lap (only with option A below)
- **loss of perception**: time and distance driven with no lane detected

There are two options:

- **Option A, with a GNSS reference lap**: gives the true cross-track error. Use it if the GNSS
  check in step 2 passes.
- **Option B, without a reference lap**: camera cross-track error and loss of perception only.
  Use it if the GNSS check fails or there is no time for a reference lap.

Steps 1-2 and the recording command are the same for both.

---

## 1. Every terminal

```bash
cd ~/fa26_ece484_final_project_code_team_DJ_AH   # wherever the repo lives on the car
source install/setup.bash
export VEHICLE_NAME=e2                           # without it the e4 configs are loaded
```

## 2. Bring-up

```bash
# T1: sensors (ZED camera + Septentrio GNSS, both on by default)
ros2 launch basic_launch sensor_init.launch.py

# T2: drive-by-wire drivers
ros2 launch basic_launch dbw_only.launch.py

# T3: GNSS check (Ctrl-C after each)
ros2 topic hz /navsatfix              # expect about 10 Hz
ros2 topic echo /navsatfix --once
```

Read the `echo` output:

| `status.status` | `position_covariance[0]` and `[4]` | meaning | use |
|---|---|---|---|
| 2 | about 0.02 or less | RTK, lane-level (sigma under ~0.15 m) | **Option A** |
| 0 or 1 | about 1 or more | standalone GNSS, 1-2 m error | **Option B** |

## 3. Recording command

The same for every bag. Replace `NAME` with the bag name (`ref_lap`, `run_1`, `run_2`, ...):

```bash
mkdir -p ~/ros_bags && cd ~/ros_bags
ros2 bag record -s mcap -o NAME \
  /zed/zed_node/rgb/camera_info /tf /tf_static \
  /pacmod/vehicle_speed_rpt /pacmod/steering_rpt /pacmod/steering_cmd /pacmod/accel_cmd \
  /pacmod/brake_cmd /pacmod/brake_rpt /pacmod/shift_rpt /pacmod/global_rpt /pacmod/enabled \
  /joystick/brake_value /lane/path /lane/status /lane_control/state /lane_control/phase \
  /lane_control/target_speed /lane_control/cross_track /lane_control/heading_error \
  /lane_control/curvature /lane_control/steer_gain /behavior/status /perception/obstacles \
  /navsatfix /insnavgeod
```

Ctrl-C stops the recording. Add `/zed/zed_node/rgb/image_rect_color` only if you also want the
camera images (about 1.7 GB per minute).

---

## Option A: with a GNSS reference lap

### A1. Reference lap, driven by hand

The lane controller must **not** be running.

1. T4: start the recording command with `-o ref_lap`.
2. Drive **one slow lap by hand**, as centred in the lane as you can, **in the same direction the
   autonomous runs will go**. The antenna is not on the car's centre line, so a lap in the other
   direction shifts the reference.
3. Note the time since the recording started when the lap **starts** (`A`) and **ends** (`B`), in
   seconds. This leaves out driving onto and off the track.
4. Ctrl-C the recording.

### A2. Autonomous runs

```bash
# T5: lane controller (add speed:=1.5 etc. to change the cruise speed)
ros2 launch gem_lane_control lane_following.launch.py
```

For each attempt:

1. T4: start the recording command with `-o run_1` **before** pressing LB+RB.
2. LB+RB on the joystick to engage. Let it drive.
3. LB (or take over) to stop, then Ctrl-C the recording.
4. Next attempt: `run_2`, `run_3`, ... **Keep failed attempts too.**

### A3. Analyze (on a laptop, no ROS)

Copy `~/ros_bags` off the car, then:

```bash
cd src/gem_lane_control
pip install numpy scipy matplotlib mcap mcap-ros2-support

# one run, against the reference lap (A-B from step A1)
python3 scripts/analyze_run.py analyze ~/ros_bags/run_1 --out results/run_1 \
    --reference ~/ros_bags/ref_lap --reference-window A-B

# all runs side by side
python3 scripts/analyze_run.py compare results/run_* --out results/all
```

---

## Option B: without a reference lap

### B1. Autonomous runs

Skip the reference lap and follow **A2** exactly: start the lane controller, then record each
attempt as `run_1`, `run_2`, ...

### B2. Analyze (on a laptop, no ROS)

```bash
cd src/gem_lane_control
pip install numpy scipy matplotlib mcap mcap-ros2-support

python3 scripts/analyze_run.py analyze ~/ros_bags/run_1 --out results/run_1
python3 scripts/analyze_run.py compare results/run_* --out results/all
```

---

## Where the numbers are

`results/run_N/summary.md` (also `summary.json`):

| metric | key | option |
|---|---|---|
| loss of perception: time and distance with no lane, share of the run, episodes, longest | `perception_loss` | A and B |
| cross-track error, camera (RMS, mean, 95th pct, max) | `lateral.all_driving.xte_camera_m` | A and B |
| cross-track error, true (RMS, mean, 95th pct, max) | `lateral.all_driving.xte_gnss_m` | A only |
| GNSS precision; `lane_level: false` means don't trust the GNSS error | `gnss` | A and B |

Also: `results/run_N/timeline.csv` (one row per 50 ms), `results/run_N/plots/` (time plot with lane
losses in red, error histograms) and `results/all/compare.md` (table across runs).

The reference lap is driven by a person, so the true cross-track error includes how well that lap
was centred (about ±0.1-0.2 m). More detail: "Run statistics" in [README.md](README.md).
