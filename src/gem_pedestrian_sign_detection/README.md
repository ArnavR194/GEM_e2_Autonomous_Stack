# gem_pedestrian_sign_detection

Camera-based detector for **pedestrians** and **stop signs** on the GEM e2 (ZED2 front camera). It covers the perception half of objectives **O4** (stop for a stop sign or crossing pedestrians) and **O5** (resume automatically). It does not decide when to stop or drive the car. It reports what is ahead, how far away it is, and whether it matters, and the stop logic decides what to do.

**Status:** the node runs on the recorded bag and publishes. `in_path` is a box-overlap check against a corridor that follows `/lane/path` (straight ahead when no fresh path). `relevant` needs a distance, and for people also that they are on or beside that corridor. Depth and an optional ground-plane fallback were cross-checked against each other on the bag (agreement within roughly 1 m at 6-10 m); neither has been checked against tape-measured distances, and lateral extents are unchecked. It has not been tested with real crossings or on the car.

## Where it fits

```
ZED image + depth ──> gem_pedestrian_sign_detection ──> /perception/obstacles ─┐
                                                                               │
ZED image ──> gem_lane_detection ──> /lane/path ───────────────────────────────┼──> gem_stop_logic (FSM)
                                                                               │         │
/pacmod/vehicle_speed_rpt ─────────────────────────────────────────────────────┘         v
                                                                                /behavior/status
                                                                                         │
                                                                    camera-following speed controller
                                                                          (NOT WRITTEN YET)
                                                                                         │
                                                                                      PACMod
```

| Package | Role | State |
| --- | --- | --- |
| `gem_lane_detection` | Camera -> `/lane/path` (steering waypoints, `base_link`) | Written, tested offline on `track_run_1` |
| `gem_pedestrian_sign_detection` (this package) | Camera + depth -> `/perception/obstacles` | Written, partly stubbed |
| `gem_stop_logic` | Obstacles + lane path + speed -> `/behavior/status` (target speed, brake hold) | Written, tested with synthetic scenarios only |
| Camera-following controller | `/behavior/status` -> throttle, brake, steering | Not written |

No GPS/GNSS, wheel odometry, or corner cameras are used.

## What the node does

For every synchronized image + depth pair:

1. **Detect** people and stop signs with YOLO (COCO classes `person` = 0, `stop sign` = 11). The node logs `model.names` at startup so the mapping can be confirmed.
2. **Track** them with BoT-SORT (`model.track(..., persist=True)`) so each object keeps an ID across frames. The FSM depends on this: it counts *distinct* pedestrians that cross, and it avoids stopping twice for the same sign. IDs are prefixed by kind (`person-12`, `sign-7`) so they are unique across both classes.
3. **Estimate range.** Take the median of valid depth pixels (finite, > 0) over the middle ~50% of the box. Too few valid pixels means no distance, not a guess. The recorded ZED depth is capped at 10 m from the camera (about 10.4 m `forward_m`), so nothing farther gets a depth distance. If `ground_fallback` is on, a person with no depth gets a position from the ground plane instead (see below).

4. **Convert to the vehicle frame.** Back-project the box center through the ZED intrinsics (`camera_info`) into the optical frame, then transform to `base_link` with TF. Raw depth Z is distance along the camera axis, not forward distance from the car. `base_link` is midway between the axles (x forward, y left).
5. **Classify.** The corridor centre at the object's distance comes from the latest `/lane/path` (received within `lane_path_timeout_s`), starting at the car (origin) and continuing along the path's last segment past its end. Without a fresh path it is straight ahead. `in_path` is true if any part of the box overlaps `±corridor_half_width_m` of that centre. The box's left and right edges are projected at the median depth and transformed through TF. A person is `relevant` only with a distance **and** within `corridor_half_width_m + near_path_margin_m` of the centre (on the route or waiting beside it). Bystanders farther out cannot start a stop; at a stop sign any relevant person makes the car wait for two crossings. A stop sign is relevant whenever it has a distance. A detection with no distance is reported `relevant: false`, so **the FSM ignores it and will not stop for it.** Debug boxes: red = in path, orange = relevant, green = ignored. **Sign-stand veto:** on e2_run2 YOLO called the stop sign on its stand a `person` (0.58-0.66) at 10-13 m, inside the corridor: a pedestrian stop and an endless two-crossing wait. For each relevant person, a second YOLO instance (`sign_veto_conf`, 0 = off) looks for a stop sign in a window around the top of the box; if one sits in the box's upper part the person is dropped. On the bag it vetoed the stand in 6/6 frames and none of 64 real-person frames. A real person standing right behind the sign in the image is dropped too, until they step away from it.
6. **Publish** one message per processed frame on `/perception/obstacles`, stamped with the **original image time**.

### Ground-plane fallback (people only, off by default)

With `ground_fallback:=true`, a person whose box has no valid depth gets a position from the point where the ray through the bottom of the box meets the ground (`z = ground_z` in `base_link`), using camera_info and TF only. Estimates are marked `*` in the debug label. It is skipped for stop signs (elevated) and for boxes whose bottom touches the image edge (feet cut off).

Accuracy depends on camera height and pitch in TF, on `ground_z`, and on flat ground, and range error grows roughly with distance squared. On the bag it agreed with depth within roughly 1 m at 6-10 m, with larger scatter near 10 m. It is not calibrated against tape-measured distances. Calibrate `ground_z` at taped distances before relying on it.

## Interfaces

### Subscriptions

| Topic | Type | Use |
| --- | --- | --- |
| `/zed/zed_node/rgb/image_rect_color` | `sensor_msgs/Image` (bgra8, 640x360) | Detection input and output timestamp |
| `/zed/zed_node/depth/depth_registered` | `sensor_msgs/Image` (32FC1, metres) | Range, aligned to the RGB image |
| `/zed/zed_node/rgb/camera_info` | `sensor_msgs/CameraInfo` | Intrinsics and optical frame name (read once) |
| `/tf`, `/tf_static` | TF | Optical frame -> `base_link` |

The bag's camera topics are Best Effort, so the node subscribes with `qos_profile_sensor_data`. Image and depth are matched with an `ApproximateTimeSynchronizer` (`queue_size=1`, `slop=0.05`): an old frame is worse than a dropped one.

### Publications

| Topic | Type | Meaning |
| --- | --- | --- |
| `/perception/obstacles` | `std_msgs/String` (JSON) | Detections for the FSM. **Do not rename**; `gem_stop_logic` subscribes to it |
| `/perception/debug_image` | `sensor_msgs/Image` | Annotated frame for humans (off on the car) |

### `/perception/obstacles` contract

Coordinates are metres in `base_link`. Timestamps use the ROS clock (sim time during bag replay).

```json
{
  "stamp": 123.45,
  "frame_id": "base_link",
  "objects": [
    {"kind": "person", "track_id": "person-12", "confidence": 0.91,
     "forward_m": 6.1, "in_path": true, "relevant": true},
    {"kind": "stop_sign", "track_id": "sign-7", "confidence": 0.94,
     "forward_m": 8.2, "in_path": false, "relevant": true}
  ]
}
```

Rules the FSM relies on:

- **Heartbeat on every successful frame**, including `"objects": []`. An empty list means "inference worked and nothing is there". A missing message means "fault".
- **Never publish an empty list on failure.** If inference or image conversion throws, the node logs and skips publishing. The FSM then sees stale input and brakes, which is correct.
- **`stamp` is the image time**, not the publish time, so the FSM's freshness checks are honest.
- **`forward_m: null`** means distance unavailable (no valid depth or TF failed). For a relevant detection above the confidence threshold, the FSM treats this as a fault and enters `FAILSAFE`.
- **Keep reporting a track after it leaves the path.** The FSM needs to see a pedestrian exit before it counts the crossing.
- IDs must be stable for the whole encounter. The FSM cannot repair tracker ID switches.

## How the FSM uses it (summary)

Full details are in `gem_stop_logic/README.md`. In brief:

- The FSM stays in `FAILSAFE` (brake) until it has fresh obstacles, a fresh `/lane/path`, and a vehicle speed report.
- A stop sign confirmed in 3 of 5 frames is latched. The target speed is capped by a braking envelope, then a verified full stop starts a 3 s hold, then it resumes. The same sign ID is suppressed afterwards.
- A relevant person in the path within 15 m triggers an immediate stop. It then waits for two distinct tracks to enter and leave the corridor, plus a clear corridor, before resuming.
- A pedestrian who disappears inside the corridor blocks resuming on purpose.

## Setup

Dependencies (pin NumPy and OpenCV so `cv_bridge`, which is built against NumPy 1.x, keeps working):

```bash
pip install "numpy<2" "opencv-python<4.12" ultralytics
sudo apt install ros-humble-tf2-ros ros-humble-tf2-geometry-msgs \
  ros-humble-message-filters ros-humble-cv-bridge
python3 -c "import numpy, cv2; print(numpy.__version__, cv2.__version__)"
python3 -c "from cv_bridge import CvBridge; print('cv_bridge ok')"
```

Ultralytics also needs `lap` for the tracker; it installs it automatically on first use (rerun the node afterwards).

Put the weights in `models/` **before building** so `setup.py` installs them (they are git-ignored):

```bash
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt models/
```

Build:

```bash
cd ~/gem_ws
colcon build --symlink-install --packages-select gem_pedestrian_sign_detection
source install/setup.bash
```

## Run

The launch file loads `config/pedestrian_sign_detection.yaml`, which currently sets `detect_people: false` (stop signs only). `ros2 run` without a params file uses the code defaults (people **and** signs). On the car, `ros2 launch gem_lane_control lane_following.launch.py stop_signs:=true` starts this node, the FSM and the controller together.

```bash
ros2 launch gem_pedestrian_sign_detection pedestrian_sign_detection.launch.py use_sim_time:=true
```

For bag replay, every node must use sim time and the bag must publish the clock (do not use `-l` while testing tracking, because looping resets track state):

```bash
# T1: detector
ros2 run gem_pedestrian_sign_detection pedestrian_sign_node --ros-args -p use_sim_time:=true -p imgsz:=416

# T2: bag (optionally only the topics the detector needs)
ros2 bag play ~/bags/track_run_1 --clock

# T3: lane path (needed once in_path uses it) and FSM
ros2 launch gem_lane_detection lane_detection.launch.py use_sim_time:=true
ros2 run gem_stop_logic stop_logic --ros-args \
  --params-file src/gem_stop_logic/config/stop_logic.yaml -p use_sim_time:=true

# Watch
ros2 topic hz /perception/obstacles
ros2 topic echo /perception/obstacles
ros2 topic echo /behavior/status
rqt_image_view          # /perception/debug_image
```

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `model_path` | installed `models/yolov8n.pt` | YOLO weights |
| `person_conf` | 0.3 | Person cutoff (looser, to be safe) |
| `sign_conf` | 0.5 | Stop sign cutoff |
| `imgsz` | 640 | Inference size. 320-416 is much faster on CPU |
| `target_frame` | `base_link` | Output frame |
| `corridor_half_width_m` | 1.5 | Placeholder `in_path` threshold |
| `max_age_s` | 0.0 (off) | Skip frames older than this. Sim time only |
| `publish_debug` | true | Publish `/perception/debug_image`. Set false on the car |
| `detect_people` | true (config: false) | false = track and report stop signs only |
| `corridor_half_width_m` | 1.3 | `in_path` threshold around the lane path. Compared against the person's box edges. Vehicle half-width (~0.7 m) plus 0.6 m margin; at 1.5 a person walking on the lane line in e2_run2 clipped it |
| `near_path_margin_m` | 2.0 | People within `corridor_half_width_m` + this of the path are relevant (waiting to cross); farther out they are ignored |
| `lane_path_timeout_s` | 1.0 | Use `/lane/path` for the corridor if it arrived within this time, else straight ahead |
| `sign_veto_conf` | 0.4 | Drop a relevant `person` box with a stop sign (this confidence) in its upper part: the sign on its stand. 0 = off. About 10 ms per relevant person on CPU |
| `ground_fallback` | false | People only: estimate position from the ground plane when depth is missing |
| `ground_z` | 0.0 | Road height in `base_link` (m). Uncalibrated. Camera is 1.365 m above `base_link` |
| `debug_ground_compare` | false | Log depth vs ground-plane distance per person, for calibration |

The node's thresholds are deliberately looser than the FSM's. The FSM applies its own confidence threshold and confirmation logic.

## Verifying it works

Move on only when each stage passes.

1. **Startup:** the log shows class 0 = `person`, class 11 = `stop sign`, then `camera_info received, frame=zed_left_camera_optical_frame`.
2. **Plumbing:** `/perception/obstacles` publishes with `stamp` advancing with the bag clock, and `objects` is `[]` when nothing is detected. If it is silent, look for `inference failed` or `TF failed` in the node output.
3. **Detections:** in `/perception/debug_image`, people and signs get the right label. A walking person keeps the same ID for the whole pass. Watch for false positives (poles, shadows).
4. **Distance:** compare `forward_m` with tape-measured distances. Expect an offset of roughly the camera's mounting position ahead of `base_link` (about 0.4 m). `null` on clearly visible people means a depth or TF problem.
5. **Latency:** the node logs frame age every 2 s (sim time). If it grows during a run, frames are piling up behind inference.
6. **FSM:** with all nodes on sim time, `/behavior/status` leaves `FAILSAFE`. A sign visible for several frames leads to `STOPPING_SIGN`. A relevant person in the path leads to `YIELD_PEDESTRIANS`. Killing this node should return the FSM to `FAILSAFE` within its freshness timeout.

Measured so far (laptop, CPU only, no GPU): about 11-15 Hz against a ~29 Hz camera, with occasional gaps of 0.4-0.6 s and one 2.3 s gap. That is too slow and uneven for stable FSM operation, so expect `FAILSAFE` drops until inference is faster. The car's GPU is still an open question.

On the bag, people got depth distances out to about 10.3 m `forward_m`; beyond that there is no depth. Some boxes get none at shorter range because too few valid pixels fall in the central region. The debug label shows `[lat_min,lat_max]` (the box's lateral extent in `base_link`). Check it against a tape live, and check the left/right sign by walking to the car's left.

## Known limitations

- **The corridor is only as good as `/lane/path`:** a person standing on the lane can hide its lines and bend the path. With no fresh path the corridor is straight ahead. Lateral extents are not yet checked against tape.
- **Sign relevance:** every stop sign with a distance is relevant, including ones for cross streets. People are relevant within `near_path_margin_m` of the corridor, so keep bystanders more than ~3.3 m from the lane centre at a stop sign. A detection with no distance is reported irrelevant and the **FSM does not stop for it**. With `ground_fallback` off, a person with no depth at 5-10 m will not stop the car.
- **Depth cap:** recorded depth is limited to 10 m. Raise `depth.max_depth` and relax confidence filtering in the ZED wrapper config for live runs, and verify at 8 m before testing.
- **Confidence mismatch:** this node reports people at `person_conf` 0.3, but the FSM ignores anything under its `confidence_threshold` (0.5). Align them.
- **Ground-plane fallback is uncalibrated** (see above).
- **`track_run_1` may contain no people or stop signs.** Then every message is empty and the interesting paths cannot be tested. Record a bag with a person at tape-measured distances (e.g. 3, 5, 8, 10 m) crossing the path, plus a stop sign in view.
- **Depth and distance are unvalidated** against real ranges. The stop-sign standoff (3 m default in the FSM) is not a measured stop-line offset.
- **CPU-only inference** is slow (see above).
- **No controller yet.** The FSM output does not reach PACMod, so braking behavior cannot be tested.
- **Untested on the car.** For a first on-car run: low speed cap, a driver ready on the override.

## Next steps

1. Subscribe to `/lane/path` and implement the corridor-based `in_path`.
2. Implement `relevant` for signs and pedestrians.
3. Record a bag with real pedestrians and a stop sign, and validate IDs and distances.
4. Get inference to a stable rate (GPU driver, smaller `imgsz`, or an exported model) and measure end-to-end latency for the FSM's timeouts.
5. Write the camera-following controller and a behavior-message watchdog, then calibrate the stop standoff.

## Layout

```
gem_pedestrian_sign_detection/
├── package.xml
├── setup.py
├── setup.cfg
├── resource/gem_pedestrian_sign_detection
├── gem_pedestrian_sign_detection/
│   ├── __init__.py
│   └── pedestrian_sign_node.py     # node (median_depth() is a pure function)
├── launch/
├── config/
├── models/                         # YOLO weights (git-ignored)
├── scripts/
└── test/
```
