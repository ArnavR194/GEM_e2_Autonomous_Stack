# Stop-sign and pedestrian FSM

This package implements the O4/O5 behavior described in [CONTEXT.md](../../CONTEXT.md).
The core runs without ROS, a GPU, or model weights. A ROS 2 node accepts tracked
obstacles and the existing lane path / PACMod speed report, and publishes behavior
requests for a future camera-following speed controller.

**Status:** implemented and tested with synthetic scenarios. The checkout contains
the lane model, but no obstacle inference node, obstacle prediction logs, or
camera-following speed controller. The obstacle interface below is a **proposed
contract**, not an existing detector topic. This package does not run YOLO, estimate
depth, drive PACMod, or change the GNSS controller.

## States and transitions

| State | Speed request | Exit condition |
| --- | --- | --- |
| `FAILSAFE` | 0, brake requested | Detection, lane, and speed inputs are valid and fresh; reevaluate retained obligations |
| `CRUISE` | Configured cruise speed | Confirmed relevant sign, pedestrian in path, or input fault |
| `STOPPING_SIGN` | Distance-limited speed; 0 if sign distance is lost (unless last seen within `sign_dead_reckon_m` of the stop point, then distance travelled is used) | Near the stopping point and measured speed below threshold continuously for `stopped_confirm_s` |
| `STOPPED_SIGN` | 0, brake requested | Full-stop hold lasts `sign_hold_s`, with valid inputs and no motion; any pedestrian obligation must also finish before resuming |
| `YIELD_PEDESTRIANS` | 0, brake requested immediately | Required number of distinct tracked crossings, every entered track observed outside the path, then a clear corridor for `corridor_clear_s`; any pending sign hold must also finish |
| `RESUME` | Increase target at `resume_accel_mps2` | Cruise speed reached, a new obligation, or an input fault |

```mermaid
stateDiagram-v2
    [*] --> FAILSAFE
    FAILSAFE --> RESUME: fresh inputs, no retained obligation
    RESUME --> CRUISE: cruise speed reached
    CRUISE --> STOPPING_SIGN: same sign confirmed in 3 of 5 frames
    RESUME --> STOPPING_SIGN: confirmed sign
    STOPPING_SIGN --> STOPPED_SIGN: near stop point and measured full stop
    STOPPED_SIGN --> RESUME: stationary hold completed
    CRUISE --> YIELD_PEDESTRIANS: person enters path
    RESUME --> YIELD_PEDESTRIANS: person enters path
    STOPPING_SIGN --> YIELD_PEDESTRIANS: person enters path
    STOPPED_SIGN --> YIELD_PEDESTRIANS: relevant person present, including beside path
    YIELD_PEDESTRIANS --> STOPPING_SIGN: crossings complete, pending sign approach
    YIELD_PEDESTRIANS --> STOPPED_SIGN: crossings complete, pending sign hold
    YIELD_PEDESTRIANS --> RESUME: crossings complete, no pending sign
```

The diagram shows normal transitions. **Any state enters `FAILSAFE` on an input
fault.** Recovery returns to the retained sign or pedestrian obligation, or resumes
if none exists. Priority is input faults > pedestrians > sign > resume/cruise.
Sign progress and pedestrian progress are stored separately, so a priority change
does not discard either obligation. A sign hold may finish while yielding if the
vehicle has actually stopped at the sign's stopping point.

## What the model and reported data must supply

The existing SimpleENet/classical lane detector supplies `/lane/path`; its output
does not identify stop signs or people. `CONTEXT.md` proposes a separate YOLO
detector (COCO `person=0`, `stop sign=11`) with stereo depth. Inspect the actual
training class names if using custom weights; do not assume those numeric IDs.

The obstacle adapter must:

1. Map the trained model's labels to `person` and `stop_sign`, retaining confidence.
2. Associate detections across frames and supply stable track IDs. IDs must be
   unique across both classes and stable throughout the full encounter; frame-local
   detection indices are unsuitable.
3. Estimate metric range from aligned depth, reject invalid depth pixels, and
   transform the camera measurement into `base_link` using the actual camera TF.
   The proposed median over the central box region is an estimator input, not a
   substitute for validating depth. Raw optical Z is not `base_link` forward range.
4. Set `in_path` using the person's footprint against the planned path corridor,
   including vehicle width and a clearance margin. Continue reporting that track
   when it leaves the corridor so the FSM can confirm its exit. A box center alone
   can clear the corridor before the person's body has left it.
5. Set `relevant` for stop signs governing our lane and for pedestrians associated
   with the route/crossing, including people waiting beside the path to cross.
   Unrelated bystanders should not be marked relevant. Signs often sit beside the
   lane, so their `in_path` flag is ignored. An already entered pedestrian must
   remain relevant while exiting.
6. Publish a heartbeat for **every processed frame**, including an empty list when
   inference succeeded with no detections. Preserve the original image timestamp;
   do not stamp old inference results with publication time. A failed inference or
   unavailable depth must not be converted into an empty successful frame.

Existing reported sources, from the bag description in `CONTEXT.md`:

| Source | Use |
| --- | --- |
| `/zed/zed_node/rgb/image_rect_color` | Obstacle inference image and source timestamp |
| `/zed/zed_node/depth/depth_registered` | Aligned stereo depth in metres |
| `/zed/zed_node/rgb/camera_info` and TF | Projection and conversion to vehicle coordinates |
| `/lane/path` (`nav_msgs/Path`, `base_link`) | Path corridor upstream; path freshness here |
| `/pacmod/vehicle_speed_rpt` (`pacmod2_msgs/VehicleSpeedRpt`) | Measured full-stop verification |

No GPS, GNSS heading, or wheel odometry is used.

## Proposed obstacle message

Publish `std_msgs/String` JSON on `/perception/obstacles` for the initial bridge.
Coordinates are in metres relative to `base_link`, midway between the axles. All
timestamps must use the same ROS clock as the lane path and behavior node.

```json
{
  "stamp": 123.45,
  "frame_id": "base_link",
  "objects": [
    {
      "kind": "stop_sign",
      "track_id": "sign-7",
      "confidence": 0.94,
      "forward_m": 8.2,
      "in_path": false,
      "relevant": true
    },
    {
      "kind": "person",
      "track_id": "person-12",
      "confidence": 0.91,
      "forward_m": 6.1,
      "in_path": true,
      "relevant": true
    }
  ]
}
```

An empty successful frame is `{"stamp":123.55,"frame_id":"base_link","objects":[]}`.
`forward_m: null` expresses unavailable distance and forces `FAILSAFE` for a
relevant detection above the confidence threshold. Missing fields, malformed
messages, duplicate/missing IDs, invalid geometry, old source times, or future
timestamps also prevent driving. Detections below the confidence threshold or
marked irrelevant do not create new obligations; they cannot clear an existing one.
This narrow JSON interface can later be replaced by a typed ROS message without
changing `fsm.py`.

## Stop-sign behavior

Confirmation is per track, using distinct source frames, with defaults of 3 hits
in the last 5 frames. Once confirmed, the sign is latched even if inference loses
it. The target speed is capped by:

```text
remaining_m = sign.forward_m - stop_standoff_m
speed_cap = sqrt(2 * decel_mps2 * max(remaining_m - stop_tolerance_m, 0))
```

This is a speed envelope, not a guarantee of achieved braking. Sign range is a
proxy for a stop location because no stop-line detector exists. Calibrate the
standoff against the desired stopping location and vehicle geometry before using
it on the track; the default 3 m is not a measured stop-line offset.

A vehicle stopped far from the sign has not served it. Near the stop point,
absolute reported speed must be at most 0.05 m/s for 0.3 s before the default 3 s
hold starts. Motion restarts the hold. Invalid or stale inputs reset the timing
without removing the obligation. If an approach loses its sign for more than
0.5 s, request zero speed until that track's distance is recovered; elapsed time
does not substitute for seeing the sign again. Exception: a roadside sign leaves the
camera view before the car reaches the stop point. If it was last seen within
`sign_dead_reckon_m` (3 m) of the stop point, the approach continues on measured
distance travelled (reported speed x dt) and the stop can complete without it. Once a valid full stop has begun,
the stationary hold can finish even if the sign leaves view.

After service, that ID stays suppressed while it remains visible. It is eligible
again only after both the 5 s cooldown and 2 s absence conditions. Other sign IDs
can trigger immediately. An ID switch can cause a redundant stop; stable tracking
is part of the detector contract.

## Pedestrian behavior

Any relevant person in the path within 15 m starts a stop immediately. Confirmation
does not delay this stop. At a sign's stopping point, if measured speed is below
the stopped threshold, a relevant person detected within 15 m also starts the wait
**even if they are still beside the path waiting to cross**. This check remains
active during the timed sign hold, so a person appearing later can also trigger it.
Outside-path detections during normal cruise do not start an encounter.

Once triggered, the default project mode waits for **two distinct track IDs** to
enter and then leave the corridor, even when there is an empty interval between
those crossings. Presence alone is not counted as a crossing. The wait stays
latched if the waiting people disappear or the sign's timed hold finishes. If only
one person crosses, it continues waiting for a second, as required by the project
mode. Change `required_pedestrians` to 1 for a one-crossing scenario.

If no relevant pedestrians are detected during the stop, the car can resume after
the normal timed sign hold. If pedestrians trigger the wait, **both** the sign hold
and the crossing/clearance conditions must finish before resuming. Completing the
two-crossing wait does not restart that quota just because the same people remain
visible beside the path while the sign hold finishes.

Each entered track must subsequently be reported outside the path for at least
3 distinct consecutive observed frames spanning at least 0.3 s. Missing,
low-confidence, or invalid observations do not count as exits. Count a track only
once per encounter; its reentry still blocks release. Additional people also
block release. After the count is satisfied and all entered tracks have exited,
the corridor must remain clear for another 0.7 s before resuming.

An entered track that is not seen at all for `ped_lost_s` (3 s) stops blocking the
release. If its last observation was **outside** the path it counts as crossed: people
crossing close in front of the car leave the camera view within a few frames of
leaving the corridor. If it was last seen **inside** the path (tracker dropped it or
gave it a new ID) it is **not** counted. Before this, one lost track held the car
forever, even after two real crossings. Stable IDs are still necessary for
interpreting distinct tracks as distinct people; an ID switch mid-crossing can cost
a crossing (the car then waits for another one) but no longer deadlocks it.

A track that entered the path stays followed while it walks out of the detector's
relevant zone (`relevant: false` but with a distance), so its exit is still confirmed.

While the lane path is stale (people standing on the lane hide its lines), the
state is `FAILSAFE` and the car stays stopped, but crossings are still counted from
the fresh detections. Sign hold time and the clear interval only run once the lane
path is back.

## ROS outputs and controller integration

| Topic | Type | Meaning |
| --- | --- | --- |
| `/behavior/status` | `std_msgs/String` JSON | Atomic decision: control `stamp`, `state`, `target_speed_mps`, `hold_brake`, `reason`, `pedestrians_crossed`, `active_sign_id` |
| `/behavior/target_speed` | `std_msgs/Float32` | Convenience speed request, m/s |
| `/behavior/hold_brake` | `std_msgs/Bool` | Convenience zero-speed brake request |

Use `/behavior/status` as one consistent controller decision; the two convenience
topics have no shared header and can arrive independently. The camera-following
controller must consume the target, apply speed PID/braking, hold the brake at zero
target, and reset throttle integral / inhibit kick-start while stopping. Maintain
the existing joystick/PACMod override behavior. A zero target alone does not brake
the car. Keep FORWARD during the stopped hold as planned in `CONTEXT.md`.

The controller also needs its **own behavior-message watchdog**: brake when the
decision stamp/receipt becomes stale, including if this node exits. A final stop
publication on a graceful shutdown is best effort. This package has no direct
PACMod command publishers. The existing GNSS controller still uses its fixed
`desired_speed` and is not connected to these outputs.

## Run and verify

From the workspace root, run the core scenario suite without additional packages:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/gem_stop_logic python3 -m unittest discover -s src/gem_stop_logic/test -v
```

With the existing ROS 2 / PACMod environment on the car:

```bash
colcon build --symlink-install --packages-select gem_stop_logic
source install/setup.bash
ros2 launch gem_stop_logic stop_logic.launch.py
ros2 topic echo /behavior/status
```

The node stays in `FAILSAFE` until the obstacle adapter, valid lane path, and speed
reports are all present and fresh. For bag replay, give **all** processing nodes
`use_sim_time:=true` and play the bag with `--clock`; the original bag topics alone
do not include obstacle predictions or a lane path. One way to run this node with
simulation time is:

```bash
ros2 run gem_stop_logic stop_logic --ros-args --params-file src/gem_stop_logic/config/stop_logic.yaml -p use_sim_time:=true
```

`config/stop_logic.yaml` exposes the thresholds. Values are offline starting
points, not fitted to training results or validated braking measurements. Choose
confidence/confirmation from held-out prediction logs; measure inference latency,
depth error, stopping response, path margin, and tracker stability on the recorded
route before calibration. The source-age timeout must accommodate measured
end-to-end latency while meeting the controller's stopping budget.

Tests cover noisy and duplicated sign detections, distance-limited approach, true
stationary holds, sign loss, sign rearming, separate pedestrian crossings, missing
tracks, reentry, additional pedestrians, people waiting beside a sign stop,
pedestrians appearing during a hold, normal stops without pedestrians, priority,
stream faults, and recovery.
ROS integration and vehicle behavior require verification in the ROS environment;
`rclpy` and PACMod bindings are not installed in this checkout's Python environment.
