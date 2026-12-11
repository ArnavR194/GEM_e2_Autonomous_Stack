# GEM e2 Autonomous Stack

Camera-only autonomy for the Polaris GEM e2 research vehicle, written in ROS 2 for UIUC ECE 484
(Principles of Safe Autonomy), Fall 2026. The car follows a painted lane using only its front ZED2
camera, with no GPS or map. It stops for stop signs and crossing pedestrians, then drives on by
itself.

Team: Joe Temple, Arnav Rajesh, Henry Goldin, Dillon Barnes.

## Pipeline

```
ZED2 image
  -> gem_lane_detection             lane mask (ENet or classical) -> bird's-eye view -> circular-arc
                                    lane model -> /lane/path (waypoints 3-10 m ahead)
  -> gem_lane_control               pure pursuit + speed control -> PACMod steering / throttle / brake
gem_pedestrian_sign_detection       YOLOv8n + tracking + stereo depth; is the object in the lane corridor?
  -> gem_stop_logic                 stop / hold / resume state machine -> /behavior/target_speed
```

| Package | What it does |
|---|---|
| [`gem_lane_detection`](src/gem_lane_detection) | Lane segmentation: a SimpleENet retrained on our own labelled track footage (day, dusk and night models), or a classical white-paint detector. The lane lines are modelled as circular arcs in metres, so the tracker can follow the track's tight loops (about 5 m radius) from just one visible line. Includes the labelling, review and training tools. |
| [`gem_lane_control`](src/gem_lane_control) | Pure pursuit with latency compensation, a speed limit based on curvature, a repeatable start-up sequence (engage, release, launch), and coasting through short lane-detection dropouts. Includes bag analysis and lap-simulation scripts. |
| [`gem_pedestrian_sign_detection`](src/gem_pedestrian_sign_detection) | Stop-sign and pedestrian detection and tracking, depth to each object, and a check of whether it is in or beside the lane ahead. |
| [`gem_stop_logic`](src/gem_stop_logic) | State machine for stopping at signs, yielding to pedestrians, resuming, and failing safe when inputs go stale. Unit-tested without ROS. |

Each package README covers its design, parameters, measurements and known limits. Charts and run
statistics are on the [`presentation_metrics`](https://github.com/ArnavR194/GEM_e2_Autonomous_Stack/tree/presentation_metrics/presentation_metrics)
branch.

## Built on `gem_ws`

This repository started from `gem_ws`, the ROS 2 workspace provided by the ECE 484 course staff
for the GEM vehicles. These parts come from `gem_ws` and are not our work:

- `src/basic_launch`: sensor, drive-by-wire and GNSS launch files
- `src/hardware_drivers`: sensor and PACMod drivers. Third-party drivers keep their own licences
  (see the `LICENSE` file in each driver folder).
- `src/vehicle_drivers`: vehicle description, the GNSS pure-pursuit waypoint follower, odometry
  and visualisation
- `src/utilities`: CAN and radar helper scripts

The lane detection started from our ECE 484 MP1 lane-detection assignment: the SimpleENet
architecture, its inference code and the sliding-window fit in `line_fit.py`. We kept the network
architecture, retrained it on the real track, and replaced the sliding-window fit with the arc
tracker.

## Build and run

```bash
cd ~/gem_ws            # this repository
colcon build --symlink-install
source install/setup.bash

# gem_ws drivers first
ros2 launch basic_launch sensor_init.launch.py     # all sensors
ros2 launch basic_launch dbw_only.launch.py        # drive-by-wire + robot state publisher

# our stack: lane detection + control + stop-sign/pedestrian handling
ros2 launch gem_lane_control lane_following.launch.py detector:=enet

# dry run on a recorded bag (never commands the car)
ros2 launch gem_lane_control lane_following.launch.py dry_run:=true use_sim_time:=true
```

Hold LB+RB on the joystick to engage and press LB to disengage. Read
[`src/basic_launch/docs/dbw_instructions.md`](src/basic_launch/docs/dbw_instructions.md) before
driving. More options (speed, lookahead, detector, stop signs on or off) are in
[`src/gem_lane_control/README.md`](src/gem_lane_control/README.md).
