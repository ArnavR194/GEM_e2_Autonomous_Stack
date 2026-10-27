# gem_lane_detection

Camera lane detection for the GEM e2 (ZED2 front camera), adapted from our MP1 pipeline.
It covers objectives O1 (detect the drivable region) and O2 (generate waypoints inside it).

```
/zed/zed_node/rgb/image_rect_color
  -> lane mask         classical white-paint detector, or SimpleENet (MP1)
  -> BEV warp          config/bev_config.json (real ZED K + camera pose)
  -> lane_fit          sliding windows, x = Ay^2 + By + C in BEV pixels; either line may be missing
  -> Line smoothing    moving average over 5 frames
  -> centreline        mean of both lines, or one line offset by half the lane width along its normal
  -> /lane/path        nav_msgs/Path in base_link, a waypoint every 0.5 m from 3 to 10 m ahead
```

## Run

```bash
colcon build --symlink-install --packages-select gem_lane_detection
source install/setup.bash
ros2 launch gem_lane_detection lane_detection.launch.py              # classical detector
ros2 launch gem_lane_detection lane_detection.launch.py detector:=enet
ros2 bag play ros_bags/track_run_1                                    # in another terminal
# view /lane/debug_image in rqt_image_view (camera overlay | BEV mask, fits and waypoints)
```

Parameters are in `config/lane_detection.yaml`. `detector:=enet` needs `pip install torch`.

**For the controller:** waypoints are relative to `base_link`, which sits midway between the axles.
Pure pursuit should add 0.87 m to x to measure from the rear axle. Nothing is published while the
lane is lost, so the controller's watchdog must handle a stale `/lane/path`.

## Offline testing (no ROS needed)

```bash
pip install numpy opencv-python mcap mcap-ros2-support   # + torch for --detector enet
python3 scripts/run_on_bag.py ../../ros_bags/track_run_1 --out /tmp/lane_debug --every 5
```

On `track_run_1` (2471 frames, driven by hand across the whole lot):

| detector | both lines | one line | lost |
|---|---|---|---|
| classical | 46% | 28% | 26% |
| SimpleENet (MP1 sim weights, grayscale) | 46% | 29% | 25% |

Both detectors hold the lane on the straights. Almost all of the lost frames are stretches where
the driver crossed lines at steep angles or drove across open pavement with no lane in view. In the
tight loops only one line is usually visible.

## What changed from MP1

| | MP1 (sim) | here |
|---|---|---|
| BEV | sim K/R, BEV from 0 m, mirrored (col 0 = right) | ZED K, pose from `/tf_static`, 3–15 m × ±5 m, col 0 = **left** |
| `lane_fit` | fails unless both lines are found; histogram split at the image centre | either line may be missing; search seeded from last frame; linear fit for short segments |
| side assignment | from the histogram half | matched to the previous frame's lines |
| sanity checks | none | reject line pairs that cross or diverge; reject lane-width outliers (±25% of the prior) |
| network | grayscale `InitialBlock(1, 16)` | `SimpleENet(in_channels=1 or 3)`, conv outputs `out_channels - in_channels` |
| training | class weight 5, no augmentation | class weight 15 + Dice, flip/brightness/colour/blur augmentation (train split only) |
| output | XTE / heading error printed | `nav_msgs/Path` waypoints + debug image |

`models/simple_enet_sim_gray.pth` holds the MP1 weights (grayscale, trained in the sim).
Load it with `model_in_channels: 1`.

## Retraining on the real track

```bash
python3 scripts/extract_bag_frames.py ../../ros_bags/track_run_1 --out data/track --every 10
# fix masks in data/track/masks by hand (delete any that are wrong); classical pseudo-labels are a starting point
python3 scripts/train.py --data data/track --out data/checkpoints
cp data/checkpoints/best.pth models/simple_enet_rgb_track.pth
# then set model_path and model_in_channels: 3 in config/lane_detection.yaml
```

## Regenerating the BEV config

Edit K / R / t or the BEV rectangle in `scripts/generate_bev_config.py`, then run
`python3 scripts/generate_bev_config.py` from this directory. To check it, warp a frame on a
straight: the lines should come out vertical and parallel. With the nominal 2.87° pitch they do,
and the lane width measures about 3.1–3.2 m.

## Known limitations / TODO

- `x = f(y)` cannot represent a line that runs sideways in the BEV, as in the sharp loops or when
  heading across the lane. For the loops, consider fitting in a rotated frame or tracking the
  centreline directly.
- On a lot with several parallel lanes, a single visible line is assigned left/right from the
  previous frame. After a cold start it may lock onto the neighbouring lane.
- The BEV assumes flat ground and a fixed camera pitch. Braking dive will shift the far end.
- Lane width prior is 3.5 m in the config; tape-measure the real track and update it.
