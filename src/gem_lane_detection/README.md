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
# 1. frames from each bag (every 10th frame ~ 3 per second)
python3 scripts/extract_bag_frames.py ../../ros_bags/track_run_1 --out data/track --every 10
# 2. auto-label (MP1 relabel.py, adapted to real lighting)
python3 scripts/relabel.py --dataset_path data/track
# 3. fix labels by hand: paint/erase with the mouse, x rejects a frame (needs GUI opencv-python)
python3 scripts/review_masks.py --dataset_path data/track
# 4. train: grayscale fine-tuned from the MP1 sim weights
python3 scripts/train.py --data data/track --reviewed-only \
    --in-channels 1 --init models/simple_enet_sim_gray.pth --out data/checkpoints
cp data/checkpoints/best.pth models/simple_enet_gray_track.pth
# 5. set model_path (and model_in_channels) in config/lane_detection.yaml, then compare end to end:
python3 scripts/run_on_bag.py ../../ros_bags/track_run_1 --out /tmp/enet --detector enet \
    --model models/simple_enet_gray_track.pth --in-channels 1
```

**Why MP1's labelling had to change:** MP1 thresholded white as V ≥ 190, S ≤ 40 in HSV. On the
real track the paint's median V is about 181, and the brightest 10% of the concrete is V ≥ 154. No
global threshold separates the two. `relabel.py` keeps MP1's steps (white threshold → horizon cut →
speckle removal) but asks whether a pixel is brighter than the road around it. It then keeps only
long, thin blobs and drops anything next to orange or red (cone bands, barrier tape) and the hood
rows. What it still gets wrong is mostly building bases, curbs and pavement-pad edges near the
horizon. Fix those in `review_masks.py`.

**Augmentation** (`dataset.augment_pair`, training split only):

| transform | models |
|---|---|
| horizontal flip, small zoom/shift/roll (mask moves with it) | car off-centre, pitch from braking, bumps |
| brightness, contrast, gamma, colour cast | sun vs. shade, ZED auto-exposure |
| random shadow polygons | buildings, trees, the car's own shadow |
| radial glare | low sun washing out paint |
| Gaussian noise, defocus / motion blur | sensor noise, turning at speed |
| cutout boxes (mask unchanged) | pedestrians or cones over a line: forces use of context |

**Dropout:** SimpleENet already has ENet's spatial dropout (0.01 in stage 1, 0.1 after).
`--dropout` sets the later value. Raise it to 0.2–0.3 if train IoU climbs while val IoU stalls.

**Validation** is split in blocks of 10 consecutive frames, not randomly. Neighbouring frames are
near-duplicates, so a random split (as in MP1) makes val scores look better than they are.
`best.pth` is chosen by val lane IoU.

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
