# gem_lane_detection

Camera lane detection for the GEM e2 (ZED2 front camera), adapted from our MP1 pipeline.
It covers objectives O1 (detect the drivable region) and O2 (generate waypoints inside it).

```
/zed/zed_node/rgb/image_rect_color
  -> lane mask         classical white-paint detector, or SimpleENet (MP1)
  -> BEV warp          config/bev_config.json (real ZED K + camera pose)
  -> line tracking     each line a circular arc (or straight) in metres, fitted to the paint in a
                       band around last frame's arc; a missing line is re-acquired from the paint
                       segment whose arc lies ~half a lane width from the car (any direction)
  -> smoothing         moving average over 5 frames
  -> centreline        each line moved half a lane width toward the car (an exact concentric arc)
  -> /lane/path        nav_msgs/Path in base_link, a waypoint every 0.5 m from 3 to 10 m ahead
```

### Why arcs (sharp corners)

The loops on the track have a lane-centre radius of only ~5 m (outer line ~7 m, inner ~3.5 m). In
the BEV the outer line crosses in front of the car and runs sideways, and the inner line is
mostly out of view. The original MP1-style fit (a polynomial `col = f(row)` found with windows
stepping up the image) cannot follow that: it lost the line or grabbed other paint, and one bad
line offset by half a lane put the path off the track. Arcs fix both: a circle can run in any
direction, and offsetting a circle by half a lane gives the exact centre arc, so one visible line
is enough. Paint is only fitted up to `fit_range` (8 m): one arc cannot follow a straight that turns
into a loop across the whole BEV, and the controller only looks ~4-8 m ahead.

`track_run_1`, classical detector (straights: frames 0-650, 1250-1650; first loop: 650-1050):

| | before | arcs |
|---|---|---|
| first loop: frames with a path | 94% | 99.8% |
| first loop: centreline crosses lane paint (3-8 m) | 35% | 0% |
| both loops: centreline crosses lane paint | 32% | 2.7% |
| first loop: steering-wheel change per frame, 95th pct (`replay_on_bag.py`) | 211 deg | 2.7 deg |
| straights: frames with a path / crossing paint | 100% / 0% | 100% / 0% |

Large parts of the second loop and the loop exits are driven across the lot rather than along a
lane (approaching the painted circle from outside, cutting across lines). The estimator now
reports `lost` there instead of a path, so the controller stops; before, it produced a path that
crossed paint about a third of the time.

Tuning parameters (`config/lane_detection.yaml`): `fit_range`, `min_radius`, `search_band`,
`extrapolate`.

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

| detector | val lane IoU | both lines | one line | lost |
|---|---|---|---|---|
| classical (default) | – | 48% | 32% | 20% |
| SimpleENet, MP1 sim weights (`simple_enet_sim_gray.pth`) | – | 52% | 21% | 27% |
| **SimpleENet grayscale, fine-tuned on corrected labels** (`simple_enet_gray_track.pth`) | **0.77** | 49% | 23% | 27% |

The fine-tuned model was trained for 30 epochs from the MP1 weights, on 239 corrected frames of
`track_run_1` (see Retraining below). Its val IoU went from 0.60 (uncorrected labels) to 0.77.
End to end it holds both lines as often as the classical detector, but it reports lost more
often. So **classical stays the default** and `detector:=enet` uses the new model.

Caveats:
- **No held-out test.** Every number here comes from the bag the model was trained on, which
  covers one sunny run. Record another run to test properly.
- **"Lost" is not simply bad.** Most lost frames are stretches where the driver cut across lines or
  crossed open pavement with no lane in view, where reporting lost is correct.
- **The own-lane check removed false locks.** These numbers include it (see Known limitations).
  Before it, both detectors could lock onto the neighbouring lane and still count as "found".

## What changed from MP1

| | MP1 (sim) | here |
|---|---|---|
| BEV | sim K/R, BEV from 0 m, mirrored (col 0 = right) | ZED K, pose from `/tf_static`, 3–15 m × ±5 m, col 0 = **left** |
| line fit | sliding windows + `x = f(y)` polynomial; fails unless both lines are found | circular arcs in metres (`arc_model.py`), tracked in a band around last frame's arc; either line may be missing; re-acquired in any direction |
| side assignment | from the histogram half | matched to the previous frame's lines |
| sanity checks | none | per line: on its own side 0.2–0.72 lane widths from the car, radius ≥ 2.5 m, ≤ 60° to the car; pairs: not crossed, width 0.65–1.35× and matching centrelines; lane-width outliers (±25% of the prior) ignored |
| network | grayscale `InitialBlock(1, 16)` | `SimpleENet(in_channels=1 or 3)`, conv outputs `out_channels - in_channels` |
| training | class weight 5, no augmentation | class weight 15 + Dice, flip/brightness/colour/blur augmentation (train split only) |
| output | XTE / heading error printed | `nav_msgs/Path` waypoints + debug image |

**`simple_enet_gray_track_v3_night.pth` (default for `detector:=enet`, use it after dark):**
v2 fine-tuned for 40 epochs on the same frames (`data/train_v2`) with half of the training
frames re-lit as dusk / night (`--night-p 0.5`, `dataset.random_night`); best.pth is picked on
the mean of day and night-relit val IoU (epoch 28: day 0.803, night 0.689). Held-out lap 2 of
`e2_run2`, lane pixel IoU inside the BEV source region, the night columns re-lit by a separate
renderer (`eval_night`: linear light, Poisson photon noise, headlight pool, auto-exposure; not
the training augmentation):

| detector | day | dusk | night + headlights | dark |
|---|---|---|---|---|
| classical | 0.619 | 0.044 | 0.045 | 0.029 |
| `simple_enet_gray_track_v2.pth` | 0.622 | 0.620 | 0.141 | 0.000 |
| `simple_enet_gray_track_v3_night.pth` | 0.635 | 0.634 | 0.603 | 0.446 |

The classical detector's white-paint thresholds fail as soon as the light drops, so after dark
launch with `detector:=enet`. These night numbers come from rendered frames; no night bag has
been recorded yet. Record one and check before trusting it.

**`simple_enet_gray_track_v2.pth`:** fine-tuned from
`simple_enet_gray_track.pth` for 30 epochs on track_run_1 (239 corrected frames) plus lap 1 of
`e2_run2` (270 auto-labelled frames, new track, low sun); best val lane IoU 0.81 (epoch 22).
Lap 2 of `e2_run2` was held out completely:

| detector | pixel IoU vs auto-labels | path (arc model) | path on paint | longest gap |
|---|---|---|---|---|
| classical | 0.601 | 89% | 5.3% | 4.6 m |
| `simple_enet_gray_track.pth` | 0.556 | 89% | 4.5% | 4.6 m |
| `simple_enet_gray_track_v2.pth` | 0.599 | 88% | 4.3% | 4.6 m |

v2 is better than v1 on the new track and level with classical, so classical stays the default
detector. Both comparisons lean towards classical: the lap 2 labels come from `relabel.py` (built
on the classical detector) and "on paint" uses the classical mask as the paint reference.
Hand-checking the lap 2 labels with `review_masks.py` would make the test fair.

`models/simple_enet_sim_gray.pth` holds the MP1 weights (grayscale, trained in the sim).
Load it with `model_in_channels: 1`.

## Retraining on the real track

```bash
# 1. frames from each bag (every 10th frame ~ 3 per second)
python3 scripts/extract_bag_frames.py ../../ros_bags/track_run_1 --out data/track --every 10
# 2. auto-label (MP1 relabel.py, adapted to real lighting)
python3 scripts/relabel.py --dataset_path data/track
# 3. apply the recorded per-frame corrections (track_run_1: 77 frames with erase boxes,
#    13 faint-paint frames relabelled at a lower threshold, 9 frames rejected)
python3 scripts/apply_label_fixes.py scripts/label_fixes_track_run_1.json --dataset_path data/track
# 3b. optional: fix anything else by hand with the mouse (needs GUI opencv-python)
python3 scripts/review_masks.py --dataset_path data/track
# 4. train: grayscale fine-tuned from the MP1 sim weights
python3 scripts/train.py --data data/track --reviewed-only \
    --in-channels 1 --init models/simple_enet_sim_gray.pth --out data/checkpoints
cp data/checkpoints/best.pth models/simple_enet_gray_track.pth
# v2: a new bag gets its own folder (relabel.py overwrites every mask in the folder it is given),
# then train on a folder of symlinks to both (data/train_v2), starting from the v1 weights:
python3 scripts/extract_bag_frames.py ~/bags/e2_run2 --out data/e2_run2 --every 10
python3 scripts/relabel.py --dataset_path data/e2_run2
python3 scripts/train.py --data data/train_v2 --in-channels 1 \
    --init models/simple_enet_gray_track.pth --out data/ck_v2_gray
# v3 (night): same data, half the frames re-lit as dusk / night; also validates on a night copy
python3 scripts/train.py --data data/train_v2 --in-channels 1 --night-p 0.5 --epochs 40 \
    --init models/simple_enet_gray_track_v2.pth --out data/ck_v3_night --runs data/runs/v3_night
# 5. set model_path (and model_in_channels) in config/lane_detection.yaml, then compare end to end:
python3 scripts/run_on_bag.py ../../ros_bags/track_run_1 --out /tmp/enet --detector enet \
    --model models/simple_enet_gray_track.pth --in-channels 1
```

**New-track labelling (e2_run2), in `relabel.py`:** paint in the car's own shadow is lit only by
the blue sky (chroma 55-62), so bluish pixels may reach chroma 90 (`classical.detect_lane_pixels`
`shade_chroma_max`, off by default so the live detector is unchanged); a second, 31 px top-hat
pass below row 290 finds the wide paint nearest the car; blobs much thicker than paint can be at
their distance are dropped; and the vegetation hue floor is 25 (facing the low sun the whole road
turns amber, H 11-18, and its paint was being dropped).

**Why MP1's labelling had to change:** MP1 thresholded white as V ≥ 190, S ≤ 40 in HSV. On the
real track the paint's median V is about 181, and the brightest 10% of the concrete is V ≥ 154. No
global threshold separates the two. `relabel.py` keeps MP1's steps (white threshold → horizon cut →
speckle removal) but asks whether a pixel is brighter than the road around it. It then keeps only
long, thin blobs and drops anything next to orange or red (cone bands, barrier tape), blobs that
mostly border vegetation (curbs, sidewalk and wall-base edges), and the hood rows. What it still
gets wrong is pedestrians' legs, some building bases and pillars, and bright pavement-pad edges near
the horizon. For `track_run_1` those are erased in `label_fixes_track_run_1.json`. For a new bag,
use `review_masks.py`, or add a fixes file the same way.

**Augmentation** (`dataset.augment_pair`, training split only):

| transform | models |
|---|---|
| horizontal flip, small zoom/shift/roll (mask moves with it) | car off-centre, pitch from braking, bumps |
| brightness, contrast, gamma, colour cast | sun vs. shade, ZED auto-exposure |
| random shadow polygons | buildings, trees, the car's own shadow |
| radial glare | low sun washing out paint |
| Gaussian noise, defocus / motion blur | sensor noise, turning at speed |
| cutout boxes (mask unchanged) | pedestrians or cones over a line: forces use of context |
| haze (contrast falls towards the horizon), vignetting | dusk haze, fogged windscreen, lens falloff |
| `--night-p`: dusk / night re-lighting (`random_night`) | after dark: ambient x0.05-0.45 + darker gamma, headlight pool fading with distance, street / oncoming lights with bloom and road glow, washed-out sodium or blue tint, shot + read noise then auto-gain (noise amplified), long-exposure motion blur |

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

- **Single-line mode uses the lane-width estimate.** In the loops only the outer line is visible,
  so the centre is placed `lane_width / 2` inside it. The estimate starts at the `lane_width` prior
  (3.5 m) and only updates while both lines are visible (it settles at ~3.05-3.1 m on
  `track_run_1`). Tape-measure the track and set the prior.
- **Lines are tracked without vehicle motion.** Each frame searches 0.4 m around last frame's
  arc. That is fine at walking speed and 30 Hz; at higher speed or a lower frame rate, widen
  `search_band` or feed in odometry.
- **Paint under the car is never a lane boundary.** A line closer than 0.2 lane widths (~0.7 m)
  is rejected, so the car stops (lane lost) rather than following a line it is driving over.
- **Neighbouring lane (fixed, keep an eye on it):** on a lot with parallel lanes, the tracker used
  to lock onto the next lane. At `track_run_1` frame 0, the cold start took the strongest line (a
  far edge line), and the controller would have steered about 420° left on a straight. Now the cold
  start takes the nearest line on each side. Every frame, a line is also rejected unless it is within
  −0.15…0.85 lane widths of the car on its own side. The regression test is in `test/test_lane_fit.py`.
- The BEV assumes flat ground and a fixed camera pitch. Braking dive will shift the far end.
- Lane width prior is 3.5 m in the config; tape-measure the real track and update it.
