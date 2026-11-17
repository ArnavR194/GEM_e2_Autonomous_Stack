"""
Dump camera frames from a bag into a SimpleENet training set, with pseudo-label masks from the
classical detector as a starting point for hand-correction.

    python3 scripts/extract_bag_frames.py ../../ros_bags/track_run_1 --out data/track --every 10

Writes data/track/images/<bag>_<i>.png and data/track/masks/<bag>_<i>.png (lane = 255).
Review the masks before training: delete or repaint wrong ones (e.g. building edges, cones).
Only frames that still have a mask are used by dataset.py.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_on_bag import add_camera_args, camera_frames, resolve_camera_args  # noqa: E402
from gem_lane_detection.classical import detect_lane_pixels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--out", default=os.path.join("data", "track"))
    ap.add_argument("--every", type=int, default=10)
    add_camera_args(ap)  # --vehicle e4: OAK topic, undistorted + resized like the node sees it
    ap.add_argument("--horizon-row", type=int, default=190,
                    help="zero the pseudo-label above this row (sky / buildings)")
    args = ap.parse_args()
    resolve_camera_args(args)

    img_dir = os.path.join(args.out, "images")
    mask_dir = os.path.join(args.out, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    bag_name = os.path.basename(os.path.normpath(args.bag))
    n = 0
    for i, (_, img) in enumerate(camera_frames(args)):
        if i % args.every:
            continue
        name = f"{bag_name}_{i:05d}.png"
        cv2.imwrite(os.path.join(img_dir, name), img)
        mask = detect_lane_pixels(img, horizon_row=args.horizon_row) * 255
        cv2.imwrite(os.path.join(mask_dir, name), mask)
        n += 1
    print(f"wrote {n} frames to {args.out}")


if __name__ == "__main__":
    main()
