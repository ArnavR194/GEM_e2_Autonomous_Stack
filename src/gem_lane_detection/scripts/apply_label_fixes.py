"""
Apply per-frame label corrections (erase boxes, relabel thresholds, rejected frames) on top of
relabel.py output. The fixes live in a JSON file so every correction is visible and re-runnable.

    python3 scripts/relabel.py --dataset_path data/track
    python3 scripts/apply_label_fixes.py scripts/label_fixes_track_run_1.json --dataset_path data/track

Frame keys are frame numbers within the bag; file names are <bag>_<frame:05d>.png. Running it
twice is harmless (erasing is idempotent; rejected frames already moved are skipped). It only
touches the frames it lists, so masks hand-edited in review_masks.py for other frames are kept.
"""
import argparse
import json
import os
import shutil
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relabel import lane_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixes")
    ap.add_argument("--dataset_path", default=os.path.join("data", "track"))
    ap.add_argument("--bag", default="track_run_1")
    args = ap.parse_args()

    with open(args.fixes) as f:
        fixes = json.load(f)
    img_dir = os.path.join(args.dataset_path, "images")
    mask_dir = os.path.join(args.dataset_path, "masks")
    name = lambda frame: f"{args.bag}_{int(frame):05d}.png"  # noqa: E731

    n_relabel = n_erase = n_reject = 0
    for frame, thresh in fixes.get("relabel_thresh", {}).items():
        img_fn = os.path.join(img_dir, name(frame))
        if os.path.isfile(img_fn):
            cv2.imwrite(os.path.join(mask_dir, name(frame)), lane_mask(cv2.imread(img_fn), thresh))
            n_relabel += 1

    for frame, boxes in fixes.get("erase", {}).items():
        if frame.startswith("_"):
            continue  # section label
        mask_fn = os.path.join(mask_dir, name(frame))
        if not os.path.isfile(mask_fn):
            continue
        mask = cv2.imread(mask_fn, cv2.IMREAD_GRAYSCALE)
        for x0, y0, x1, y1 in boxes:
            mask[y0:y1, x0:x1] = 0
        cv2.imwrite(mask_fn, mask)
        n_erase += 1

    rej = os.path.join(args.dataset_path, "rejected")
    for frame in fixes.get("reject", []):
        for sub in ("images", "masks"):
            src = os.path.join(args.dataset_path, sub, name(frame))
            if os.path.isfile(src):
                os.makedirs(os.path.join(rej, sub), exist_ok=True)
                shutil.move(src, os.path.join(rej, sub, name(frame)))
                n_reject += sub == "images"

    print(f"relabelled {n_relabel}, erased boxes in {n_erase}, rejected {n_reject} frames")


if __name__ == "__main__":
    main()
