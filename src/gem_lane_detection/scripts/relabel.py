"""
Generate lane masks for a dataset folder (adapted from MP1 relabel.py).

MP1 thresholded white as V >= 190, S <= 40 in HSV. That does not work on the real track: in
track_run_1 the paint's median V is ~181 (25th percentile ~157), while the brightest 10% of the
concrete is V >= 154, so no global V threshold separates paint from road. This keeps MP1's
structure (white threshold -> horizon cut -> speckle removal) but makes the threshold relative:
paint must be brighter than the road around it (classical.detect_lane_pixels), then
connected-component filtering keeps only long thin blobs (paint) and drops patches (glare,
building bases, car bumpers near the horizon).

    python3 scripts/relabel.py --dataset_path data/track

Overwrites data/track/masks/<name>.png for every image (lane = 255). Review the result with
scripts/review_masks.py before training.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_detection.classical import detect_lane_pixels  # noqa: E402


# The ZED is pitched ~3 deg down; the BEV's far edge (15 m) is image row ~199 of 360 and the
# horizon itself ~166. Anything above HORIZON_ROW is buildings / cars / sky, never usable lane.
HORIZON_ROW = 205
# The hood / its shadow edge shows in the bottom rows of some frames. The BEV's near edge (3 m) is
# row ~343, so nothing below BOTTOM_ROW is used by the pipeline anyway.
BOTTOM_ROW = 345

# cones and barrier tape have white reflective bands; drop paint candidates next to orange / red
ORANGE_LOWER, ORANGE_UPPER = np.array([0, 120, 100]), np.array([22, 255, 255])
RED_LOWER, RED_UPPER = np.array([165, 120, 100]), np.array([179, 255, 255])
CONE_DILATE = 15  # px

# connected-component filter
MIN_AREA = 40          # px; smaller blobs are speckle
MIN_ELONGATION = 4.0   # major / minor axis; paint stripes are long and thin
MAX_FILL = 0.6         # blob area / bounding-box area; a diagonal stripe fills little of its box


def lane_mask(image: np.ndarray) -> np.ndarray:
    mask = detect_lane_pixels(image, horizon_row=HORIZON_ROW)
    mask[BOTTOM_ROW:] = 0

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    coloured = cv2.inRange(hsv, ORANGE_LOWER, ORANGE_UPPER) | cv2.inRange(hsv, RED_LOWER, RED_UPPER)
    coloured = cv2.dilate(coloured, np.ones((CONE_DILATE, CONE_DILATE), np.uint8))
    mask[coloured > 0] = 0

    # close small gaps along the paint before measuring blob shapes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        cov = np.cov(np.stack((xs, ys)).astype(np.float32))
        evals = np.sort(np.linalg.eigvalsh(cov))
        elongation = np.sqrt(evals[1] / max(evals[0], 1e-3))
        fill = area / float(w * h)
        # long thin blobs are paint; a diagonal stripe also has a sparse bounding box
        if elongation >= MIN_ELONGATION or fill <= MAX_FILL and max(w, h) > 30:
            keep[i] = True
    return (keep[labels] * 255).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate lane masks for a dataset folder")
    parser.add_argument("--dataset_path", default=os.path.join("data", "track"))
    args = parser.parse_args()

    img_dir = os.path.join(args.dataset_path, "images")
    mask_dir = os.path.join(args.dataset_path, "masks")
    os.makedirs(mask_dir, exist_ok=True)

    names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    for name in names:
        image = cv2.imread(os.path.join(img_dir, name))
        cv2.imwrite(os.path.join(mask_dir, name), lane_mask(image))

    print(f"Wrote {len(names)} masks to {mask_dir}")
