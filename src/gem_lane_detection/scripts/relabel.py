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
CONE_DILATE = 21  # px

# Vegetation is darker and more saturated than any pavement. Measured on track_run_1 (HSV):
#   grass    S median 78-89, V 32-89       asphalt  S 28-42, V 82-112
#   bushes   S median 54,    V 31-78       concrete S 5-12,  V 126-153
# Curb, sidewalk and wall-base edges next to vegetation pass the paint test, so blobs that
# mostly border it are dropped. S >= 55 keeps the dark asphalt section (frames 0-800) intact.
# Hue starts at 25, not 5: facing the low sun (e2_run2) the whole road turns amber, H 11-18 and
# S ~54, and with H >= 5 its paint was dropped as "next to vegetation".
VEG_LOWER, VEG_UPPER = np.array([25, 55, 20]), np.array([60, 255, 110])
VEG_DILATE = 7          # px
MAX_VEG_FRAC = 0.5      # drop a blob if more than this fraction of it touches vegetation

# Pillars, door frames and wall corners show up as near-vertical stripes just below the horizon.
# Real paint that far away is never vertical in the image (perspective makes it diagonal).
VERTICAL_DEG = 15       # major axis within this many degrees of vertical
VERTICAL_MAX_BOTTOM = 290  # ... and the blob ends above this row

# Paint in a shadow is lit by the blue sky only: chroma 55-62 inside the car's own shadow on
# e2_run2, above classical.py's chroma_max of 50. Bluish pixels may go up to this.
SHADE_CHROMA_MAX = 90
# The paint nearest the car is wider than classical.py's 15 px top-hat window, so that window
# misses it. A second, wider pass finds it; only below WIDE_TOPHAT_ROW, since further up it also
# picks up bright pavement edges.
WIDE_TOPHAT_KSIZE = 31
WIDE_TOPHAT_ROW = 290

# Paint can't be much thicker than its width seen from the camera at that distance. Flat-ground
# camera model (generate_bev_config.py): ZED f = 263.8 px, cy = 179.6, 1.806 m up, 2.87 deg down.
CAM_F, CAM_CY, CAM_H, CAM_PITCH = 263.8, 179.6, 1.806, np.radians(2.87)
PAINT_W = 0.12          # m
MAX_THICK_RATIO = 2.5   # blob thickness / expected paint width (px) ...
MAX_THICK_FRAC = 0.3    # ... exceeded by more than this fraction of the blob -> not paint

# Dry grass at the pavement edge in low sun (e2_run2): hue ~38-50, S 20-55, below VEG_LOWER's
# S >= 55. A blob whose surroundings are mostly yellow-green is a grass edge, not paint. The hue
# floor of 36 keeps road facing the sun out (H 25-35 at the glare frames).
GRASS_HUE = (36, 60)
GRASS_MIN_S = 20
MAX_GRASS_FRAC = 0.5

# connected-component filter
MIN_AREA = 40          # px; smaller blobs are speckle
MIN_ELONGATION = 4.0   # major / minor axis; paint stripes are long and thin
MAX_FILL = 0.6         # blob area / bounding-box area; a diagonal stripe fills little of its box


def expected_paint_px(rows):
    """width in px of PAINT_W of flat ground seen at image row(s), from the camera model"""
    ang = np.arctan((np.asarray(rows, float) - CAM_CY) / CAM_F) + CAM_PITCH
    dist = CAM_H / np.tan(np.clip(ang, np.radians(0.5), None))
    return CAM_F * PAINT_W / dist


def lane_mask(image: np.ndarray, tophat_thresh: int = 20) -> np.ndarray:
    mask = detect_lane_pixels(image, tophat_thresh=tophat_thresh, horizon_row=HORIZON_ROW,
                              shade_chroma_max=SHADE_CHROMA_MAX)
    mask |= detect_lane_pixels(image, tophat_thresh=tophat_thresh, horizon_row=WIDE_TOPHAT_ROW,
                               tophat_ksize=WIDE_TOPHAT_KSIZE, shade_chroma_max=SHADE_CHROMA_MAX)
    mask[BOTTOM_ROW:] = 0

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    coloured = cv2.inRange(hsv, ORANGE_LOWER, ORANGE_UPPER) | cv2.inRange(hsv, RED_LOWER, RED_UPPER)
    coloured = cv2.dilate(coloured, np.ones((CONE_DILATE, CONE_DILATE), np.uint8))
    mask[coloured > 0] = 0

    veg = cv2.dilate(cv2.inRange(hsv, VEG_LOWER, VEG_UPPER), np.ones((VEG_DILATE, VEG_DILATE), np.uint8))
    grass = ((hsv[:, :, 0] >= GRASS_HUE[0]) & (hsv[:, :, 0] <= GRASS_HUE[1])
             & (hsv[:, :, 1] >= GRASS_MIN_S))

    # close small gaps along the paint before measuring blob shapes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # local thickness (px) of every mask pixel vs. the paint width expected at its row
    thick = 2.0 * cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    too_thick = thick > MAX_THICK_RATIO * expected_paint_px(np.arange(mask.shape[0]))[:, None] + 2.0
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        if np.mean(veg[ys + y, xs + x] > 0) > MAX_VEG_FRAC:
            continue
        if np.mean(too_thick[ys + y, xs + x]) > MAX_THICK_FRAC:
            continue
        y0, y1, x0, x1 = max(y - 4, 0), y + h + 4, max(x - 4, 0), x + w + 4
        ring = cv2.dilate((labels[y0:y1, x0:x1] == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ring &= labels[y0:y1, x0:x1] != i
        if ring.any() and np.mean(grass[y0:y1, x0:x1][ring]) > MAX_GRASS_FRAC:
            continue
        cov = np.cov(np.stack((xs, ys)).astype(np.float32))
        evals, evecs = np.linalg.eigh(cov)  # ascending
        elongation = np.sqrt(evals[1] / max(evals[0], 1e-3))
        major = evecs[:, 1]
        tilt = np.degrees(np.arctan2(abs(major[0]), abs(major[1])))  # 0 = vertical
        if elongation >= MIN_ELONGATION and tilt < VERTICAL_DEG and y + h < VERTICAL_MAX_BOTTOM:
            continue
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
