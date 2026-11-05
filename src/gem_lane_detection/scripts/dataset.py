import os
import sys
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_detection.model_utils import preprocess, MODEL_INPUT_SIZE  # noqa: E402


# ---- augmentation ------------------------------------------------------------------------
# Geometric transforms move image and mask together; photometric ones touch only the image.
# Each one models something the real camera sees that ~250 frames from one sunny run do not
# cover well.

def random_affine(image, mask, rng):
    """Small zoom / shift / roll: speed-dependent pitch, bumps, the car sitting off-centre."""
    h, w = image.shape[:2]
    scale = rng.uniform(0.9, 1.1)
    angle = rng.uniform(-3, 3)                     # deg, camera roll
    tx = rng.uniform(-0.06, 0.06) * w              # lateral offset in the lane
    ty = rng.uniform(-0.03, 0.03) * h              # pitch change moves the horizon
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # same border mode as the image, or reflected paint at the edges would be labelled background
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return image, mask


def random_shadow(image, rng):
    """Dark polygon across the road: building, tree and the car's own shadow."""
    h, w = image.shape[:2]
    n = rng.integers(3, 6)
    pts = np.stack((rng.uniform(0, w, n), rng.uniform(h * 0.4, h, n)), axis=1).astype(np.int32)
    shade = np.zeros((h, w), np.uint8)
    cv2.fillPoly(shade, [cv2.convexHull(pts)], 255)
    shade = cv2.GaussianBlur(shade, (21, 21), 0).astype(np.float32)[..., None] / 255.0
    factor = rng.uniform(0.4, 0.8)
    return image * (1 - shade * (1 - factor))


def random_glare(image, rng):
    """Bright radial blob: low sun / lens flare washing out the paint."""
    h, w = image.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.7)
    r = rng.uniform(0.15, 0.4) * w
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[..., None]
    return image + blob * rng.uniform(40, 120)


def random_cutout(image, rng, max_boxes=3):
    """
    Grey/noise boxes over the image, mask unchanged (random erasing). Forces the net to use the
    line's context instead of a few pixels, so it keeps a line through a pedestrian's legs or a
    cone. Boxes are kept small so it does not learn to invent lines on blank road.
    """
    h, w = image.shape[:2]
    for _ in range(rng.integers(1, max_boxes + 1)):
        bw, bh = int(rng.uniform(0.03, 0.12) * w), int(rng.uniform(0.03, 0.12) * h)
        x, y = int(rng.uniform(0, w - bw)), int(rng.uniform(h * 0.4, h - bh))
        image[y:y + bh, x:x + bw] = rng.uniform(60, 200, size=(1, 1, 3))
    return image


def augment_pair(image, mask, rng):
    # left/right flip: a mirrored lane is still a lane
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.7:
        image, mask = random_affine(np.ascontiguousarray(image), np.ascontiguousarray(mask), rng)

    img = image.astype(np.float32)
    # exposure: brightness / contrast / gamma (sun vs. shade, ZED auto-exposure)
    img = img * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4)
    # white balance cast
    img = img * rng.uniform(0.9, 1.1, size=3)
    if rng.random() < 0.4:
        img = random_shadow(img, rng)
    if rng.random() < 0.2:
        img = random_glare(img, rng)
    # sensor noise
    if rng.random() < 0.5:
        img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # blur: motion (horizontal while turning) or defocus
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5, 7]))
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:
            img = cv2.filter2D(img, -1, np.full((1, k), 1.0 / k))
    if rng.random() < 0.3:
        img = random_cutout(img, rng)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class CaptureDataset(Dataset):
    """
    Same layout as MP1 (data/<name>/images/<i>.png, masks/<i>.png with lane = 255) minus the poses.
    Images are fed through the same preprocess() as inference, in grayscale or RGB.
    """
    def __init__(self, src: str, in_channels=3, augment=False, reviewed_only=False) -> None:
        self._image_dir = os.path.join(src, "images")
        self._mask_dir = os.path.join(src, "masks")
        self._in_channels = in_channels
        self._augment = augment
        self._rng = None  # created per DataLoader worker in __getitem__
        # only frames that have both an image and a mask (rejected frames have neither)
        ids = sorted(
            f for f in os.listdir(self._mask_dir)
            if f.endswith(".png") and os.path.isfile(os.path.join(self._image_dir, f))
        )
        if reviewed_only:
            with open(os.path.join(src, "reviewed.txt")) as f:
                reviewed = {line.strip() for line in f}
            ids = [i for i in ids if i in reviewed]
        self._ids = ids

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int):
        name = self._ids[idx]
        image = cv2.imread(os.path.join(self._image_dir, name))
        mask = cv2.imread(os.path.join(self._mask_dir, name), cv2.IMREAD_GRAYSCALE)
        if self._augment:
            if self._rng is None:
                # torch gives every worker a different initial seed; a generator made in
                # __init__ would be copied into each worker and repeat the same augmentations
                self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
            image, mask = augment_pair(image, mask, self._rng)
        x = torch.from_numpy(preprocess(image, self._in_channels))
        mask = cv2.resize(mask, MODEL_INPUT_SIZE, interpolation=cv2.INTER_NEAREST)
        y = torch.from_numpy((mask > 127).astype(np.int64))
        return x, y

    def time_split(self, val_frac=0.2, block=10):
        """
        Train / val index lists split by blocks of consecutive frames. Neighbouring frames are
        near-duplicates, so MP1's random_split leaks the training set into validation and makes
        val loss look better than it is.
        """
        period = max(int(round(1 / val_frac)), 2)
        train_idx, val_idx = [], []
        for i in range(len(self)):
            (val_idx if (i // block) % period == period - 1 else train_idx).append(i)
        return train_idx, val_idx
