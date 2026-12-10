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


def random_vignette(image, rng):
    """Darker corners: lens falloff, stronger once the ZED opens up at dusk."""
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return image * (1 - rng.uniform(0.1, 0.45) * np.clip(r2 / 2, 0, 1))[..., None]


def random_haze(image, rng):
    """Low contrast towards the horizon: dusk haze, a fogged / dirty windscreen."""
    h, w = image.shape[:2]
    far = np.clip(1 - np.arange(h, dtype=np.float32) / h * rng.uniform(1.0, 1.6), 0, 1)
    amount = (far * rng.uniform(0.15, 0.5))[:, None, None]
    return image * (1 - amount) + amount * rng.uniform(90, 200)


def _light(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)).astype(np.float32)


def random_night(image, rng):
    """
    Dusk / night as the ZED sees it (float32 BGR in, float32 out). The daytime frames are re-lit:
      1. ambient light drops (x0.05-0.45) with a darker gamma;
      2. the car's headlights light a pool on the near road that fades with distance (paint
         still reflects, so near lines stay visible and far ones fade into the dark);
      3. street / oncoming lights: bright blooming points above the road, plus their glow on it;
      4. colour washes out, with a sodium-orange or cold-blue tint;
      5. sensor noise (shot + read) in the dark signal, then often the camera's auto-gain lifts
         the image back to a normal brightness and amplifies that noise with it;
      6. longer exposure: motion blur.
    """
    h, w = image.shape[:2]
    horizon = h * rng.uniform(0.42, 0.55)
    img = image * rng.uniform(0.05, 0.45)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(1.0, 1.8)

    rows = np.clip((np.arange(h, dtype=np.float32) - horizon) / (h - horizon), 0, 1)[:, None]
    if rng.random() < 0.75:                       # headlight pool, brightest at the bottom centre
        cols = np.arange(w, dtype=np.float32)[None, :]
        spread = rng.uniform(0.3, 0.7) * w
        lateral = np.exp(-((cols - w / 2 - rng.uniform(-0.08, 0.08) * w) / spread) ** 2)
        pool = rows ** rng.uniform(0.8, 2.5) * lateral
        img = img * (1 + pool[..., None] * rng.uniform(0.8, 3.0))
    for _ in range(int(rng.integers(0, 4))):     # street / oncoming lights
        cx, cy = rng.uniform(0, w), rng.uniform(0.15 * h, horizon + 0.05 * h)
        colour = (np.array([0.45, 0.8, 1.0]) if rng.random() < 0.5      # sodium (BGR)
                  else np.array([1.0, 1.0, 1.0]))
        img = img + _light(h, w, cx, cy, rng.uniform(3, 12))[..., None] * 255 * colour
        img = img + _light(h, w, cx, cy, rng.uniform(25, 70))[..., None] * rng.uniform(20, 80) * colour
        if rng.random() < 0.6:                    # its glow on the road below
            glow = _light(h, w, cx, rng.uniform(horizon, h), rng.uniform(0.1, 0.3) * w)
            img = img * (1 + glow[..., None] * rng.uniform(0.3, 1.5) * colour)

    grey = img.mean(axis=2, keepdims=True)
    img = grey + (img - grey) * rng.uniform(0.2, 0.8)
    img = img * (np.array([0.75, 0.92, 1.12]) if rng.random() < 0.5
                 else np.array([1.1, 1.0, 0.9])) * rng.uniform(0.95, 1.05, size=3)

    shot = rng.uniform(0.3, 1.2)
    read = rng.uniform(1.0, 4.0)
    img = img + rng.normal(0, 1, img.shape) * (read + shot * np.sqrt(np.clip(img, 0, None)))
    if rng.random() < 0.6:                        # auto-exposure / gain back up to a normal mean
        target = rng.uniform(50, 110)
        img = img * min(target / max(float(img.mean()), 1.0), 8.0)
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5, 7, 9]))
        img = cv2.filter2D(img.astype(np.float32), -1, np.full((1, k), 1.0 / k))
    return img


def augment_pair(image, mask, rng, night_p=0.0):
    # left/right flip: a mirrored lane is still a lane
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.7:
        image, mask = random_affine(np.ascontiguousarray(image), np.ascontiguousarray(mask), rng)

    img = image.astype(np.float32)
    if rng.random() < 0.4:
        img = random_shadow(img, rng)
    if rng.random() < night_p:
        img = random_night(img, rng)
    else:
        # exposure: brightness / contrast / gamma (sun vs. shade, ZED auto-exposure)
        img = img * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4)
        # white balance cast
        img = img * rng.uniform(0.9, 1.1, size=3)
        if rng.random() < 0.2:
            img = random_glare(img, rng)
        if rng.random() < 0.15:
            img = random_haze(img, rng)
        # sensor noise
        if rng.random() < 0.5:
            img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
    if rng.random() < 0.3:
        img = random_vignette(img, rng)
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
    def __init__(self, src: str, in_channels=3, augment=False, reviewed_only=False,
                 night_p=0.0, night_eval=False) -> None:
        self._image_dir = os.path.join(src, "images")
        self._mask_dir = os.path.join(src, "masks")
        self._in_channels = in_channels
        self._augment = augment
        self._night_p = night_p
        # validation copy re-lit as night, the same way every epoch (seeded by frame index)
        self._night_eval = night_eval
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
            image, mask = augment_pair(image, mask, self._rng, self._night_p)
        elif self._night_eval:
            rng = np.random.default_rng(10_000 + idx)
            image = np.clip(random_night(image.astype(np.float32), rng), 0, 255).astype(np.uint8)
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
