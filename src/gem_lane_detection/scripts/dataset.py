import os
import sys
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, random_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gem_lane_detection.model_utils import preprocess, MODEL_INPUT_SIZE  # noqa: E402


class CaptureDataset(Dataset):
    """
    Same layout as MP1 (data/<name>/images/<i>.png, masks/<i>.png with lane = 255) minus the poses.
    Images are fed through the same preprocess() as inference, in grayscale or RGB.
    """
    def __init__(self, src: str, in_channels=3, augment=False) -> None:
        self._image_dir = os.path.join(src, "images")
        self._mask_dir = os.path.join(src, "masks")
        self._in_channels = in_channels
        self._augment = augment
        # only frames that have a mask (hand-labelled or pseudo-labelled)
        self._ids = sorted(
            os.path.splitext(f)[0] for f in os.listdir(self._mask_dir) if f.endswith(".png")
        )

    def __len__(self) -> int:
        return len(self._ids)

    def _augment_pair(self, image, mask):
        rng = np.random
        # left/right flip: the lane looks the same mirrored
        if rng.rand() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        # brightness / contrast (sun vs. shade, auto-exposure)
        alpha = rng.uniform(0.6, 1.4)
        beta = rng.uniform(-40, 40)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255)
        # small colour cast (white balance)
        image = np.clip(image * rng.uniform(0.9, 1.1, size=3), 0, 255).astype(np.uint8)
        # blur (motion / focus)
        if rng.rand() < 0.3:
            image = cv2.GaussianBlur(image, (5, 5), 0)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int):
        name = self._ids[idx]
        image = cv2.imread(os.path.join(self._image_dir, f"{name}.png"))
        mask = cv2.imread(os.path.join(self._mask_dir, f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if self._augment:
            image, mask = self._augment_pair(image, mask)
        x = torch.from_numpy(preprocess(image, self._in_channels))
        mask = cv2.resize(mask, MODEL_INPUT_SIZE, interpolation=cv2.INTER_NEAREST)
        y = torch.from_numpy((mask > 127).astype(np.int64))
        return x, y

    def split(self, s: float):
        s = min(max(s, 0), 1)
        n_train = int(len(self) * s)
        n_val = len(self) - n_train
        return random_split(self, [n_train, n_val])
