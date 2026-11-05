"""
Review and hand-correct lane masks (needs the GUI build: pip install opencv-python, not -headless).

    python3 scripts/review_masks.py --dataset_path data/track [--start 0] [--unreviewed]

The window shows the image with the mask in red (left) and the raw image (right).

  mouse left drag    paint lane            mouse right drag   erase
  [ / ]              brush smaller/larger  z                  undo last stroke
  space / d          save + next           a                  save + previous
  x                  reject frame (moved to rejected/, not used for training)
  r                  reset to auto-label (relabel.lane_mask)
  c                  clear mask            t                  toggle overlay
  q / Esc            save + quit

Every frame you save is added to reviewed.txt; train.py --reviewed-only trains on just those.
Tips: label the full width of the paint, follow lines through small gaps (shadows, a pedestrian's
feet), and erase building edges, curbs and cone bands. Ignore paint above the horizon cut.
"""
import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relabel import lane_mask  # noqa: E402

SCALE = 2  # display zoom; 640x360 frames -> 1280x720 painting area
WINDOW = "review_masks"


class Reviewer:
    def __init__(self, root, unreviewed_only=False):
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")
        self.rej_dir = os.path.join(root, "rejected")
        self.reviewed_fn = os.path.join(root, "reviewed.txt")
        os.makedirs(self.mask_dir, exist_ok=True)

        self.reviewed = set()
        if os.path.isfile(self.reviewed_fn):
            with open(self.reviewed_fn) as f:
                self.reviewed = {line.strip() for line in f if line.strip()}

        self.names = sorted(f for f in os.listdir(self.img_dir) if f.endswith(".png"))
        if unreviewed_only:
            self.names = [n for n in self.names if n not in self.reviewed]

        self.brush = 4
        self.overlay = True
        self.drawing = 0  # 0 = idle, 255 = painting, -1 = erasing (stored as 0 in the mask)
        self.history = []

    # ---- per-frame state --------------------------------------------------------------
    def load(self, idx):
        self.idx = idx
        name = self.names[idx]
        self.image = cv2.imread(os.path.join(self.img_dir, name))
        mask_fn = os.path.join(self.mask_dir, name)
        if os.path.isfile(mask_fn):
            self.mask = cv2.imread(mask_fn, cv2.IMREAD_GRAYSCALE)
        else:
            self.mask = lane_mask(self.image)
        self.mask = np.where(self.mask > 127, 255, 0).astype(np.uint8)
        self.history = []

    def save(self):
        name = self.names[self.idx]
        cv2.imwrite(os.path.join(self.mask_dir, name), self.mask)
        if name not in self.reviewed:
            self.reviewed.add(name)
            with open(self.reviewed_fn, "a") as f:
                f.write(name + "\n")

    def reject(self):
        name = self.names[self.idx]
        os.makedirs(os.path.join(self.rej_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.rej_dir, "masks"), exist_ok=True)
        shutil.move(os.path.join(self.img_dir, name), os.path.join(self.rej_dir, "images", name))
        mask_fn = os.path.join(self.mask_dir, name)
        if os.path.isfile(mask_fn):
            shutil.move(mask_fn, os.path.join(self.rej_dir, "masks", name))
        del self.names[self.idx]

    # ---- editing ----------------------------------------------------------------------
    def stroke(self, x, y):
        value = 255 if self.drawing == 255 else 0
        cv2.circle(self.mask, (x // SCALE, y // SCALE), self.brush, value, -1)

    def on_mouse(self, event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.history.append(self.mask.copy())
            self.drawing = 255 if event == cv2.EVENT_LBUTTONDOWN else -1
            self.stroke(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.stroke(x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing = 0

    def render(self):
        view = self.image.copy()
        if self.overlay:
            view[self.mask > 0] = (0, 0, 255)
        view = cv2.resize(view, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        raw = cv2.resize(self.image, None, fx=SCALE / 2, fy=SCALE / 2)
        raw = np.vstack((raw, np.zeros((view.shape[0] - raw.shape[0], raw.shape[1], 3), np.uint8)))
        name = self.names[self.idx]
        tag = "reviewed" if name in self.reviewed else "auto"
        text = f"{self.idx + 1}/{len(self.names)} {name} [{tag}] brush {self.brush}"
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return np.hstack((view, raw))

    # ---- main loop --------------------------------------------------------------------
    def run(self, start=0):
        if not self.names:
            print("nothing to review")
            return
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.load(min(start, len(self.names) - 1))
        while True:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                self.save()
                break
            elif key in (ord(" "), ord("d")):
                self.save()
                if self.idx + 1 < len(self.names):
                    self.load(self.idx + 1)
                else:
                    print("last frame reached")
            elif key == ord("a"):
                self.save()
                self.load(max(self.idx - 1, 0))
            elif key == ord("x"):
                self.reject()
                if not self.names:
                    break
                self.load(min(self.idx, len(self.names) - 1))
            elif key == ord("r"):
                self.history.append(self.mask.copy())
                self.mask = lane_mask(self.image)
            elif key == ord("c"):
                self.history.append(self.mask.copy())
                self.mask[:] = 0
            elif key == ord("z") and self.history:
                self.mask = self.history.pop()
            elif key == ord("["):
                self.brush = max(1, self.brush - 1)
            elif key == ord("]"):
                self.brush = min(30, self.brush + 1)
            elif key == ord("t"):
                self.overlay = not self.overlay
        cv2.destroyAllWindows()
        print(f"{len(self.reviewed)} frames reviewed (listed in {self.reviewed_fn})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_path", default=os.path.join("data", "track"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--unreviewed", action="store_true", help="only show frames not yet reviewed")
    args = ap.parse_args()
    Reviewer(args.dataset_path, args.unreviewed).run(args.start)
