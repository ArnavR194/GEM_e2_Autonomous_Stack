"""
Train SimpleENet on real track frames (adapted from MP1 train.py).

Changes from MP1:
  * grayscale or RGB input (--in-channels 1 / 3)
  * --init: fine-tune from existing weights (e.g. the MP1 sim model). Tensors whose shape does
    not match (the first conv when going grayscale -> RGB) are left at their random init.
  * augmentation on the training split only (see dataset.augment_pair), tunable --dropout
  * lane class weight 15 plus a Dice term (lane pixels are ~1% of an image)
  * validation split by blocks of consecutive frames, not randomly (neighbours are near-duplicates)
  * reports lane IoU on validation and keeps best.pth by IoU, not by loss

    python3 scripts/train.py --data data/track --in-channels 1 --init models/simple_enet_sim_gray.pth
    tensorboard --logdir data/runs
"""
import argparse
import os
import sys

import torch
import torchvision
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import rich
from rich.progress import Progress

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dataset import CaptureDataset  # noqa: E402
from gem_lane_detection.simple_enet import SimpleENet  # noqa: E402


# Configurations

WEIGHT_DECAY = 1e-4
TRAIN_VAL_SPLIT = 0.8
CHECKPOINT_EVERY = 5  # epochs
SEED = 484

# lane pixels are ~1% of each image; upweight them so the model does not
# collapse to predicting all background
CLASS_WEIGHTS = torch.tensor([1.0, 15.0])
DICE_WEIGHT = 0.5  # 0 = plain weighted cross-entropy as in MP1


def dice_loss(y, yp, eps=1.0):
    """soft Dice on the lane class"""
    p = torch.softmax(yp, dim=1)[:, 1]
    t = (y == 1).float()
    inter = (p * t).sum(dim=(1, 2))
    return (1 - (2 * inter + eps) / (p.sum(dim=(1, 2)) + t.sum(dim=(1, 2)) + eps)).mean()


def loss_fn(y, yp):
    """
    loss function

    :param y: torch.Tensor [B, H, W]
    :param yp: torch.Tensor [B, num_classes, H, W]
    """
    ce = F.cross_entropy(yp, y, weight=CLASS_WEIGHTS.to(yp.device))
    return ce + DICE_WEIGHT * dice_loss(y, yp) if DICE_WEIGHT > 0 else ce


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def load_matching(model, path):
    """Copy every tensor from `path` whose name and shape match; returns the names skipped."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    skipped = [k for k, v in state.items() if k not in own or own[k].shape != v.shape]
    own.update({k: v for k, v in state.items() if k not in skipped})
    model.load_state_dict(own)
    return skipped


def visualize(what, writer, images, masks, predictions, step, max_images=4):
    """
    concatenates images for tensorboard logging

    :param what: log tag (str)
    :param writer: tensorboard summary writer
    :param images: torch.Tensor [B, C, H, W]
    :param masks: torch.Tensor [B, 1, H, W]
    :param predictions: torch.Tensor [B, 1, H, W]
    :param step: int
    :param max_images: int
    """
    images_rgb = images if images.shape[1] == 3 else images.repeat(1, 3, 1, 1)
    masks_rgb = masks.float().repeat(1, 3, 1, 1)
    preds_rgb = predictions.float().repeat(1, 3, 1, 1)

    data = []
    for i in range(min(max_images, len(images_rgb))):
        data.extend([images_rgb[i], masks_rgb[i], preds_rgb[i]])

    grid = torchvision.utils.make_grid(data, nrow=3)
    writer.add_image(f"Comparison/vis-{what}", grid, global_step=step)


def train(args):
    os.makedirs(args.out, exist_ok=True)
    # created here, not at import: DataLoader workers re-import this module
    # on macOS and would each open an empty event file
    writer = SummaryWriter(args.runs)

    torch.manual_seed(SEED)
    # two views of the same files so only the training split is augmented
    train_view = CaptureDataset(args.data, args.in_channels, augment=True, reviewed_only=args.reviewed_only,
                                night_p=args.night_p)
    val_view = CaptureDataset(args.data, args.in_channels, augment=False, reviewed_only=args.reviewed_only)
    train_idx, val_idx = train_view.time_split(1 - TRAIN_VAL_SPLIT)
    train_dataset = Subset(train_view, train_idx)
    val_dataset = Subset(val_view, val_idx)
    # with night augmentation, best.pth is picked on the mean of day and (fixed) night-relit val IoU
    night_val = None
    if args.night_p > 0:
        night_view = CaptureDataset(args.data, args.in_channels, augment=False,
                                    reviewed_only=args.reviewed_only, night_eval=True)
        night_val = Subset(night_view, val_idx)
    rich.print(f"{len(train_dataset)} train / {len(val_dataset)} val frames, "
               f"{args.in_channels}-channel input, device {DEVICE}")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kw)
    night_loader = DataLoader(night_val, shuffle=False, **loader_kw) if night_val else None

    model = SimpleENet(in_channels=args.in_channels, dropout=args.dropout)
    if args.init:
        skipped = load_matching(model, args.init)
        rich.print(f"initialised from {args.init}" + (f" (random init for {skipped})" if skipped else ""))
    model = model.to(DEVICE)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    step = 0
    best_iou = -1.0

    with Progress() as progress:
        task = progress.add_task("[green]Training ...", total=args.epochs * len(train_loader))
        for epoch in range(1, args.epochs + 1):
            model = model.train()

            train_loss = 0
            val_loss = 0
            inter = union = 0

            for (x, y) in train_loader:
                optimizer.zero_grad()
                x = x.to(DEVICE)
                y = y.to(DEVICE)
                yp = model(x)
                loss = loss_fn(y, yp)
                loss.backward()
                train_loss += loss.item()
                optimizer.step()
                progress.update(task, advance=1)
                step += 1
                writer.add_scalar("Loss/train_batch", loss.item(), step)
            scheduler.step()

            pred = torch.argmax(yp.detach(), dim=1).cpu().unsqueeze(1)
            visualize("train - [image, ground truth, prediction]", writer,
                      x.detach().cpu(), y.detach().cpu().unsqueeze(1), pred, step)

            avg_train_loss = train_loss / len(train_loader)

            model = model.eval()
            for (x, y) in val_loader:
                with torch.no_grad():
                    x = x.to(DEVICE)
                    y = y.to(DEVICE)
                    yp = model(x)
                    loss = loss_fn(y, yp)
                    val_loss += loss.item()
                    p = torch.argmax(yp, dim=1) == 1
                    t = y == 1
                    inter += (p & t).sum().item()
                    union += (p | t).sum().item()

            pred = torch.argmax(yp.detach(), dim=1).cpu().unsqueeze(1)
            visualize("val - [image, ground truth, prediction]", writer,
                      x.detach().cpu(), y.detach().cpu().unsqueeze(1), pred, step)

            avg_val_loss = val_loss / len(val_loader)
            val_iou = day_iou = inter / max(union, 1)
            night_iou = None
            if night_loader is not None:
                n_inter = n_union = 0
                for (x, y) in night_loader:
                    with torch.no_grad():
                        p = torch.argmax(model(x.to(DEVICE)), dim=1) == 1
                        t = y.to(DEVICE) == 1
                        n_inter += (p & t).sum().item()
                        n_union += (p | t).sum().item()
                night_iou = n_inter / max(n_union, 1)
                writer.add_scalar("IoU/val_lane_night", night_iou, step)
                val_iou = (day_iou + night_iou) / 2

            writer.add_scalar("Loss/train", avg_train_loss, step)
            writer.add_scalar("Loss/val", avg_val_loss, step)
            writer.add_scalar("IoU/val_lane", day_iou, step)

            rich.print(f"Epoch {epoch}: Avg Train Loss: {avg_train_loss:.4f} "
                       f"Avg Val Loss: {avg_val_loss:.4f} Val lane IoU: {day_iou:.3f}"
                       + (f" night {night_iou:.3f}" if night_iou is not None else ""))

            if epoch % CHECKPOINT_EVERY == 0:
                torch.save(model.state_dict(), os.path.join(args.out, f"epoch{epoch}.pth"))

            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
                rich.print("[green]  new best val IoU, saved best.pth")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "track"))
    ap.add_argument("--out", default=os.path.join("data", "checkpoints"))
    ap.add_argument("--runs", default=os.path.join("data", "runs"))
    ap.add_argument("--in-channels", type=int, choices=[1, 3], default=1)
    ap.add_argument("--init", default=None, help="weights to fine-tune from (e.g. models/simple_enet_sim_gray.pth)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--night-p", type=float, default=0.0,
                    help="fraction of training frames re-lit as dusk/night (dataset.random_night); "
                         "> 0 also validates on a night-relit copy and picks best.pth on day+night")
    ap.add_argument("--reviewed-only", action="store_true", help="train only on frames saved in review_masks.py")
    try:
        train(ap.parse_args())
        rich.print("[green]Training Complete! :o")
    except KeyboardInterrupt:
        rich.print("[red]Training Interrupted! x_X")
