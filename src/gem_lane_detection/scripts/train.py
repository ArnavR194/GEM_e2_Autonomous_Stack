"""
Train SimpleENet on real track frames (adapted from MP1 train.py).

Changes from MP1: RGB input (IN_CHANNELS = 3), augmentation on the training split only, lane class
weight 15 (lane pixels are ~1% of an image) plus an optional Dice term, and a configurable dataset.

    python3 scripts/train.py --data data/track --out data/checkpoints
    tensorboard --logdir data/runs

Build the dataset with scripts/extract_bag_frames.py, then fix the pseudo-label masks by hand.
Copy the best checkpoint to models/ and set model_path / model_in_channels in the config.
"""
import argparse
import os
import sys

import torch
import torchvision
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import rich
from rich.progress import Progress

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dataset import CaptureDataset  # noqa: E402
from gem_lane_detection.simple_enet import SimpleENet  # noqa: E402


# Configurations

IN_CHANNELS = 3
BATCH_SIZE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 30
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
    train_view = CaptureDataset(args.data, IN_CHANNELS, augment=True)
    val_view = CaptureDataset(args.data, IN_CHANNELS, augment=False)
    split_train, split_val = train_view.split(TRAIN_VAL_SPLIT)
    train_dataset = Subset(train_view, split_train.indices)
    val_dataset = Subset(val_view, split_val.indices)
    rich.print(f"{len(train_dataset)} train / {len(val_dataset)} val frames, {IN_CHANNELS}-channel input")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    model = SimpleENet(in_channels=IN_CHANNELS).to(DEVICE)
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    step = 0
    best_val_loss = float("inf")

    with Progress() as progress:
        task = progress.add_task("[green]Training ...", total=EPOCHS * len(train_loader))
        for epoch in range(1, EPOCHS + 1):
            model = model.train()

            train_loss = 0
            val_loss = 0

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

            pred = torch.argmax(yp.detach(), dim=1).cpu().unsqueeze(1)
            visualize("val - [image, ground truth, prediction]", writer,
                      x.detach().cpu(), y.detach().cpu().unsqueeze(1), pred, step)

            avg_val_loss = val_loss / len(val_loader)

            writer.add_scalar("Loss/train", avg_train_loss, step)
            writer.add_scalar("Loss/val", avg_val_loss, step)

            rich.print(f"Epoch {epoch}: Avg Train Loss: {avg_train_loss:.4f} Avg Val Loss: {avg_val_loss:.4f}")

            if epoch % CHECKPOINT_EVERY == 0:
                torch.save(model.state_dict(), os.path.join(args.out, f"epoch{epoch}.pth"))

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
                rich.print("[green]  new best val loss, saved best.pth")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "track"))
    ap.add_argument("--out", default=os.path.join("data", "checkpoints"))
    ap.add_argument("--runs", default=os.path.join("data", "runs"))
    try:
        train(ap.parse_args())
        rich.print("[green]Training Complete! :o")
    except KeyboardInterrupt:
        rich.print("[red]Training Interrupted! x_X")
