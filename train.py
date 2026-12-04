"""Train a custom from-scratch CNN bounding-box localizer on COCO exercise annotations."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import CocoExerciseDataset, denormalize_image, draw_bbox_overlay


class ResidualBlock(nn.Module):
    """From-scratch residual block with two 3x3 convolutions and a skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ExerciseLocalizer(nn.Module):
    """Custom from-scratch CNN with residual blocks and 4x4 spatial pooling."""

    def __init__(self) -> None:
        super().__init__()
        stages = []
        in_ch = 3
        for out_ch in (32, 64, 128, 256):
            stages.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    ResidualBlock(out_ch),
                ]
            )
            in_ch = out_ch

        self.backbone = nn.Sequential(*stages)
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.spatial_pool(self.backbone(x))
        raw = self.head(feats)
        x1y1 = torch.minimum(raw[:, :2], raw[:, 2:])
        x2y2 = torch.maximum(raw[:, :2], raw[:, 2:])
        return torch.cat([x1y1, x2y2], dim=1)


def compute_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute element-wise Intersection over Union for [x1, y1, x2, y2] boxes."""
    low = torch.maximum(pred[:, :2], target[:, :2])
    high = torch.minimum(pred[:, 2:], target[:, 2:])
    inter = (high - low).clamp(min=0.0).prod(dim=1)
    area_p = (pred[:, 2:] - pred[:, :2]).clamp(min=0.0).prod(dim=1)
    area_t = (target[:, 2:] - target[:, :2]).clamp(min=0.0).prod(dim=1)
    return inter / (area_p + area_t - inter + 1e-7)


def bbox_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Custom combined Smooth L1 + IoU loss."""
    l1 = nn.functional.smooth_l1_loss(pred, target)
    iou_loss = (1.0 - compute_iou(pred, target)).mean()
    return l1 + iou_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom CNN localizer on COCO exercise dataset.")
    parser.add_argument("--annotations", default="data/annotations.json", help="Path to COCO JSON.")
    parser.add_argument("--images", default="data/images", help="Directory containing images.")
    parser.add_argument("--output", default="runs/exercise", help="Output directory for logs & checkpoints.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience.")
    parser.add_argument("--img-size", type=int, default=256, help="Input image size.")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    train_dataset = CocoExerciseDataset(args.annotations, args.images, size=args.img_size, augment=True)
    valid_dataset = CocoExerciseDataset(args.annotations, args.images, size=args.img_size, augment=False)
    if len(train_dataset) < 2:
        raise ValueError("Need at least 2 annotated images for train/validation split.")

    indices = np.random.default_rng(42).permutation(len(train_dataset)).tolist()
    n_val = max(1, int(len(indices) * 0.2))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(Subset(valid_dataset, val_indices), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExerciseLocalizer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1, factor=0.5)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir))

    best_val_loss = float("inf")
    stale_epochs = 0

    print(f"[train] Device={device}, train={len(train_indices)}, val={len(val_indices)}, epochs={args.epochs}")
    with (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0
            for images, boxes in train_loader:
                images, boxes = images.to(device), boxes.to(device)
                optimizer.zero_grad()
                preds = model(images)
                loss = bbox_loss(preds, boxes)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(images)
                train_count += len(images)

            model.eval()
            val_loss_sum = 0.0
            val_iou_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for images, boxes in valid_loader:
                    images, boxes = images.to(device), boxes.to(device)
                    preds = model(images)
                    loss = bbox_loss(preds, boxes)
                    val_loss_sum += float(loss.item()) * len(images)
                    val_iou_sum += float(compute_iou(preds, boxes).sum().item())
                    val_count += len(images)

            train_loss = train_loss_sum / max(1, train_count)
            val_loss = val_loss_sum / max(1, val_count)
            val_iou = val_iou_sum / max(1, val_count)
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_iou": round(val_iou, 5),
                "lr": current_lr,
            }
            print(json.dumps(record), flush=True)
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("metrics/val_iou", val_iou, epoch)
            writer.add_scalar("lr", current_lr, epoch)

            # Log augmented sample image with GT (green) & predicted (red) boxes
            sample_img, sample_box = train_dataset[train_indices[0]]
            with torch.no_grad():
                sample_pred = model(sample_img.unsqueeze(0).to(device))[0].cpu().numpy()
            vis_rgb = draw_bbox_overlay(
                denormalize_image(sample_img),
                sample_box.numpy(),
                sample_pred,
            )
            writer.add_image("augmented_sample_with_boxes", vis_rgb, epoch, dataformats="HWC")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                stale_epochs = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "val_iou": val_iou,
                    },
                    out_dir / "best.pt",
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"[train] Early stopping triggered at epoch {epoch}.")
                    break

    writer.close()

    # Post-training checkpoint verification check
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    verify_iou_sum = 0.0
    verify_count = 0
    with torch.no_grad():
        for images, boxes in valid_loader:
            images, boxes = images.to(device), boxes.to(device)
            preds = model(images)
            verify_iou_sum += float(compute_iou(preds, boxes).sum().item())
            verify_count += len(images)
    verified_iou = verify_iou_sum / max(1, verify_count)
    print(
        f"[verify] Reloaded best.pt (epoch {ckpt['epoch']}): "
        f"verified val_iou={verified_iou:.5f} (recorded={ckpt['val_iou']:.5f})"
    )
    print(f"[train] Finished. Best val_loss={best_val_loss:.5f}. Checkpoint saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
