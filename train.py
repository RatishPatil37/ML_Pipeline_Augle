"""Train a custom from-scratch CoordConv + Residual CNN localizer with GIoU loss and TensorBoard."""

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
    """From-scratch residual block with GroupNorm and a skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.relu(out + residual)


def append_coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Append normalized (xx, yy) spatial coordinate grid channels in [-1, 1] (CoordConv)."""
    b, _, h, w = x.shape
    yy = torch.linspace(-1.0, 1.0, steps=h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, steps=w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xx, yy], dim=1)


class ExerciseLocalizer(nn.Module):
    """Custom from-scratch CoordConv + Residual CNN predicting normalized [x1, y1, x2, y2]."""

    def __init__(self) -> None:
        super().__init__()
        stages = []
        in_ch = 5  # RGB (3) + normalized spatial coordinates (xx, yy)
        for out_ch in (32, 64, 128, 256):
            stages.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(8, out_ch),
                    nn.ReLU(inplace=True),
                    ResidualBlock(out_ch),
                ]
            )
            in_ch = out_ch

        self.backbone = nn.Sequential(*stages)
        self.proj = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.ReLU(inplace=True),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(48 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.spatial_pool(self.proj(self.backbone(append_coord_channels(x))))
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


def compute_giou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute element-wise Generalized IoU (GIoU) for [x1, y1, x2, y2] boxes."""
    low = torch.maximum(pred[:, :2], target[:, :2])
    high = torch.minimum(pred[:, 2:], target[:, 2:])
    inter = (high - low).clamp(min=0.0).prod(dim=1)
    area_p = (pred[:, 2:] - pred[:, :2]).clamp(min=0.0).prod(dim=1)
    area_t = (target[:, 2:] - target[:, :2]).clamp(min=0.0).prod(dim=1)
    union = area_p + area_t - inter + 1e-7
    iou = inter / union

    enc_low = torch.minimum(pred[:, :2], target[:, :2])
    enc_high = torch.maximum(pred[:, 2:], target[:, 2:])
    area_enc = (enc_high - enc_low).clamp(min=0.0).prod(dim=1) + 1e-7
    return iou - (area_enc - union) / area_enc


def bbox_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined Smooth L1 + Generalized IoU loss."""
    l1 = 1.5 * nn.functional.smooth_l1_loss(pred, target)
    giou_loss = (1.0 - compute_giou(pred, target)).mean()
    return l1 + giou_loss


def evaluate_center_baseline(valid_loader: DataLoader, device: torch.device) -> float:
    """Compute deterministic center-box baseline [0.15, 0.15, 0.85, 0.85] IoU for comparison."""
    baseline_box = torch.tensor([[0.15, 0.15, 0.85, 0.85]], device=device)
    iou_sum = 0.0
    count = 0
    for images, boxes in valid_loader:
        boxes = boxes.to(device)
        preds = baseline_box.expand(boxes.size(0), 4)
        iou_sum += float(compute_iou(preds, boxes).sum().item())
        count += len(images)
    return iou_sum / max(1, count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom CoordConv CNN localizer on COCO exercise dataset.")
    parser.add_argument("--annotations", default="data/annotations.json", help="Path to COCO JSON.")
    parser.add_argument("--images", default="data/images", help="Directory containing images.")
    parser.add_argument("--output", default="runs/exercise", help="Output directory for logs & checkpoints.")
    parser.add_argument("--epochs", type=int, default=18, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate.")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience.")
    parser.add_argument("--img-size", type=int, default=256, help="Input image size.")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True

    train_dataset = CocoExerciseDataset(args.annotations, args.images, size=args.img_size, augment=True, seed=42)
    valid_dataset = CocoExerciseDataset(args.annotations, args.images, size=args.img_size, augment=False, seed=42)
    if len(train_dataset) < 2:
        raise ValueError("Need at least 2 annotated images for train/validation split.")

    indices = np.random.default_rng(42).permutation(len(train_dataset)).tolist()
    n_val = max(1, int(len(indices) * 0.2))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    loader_gen = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_gen,
    )
    valid_loader = DataLoader(Subset(valid_dataset, val_indices), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExerciseLocalizer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir))

    baseline_iou = evaluate_center_baseline(valid_loader, device)
    best_val_loss = float("inf")
    best_val_iou = 0.0
    stale_epochs = 0

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[train] Device={device}, params={n_params:,}, train={len(train_indices)}, "
        f"val={len(val_indices)}, epochs={args.epochs}, baseline_val_iou={baseline_iou:.5f}",
        flush=True,
    )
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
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
            scheduler.step()

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_iou": round(val_iou, 5),
                "baseline_val_iou": round(baseline_iou, 5),
                "lr": round(current_lr, 7),
            }
            print(json.dumps(record), flush=True)
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("metrics/val_iou", val_iou, epoch)
            writer.add_scalar("metrics/baseline_val_iou", baseline_iou, epoch)
            writer.add_scalar("lr", current_lr, epoch)

            # Log both augmented train sample and held-out validation prediction overlay
            for tag, ds, idx_pos in (
                ("augmented_sample_with_boxes", train_dataset, train_indices[0]),
                ("val_sample_with_boxes", valid_dataset, val_indices[0]),
            ):
                s_img, s_box = ds[idx_pos]
                with torch.no_grad():
                    s_pred = model(s_img.unsqueeze(0).to(device))[0].cpu().numpy()
                vis_rgb = draw_bbox_overlay(denormalize_image(s_img), s_box.numpy(), s_pred)
                writer.add_image(tag, vis_rgb, epoch, dataformats="HWC")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_iou = val_iou
                stale_epochs = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "val_iou": best_val_iou,
                        "baseline_val_iou": baseline_iou,
                    },
                    out_dir / "best.pt",
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"[train] Early stopping triggered at epoch {epoch}.", flush=True)
                    break

    writer.close()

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
        f"verified val_iou={verified_iou:.5f} (recorded={ckpt['val_iou']:.5f}, baseline={baseline_iou:.5f})",
        flush=True,
    )
    print(f"[train] Finished. Best val_loss={best_val_loss:.5f}. Checkpoint saved to {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
