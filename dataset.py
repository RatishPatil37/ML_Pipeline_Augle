"""Custom PyTorch Dataset for COCO bounding boxes with letterbox & OpenCV affine geometry."""

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_safe_image_path(image_dir: Path, file_name: str) -> Path:
    """Resolve file_name strictly inside image_dir, preventing path traversal."""
    if not file_name or "/" in file_name or "\\" in file_name or ":" in file_name or ".." in file_name:
        raise ValueError(f"Unsafe image file_name rejected: {file_name!r}")
    base = image_dir.resolve()
    candidate = (base / file_name).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Path traversal detected for file_name: {file_name!r}")
    return candidate


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized CHW float tensor back to uint8 HWC RGB image."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD) + IMAGENET_MEAN
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def draw_bbox_overlay(
    image_rgb: np.ndarray,
    gt_box_norm: np.ndarray | list[float],
    pred_box_norm: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Draw normalized [x1, y1, x2, y2] ground-truth (green) and predicted (red) boxes."""
    vis = image_rgb.copy()
    h, w = vis.shape[:2]
    gx1, gy1, gx2, gy2 = [int(round(v * s)) for v, s in zip(gt_box_norm, (w, h, w, h))]
    cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)
    if pred_box_norm is not None:
        px1, py1, px2, py2 = [int(round(v * s)) for v, s in zip(pred_box_norm, (w, h, w, h))]
        cv2.rectangle(vis, (px1, py1), (px2, py2), (240, 40, 40), 2)
    return vis


def letterbox_resize(
    image_rgb: np.ndarray,
    bbox_xywh: list[float],
    size: int = 256,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, np.ndarray]:
    """Aspect-preserving resize + square pad, transforming all 4 bbox corners identically."""
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(float(size) / orig_w, float(size) / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas = np.full((size, size, 3), pad_color, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    x, y, w, h = [float(v) for v in bbox_xywh]
    corners = np.array(
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        dtype=np.float32,
    )
    corners *= scale
    corners[:, 0] += float(pad_x)
    corners[:, 1] += float(pad_y)
    return canvas, corners


def apply_opencv_pipeline(
    image_bgr: np.ndarray,
    bbox_xywh: list[float],
    size: int = 256,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Letterbox resize, optional affine/flip/photometric augmentation, and channel normalization."""
    rng = rng or np.random.default_rng()
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image, points = letterbox_resize(image_rgb, bbox_xywh, size=size)

    if augment:
        if rng.random() < 0.5:
            image = cv2.flip(image, 1)
            points[:, 0] = float(size) - points[:, 0]

        angle = float(rng.uniform(-10.0, 10.0))
        scale = float(rng.uniform(0.92, 1.08))
        matrix = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, scale)
        matrix[:, 2] += rng.uniform(-0.04, 0.04, size=2) * float(size)

        transformed_img = cv2.warpAffine(
            image,
            matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        transformed_pts = cv2.transform(points[None], matrix)[0]

        low = np.clip(transformed_pts.min(axis=0), 0.0, float(size))
        high = np.clip(transformed_pts.max(axis=0), 0.0, float(size))
        if np.all((high - low) >= 2.0):
            image = transformed_img
        else:
            low = np.clip(points.min(axis=0), 0.0, float(size))
            high = np.clip(points.max(axis=0), 0.0, float(size))

        # Mild photometric brightness/contrast jitter (preserves geometry)
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-10.0, 10.0))
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    else:
        low = np.clip(points.min(axis=0), 0.0, float(size))
        high = np.clip(points.max(axis=0), 0.0, float(size))

    if np.any((high - low) < 1.0):
        raise ValueError("Degenerate transformed bounding box (<1px).")

    norm_img = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_img.transpose(2, 0, 1).copy()).float()
    target = torch.tensor([low[0], low[1], high[0], high[1]], dtype=torch.float32) / float(size)
    return tensor, target


class CocoExerciseDataset(Dataset):
    """Custom PyTorch Dataset reading COCO JSON with geometry-consistent OpenCV transforms."""

    def __init__(
        self,
        annotation_file: str | Path,
        image_dir: str | Path,
        size: int = 256,
        augment: bool = False,
        image_ids: Iterable[int] | None = None,
        seed: int = 42,
    ) -> None:
        data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.image_dir = Path(image_dir)
        self.size = size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        allowed_ids = set(image_ids) if image_ids is not None else None

        boxes: dict[int, list[float]] = {}
        for ann in data["annotations"]:
            x, y, w, h = ann["bbox"]
            if w > 0 and h > 0 and ann["image_id"] not in boxes:
                boxes[ann["image_id"]] = [float(x), float(y), float(w), float(h)]

        self.samples = [
            (im, boxes[im["id"]])
            for im in data["images"]
            if im["id"] in boxes and (allowed_ids is None or im["id"] in allowed_ids)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        im, bbox = self.samples[index]
        img_path = resolve_safe_image_path(self.image_dir, im["file_name"])
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        return apply_opencv_pipeline(
            image_bgr=image_bgr,
            bbox_xywh=bbox,
            size=self.size,
            augment=self.augment,
            rng=self.rng,
        )


CocoBoardDataset = CocoExerciseDataset


def verify_geometry(
    annotation_file: str | None = None,
    image_dir: str | None = None,
    out_path: str = "runs/geometry_check.png",
) -> None:
    """Run numeric letterbox + affine checks and optionally save a visual overlay."""
    # 1. Exact letterbox numeric check: 400x800 (H=400, W=800) -> 256x256 (scale=0.32, pad_y=64)
    dummy = np.zeros((400, 800, 3), dtype=np.uint8)
    tensor, target = apply_opencv_pipeline(dummy, [200.0, 100.0, 400.0, 200.0], size=256, augment=False)
    expected = torch.tensor([64.0 / 256.0, 96.0 / 256.0, 192.0 / 256.0, 160.0 / 256.0], dtype=torch.float32)
    assert tensor.shape == (3, 256, 256), f"Unexpected tensor shape: {tensor.shape}"
    assert torch.allclose(target, expected, atol=1e-4), f"Expected {expected}, got {target}"

    # 2. Exact affine translation numeric check
    pts = np.array([[40.0, 60.0], [140.0, 60.0], [140.0, 200.0], [40.0, 200.0]], dtype=np.float32)
    mat = np.array([[1.0, 0.0, 16.0], [0.0, 1.0, -8.0]], dtype=np.float32)
    out = cv2.transform(pts[None], mat)[0]
    assert np.allclose(out.min(axis=0), [56.0, 52.0]), f"Unexpected min: {out.min(axis=0)}"
    assert np.allclose(out.max(axis=0), [156.0, 192.0]), f"Unexpected max: {out.max(axis=0)}"
    print("[geometry] Numeric letterbox & affine corner transformation check PASSED.")

    # 3. Visual overlay if dataset exists
    if annotation_file and image_dir and Path(annotation_file).exists():
        ds_plain = CocoExerciseDataset(annotation_file, image_dir, augment=False, seed=42)
        ds_aug = CocoExerciseDataset(annotation_file, image_dir, augment=True, seed=42)
        if len(ds_plain) > 0:
            img0, box0 = ds_plain[0]
            img1, box1 = ds_aug[0]
            vis0 = draw_bbox_overlay(denormalize_image(img0), box0.numpy())
            vis1 = draw_bbox_overlay(denormalize_image(img1), box1.numpy())
            combined = np.hstack([vis0, vis1])
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(out_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
            print(f"[geometry] Saved before/after overlay to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Verify COCO dataset & OpenCV letterbox/affine geometry.")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--images", default="data/images")
    p.add_argument("--overlay", default="runs/geometry_check.png")
    args = p.parse_args()
    verify_geometry(args.annotations, args.images, args.overlay)
