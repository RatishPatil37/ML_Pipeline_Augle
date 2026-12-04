"""Custom PyTorch Dataset for COCO bounding boxes with OpenCV affine geometry."""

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


class CocoExerciseDataset(Dataset):
    """Custom PyTorch Dataset reading COCO JSON with geometry-consistent OpenCV transforms."""

    def __init__(
        self,
        annotation_file: str | Path,
        image_dir: str | Path,
        size: int = 256,
        augment: bool = False,
        image_ids: Iterable[int] | None = None,
    ) -> None:
        data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.image_dir = Path(image_dir)
        self.size = size
        self.augment = augment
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
        im, (x, y, w, h) = self.samples[index]
        image = cv2.imread(str(self.image_dir / im["file_name"]))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {self.image_dir / im['file_name']}")

        orig_h, orig_w = image.shape[:2]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

        # 4 corners of the bounding box scaled to (self.size, self.size)
        points = np.array(
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            dtype=np.float32,
        )
        points *= np.array([self.size / orig_w, self.size / orig_h], dtype=np.float32)

        if self.augment:
            # Optional horizontal flip
            if np.random.rand() < 0.5:
                image = cv2.flip(image, 1)
                points[:, 0] = self.size - points[:, 0]

            # Affine rotation + scale + translation
            angle = float(np.random.uniform(-10.0, 10.0))
            scale = float(np.random.uniform(0.92, 1.08))
            matrix = cv2.getRotationMatrix2D((self.size / 2.0, self.size / 2.0), angle, scale)
            matrix[:, 2] += np.random.uniform(-0.04, 0.04, size=2) * self.size

            transformed_img = cv2.warpAffine(
                image,
                matrix,
                (self.size, self.size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            transformed_pts = cv2.transform(points[None], matrix)[0]

            low = np.clip(transformed_pts.min(axis=0), 0.0, float(self.size))
            high = np.clip(transformed_pts.max(axis=0), 0.0, float(self.size))
            if np.all(high - low >= 2.0):
                image = transformed_img
            else:
                # Fallback to un-augmented resized box if extreme crop occurs
                low = np.clip(points.min(axis=0), 0.0, float(self.size))
                high = np.clip(points.max(axis=0), 0.0, float(self.size))
        else:
            low = np.clip(points.min(axis=0), 0.0, float(self.size))
            high = np.clip(points.max(axis=0), 0.0, float(self.size))

        if np.any(high - low < 1.0):
            raise ValueError(f"Degenerate bounding box for image ID {im['id']}")

        target = torch.tensor([low[0], low[1], high[0], high[1]], dtype=torch.float32) / float(self.size)
        norm_img = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1).copy()).float()
        return tensor, target


def verify_geometry(annotation_file: str | None = None, image_dir: str | None = None, out_path: str = "runs/geometry_check.png") -> None:
    """Run numeric affine transform check and optionally save a visual overlay."""
    # 1. Exact numeric test: 256x256 pure translation by (+16, -8)
    pts = np.array([[40.0, 60.0], [140.0, 60.0], [140.0, 200.0], [40.0, 200.0]], dtype=np.float32)
    mat = np.array([[1.0, 0.0, 16.0], [0.0, 1.0, -8.0]], dtype=np.float32)
    out = cv2.transform(pts[None], mat)[0]
    assert np.allclose(out.min(axis=0), [56.0, 52.0]), f"Unexpected min: {out.min(axis=0)}"
    assert np.allclose(out.max(axis=0), [156.0, 192.0]), f"Unexpected max: {out.max(axis=0)}"
    print("[geometry] Numeric affine corner transformation check PASSED.")

    # 2. Visual overlay if dataset exists
    if annotation_file and image_dir and Path(annotation_file).exists():
        ds_plain = CocoExerciseDataset(annotation_file, image_dir, augment=False)
        ds_aug = CocoExerciseDataset(annotation_file, image_dir, augment=True)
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
    p = argparse.ArgumentParser(description="Verify COCO dataset & OpenCV affine geometry.")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--images", default="data/images")
    p.add_argument("--overlay", default="runs/geometry_check.png")
    args = p.parse_args()
    verify_geometry(args.annotations, args.images, args.overlay)
