"""Playwright scraper and Grounding DINO zero-shot COCO annotation pipeline."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

DEFAULT_CATEGORIES = [
    "Yoga",
    "Weight_training",
    "Running",
    "Calisthenics",
    "Stretching",
    "Push-ups",
    "Squats",
    "Pilates",
    "Aerobics",
    "Physical_exercise",
    "Gymnastics",
    "Kettlebells",
    "CrossFit",
    "Plank_(exercise)",
    "Pull-ups",
    "Jogging",
    "Fitness_training",
    "Barbell_training",
]

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HEADERS = {"User-Agent": "AugleAI-ExerciseDatasetBot/1.0 (Educational ML Assignment)"}


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def thumb_to_highres(src: str, width_px: int = 1280) -> str:
    """Convert Wikimedia thumbnail URL to a 1280px high-resolution URL."""
    if src.startswith("//"):
        src = "https:" + src
    if "/thumb/" in src:
        return re.sub(r"/\d+px-([^/]+)$", rf"/{width_px}px-\1", src)
    return src


def scrape_wikimedia_images(
    out_dir: Path,
    target_count: int = 165,
    min_edge: int = 800,
    categories: list[str] | None = None,
    force_scrape: bool = False,
) -> list[dict[str, Any]]:
    """Use Playwright to scrape high-resolution exercise image URLs and download them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = categories or DEFAULT_CATEGORIES
    seen_hashes: set[str] = set()
    manifest: list[dict[str, Any]] = []

    prior_manifest: dict[str, dict[str, Any]] = {}
    manifest_file = out_dir.parent / "manifest.json"
    if manifest_file.exists():
        try:
            for m in json.loads(manifest_file.read_text(encoding="utf-8")):
                prior_manifest[m["file_name"]] = m
        except Exception:
            pass

    if not force_scrape:
        for existing in sorted(out_dir.glob("*")):
            if existing.suffix.lower() in ALLOWED_EXTS:
                raw = existing.read_bytes()
                h = sha256_bytes(raw)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is not None and max(img.shape[:2]) >= min_edge and h not in seen_hashes:
                    seen_hashes.add(h)
                    prev = prior_manifest.get(existing.name, {})
                    manifest.append(
                        {
                            "file_name": existing.name,
                            "width": int(img.shape[1]),
                            "height": int(img.shape[0]),
                            "sha256": h,
                            "source_url": prev.get("source_url", f"local://{existing.name}"),
                            "category": prev.get("category", "cached"),
                        }
                    )

    if len(manifest) >= target_count:
        print(f"[scrape] Found {len(manifest)} cached high-res images; skipping scrape.", flush=True)
        return manifest[:target_count]

    print(f"[scrape] Launching Playwright to collect candidate URLs (target={target_count}, min_edge={min_edge}px)...", flush=True)
    candidates: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=HEADERS["User-Agent"])
        page = context.new_page()

        for cat in cats:
            if len(candidates) >= target_count * 2:
                break
            cat_url = f"https://commons.wikimedia.org/wiki/Category:{cat}"
            try:
                page.goto(cat_url, wait_until="domcontentloaded", timeout=20000)
                srcs = page.eval_on_selector_all(
                    "#mw-category-media .gallerybox img",
                    "els => els.map(e => e.getAttribute('src')).filter(Boolean)",
                )
                for src in srcs:
                    hr_url = thumb_to_highres(src, width_px=1280)
                    ext = Path(hr_url.split("?")[0]).suffix.lower()
                    if ext in ALLOWED_EXTS and hr_url not in seen_urls:
                        seen_urls.add(hr_url)
                        candidates.append((hr_url, cat))
            except Exception as exc:
                print(f"[scrape] Warning on {cat}: {exc}", flush=True)
                continue

        browser.close()

    print(f"[scrape] Playwright collected {len(candidates)} candidate URLs. Downloading...", flush=True)

    def fetch_one(item: tuple[str, str]) -> tuple[bytes, str, str] | None:
        url, cat = item
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200 and len(resp.content) >= 15_000:
                return resp.content, url, cat
        except Exception:
            return None
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(fetch_one, candidates):
            if len(manifest) >= target_count:
                break
            if res is None:
                continue
            data, url, cat = res
            digest = sha256_bytes(data)
            if digest in seen_hashes:
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if max(h, w) < min_edge:
                continue

            idx = len(manifest) + 1
            safe_name = f"exercise_{idx:04d}.jpg"
            cv2.imwrite(str(out_dir / safe_name), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            seen_hashes.add(digest)
            manifest.append(
                {
                    "file_name": safe_name,
                    "width": int(w),
                    "height": int(h),
                    "sha256": digest,
                    "source_url": url,
                    "category": cat,
                }
            )
            if len(manifest) % 25 == 0:
                print(f"[scrape] Saved {len(manifest)}/{target_count} images...", flush=True)

    print(f"[scrape] Finished with {len(manifest)} unique high-res images.", flush=True)
    return manifest


def collect_extra_images(
    extra_dir: Path, out_dir: Path, manifest: list[dict[str, Any]], max_extra: int, min_edge: int
) -> list[dict[str, Any]]:
    """Optionally ingest additional images from a local dataset folder (e.g. Kaggle VHM)."""
    if not extra_dir.exists() or max_extra <= 0:
        return manifest
    seen_hashes = {m["sha256"] for m in manifest}
    candidates = [
        p for p in extra_dir.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    ]
    if not candidates:
        return manifest

    step = max(1, len(candidates) // max_extra)
    added = 0
    for path in candidates[::step]:
        if added >= max_extra:
            break
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest in seen_hashes:
            continue
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(h, w) < min_edge:
            continue
        idx = len(manifest) + 1
        safe_name = f"kaggle_{idx:04d}{path.suffix.lower()}"
        (out_dir / safe_name).write_bytes(raw)
        seen_hashes.add(digest)
        manifest.append(
            {
                "file_name": safe_name,
                "width": int(w),
                "height": int(h),
                "sha256": digest,
                "source_url": f"kaggle://{path.name}",
                "category": "vhm_fitness_kaggle",
            }
        )
        added += 1
    print(f"[extra] Added {added} images from {extra_dir}.", flush=True)
    return manifest


def annotate_with_grounding_dino(
    manifest: list[dict[str, Any]],
    image_dir: Path,
    model_id: str = "IDEA-Research/grounding-dino-tiny",
    prompt: str = "a person.",
    box_threshold: float = 0.25,
    text_threshold: float = 0.22,
    batch_size: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched zero-shot Grounding DINO detection and build COCO JSON."""
    local_dir = Path("models/grounding-dino-tiny")
    source_id = str(local_dir) if (local_dir / "model.safetensors").exists() else model_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[annotate] Loading {source_id} on {device} (batch_size={batch_size})...", flush=True)
    processor = AutoProcessor.from_pretrained(source_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(source_id).to(device)
    model.eval()

    coco: dict[str, Any] = {
        "info": {
            "description": "Exercising Person Detection Dataset (Playwright + Grounding DINO)",
            "version": "1.0",
        },
        "licenses": [{"id": 1, "name": "Wikimedia Commons / Dataset License", "url": ""}],
        "categories": [{"id": 1, "name": "person", "supercategory": "human"}],
        "images": [],
        "annotations": [],
    }
    skipped: list[dict[str, Any]] = []

    ann_id = 1
    pbar = tqdm(total=len(manifest), desc="Auto-labeling")
    for start in range(0, len(manifest), batch_size):
        batch = manifest[start : start + batch_size]
        pil_imgs: list[Image.Image] = []
        sizes: list[tuple[int, int]] = []
        img_ids: list[int] = []

        for offset, item in enumerate(batch):
            img_id = start + offset + 1
            img_path = image_dir / item["file_name"]
            pil_img = Image.open(img_path).convert("RGB")
            w, h = pil_img.size
            pil_imgs.append(pil_img)
            sizes.append((h, w))
            img_ids.append(img_id)
            coco["images"].append(
                {
                    "id": img_id,
                    "file_name": item["file_name"],
                    "width": w,
                    "height": h,
                    "source_url": item["source_url"],
                    "category_tag": item["category"],
                }
            )

        inputs = processor(
            images=pil_imgs,
            text=[prompt] * len(pil_imgs),
            size={"shortest_edge": 320, "longest_edge": 400},
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**inputs)

        batch_results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=sizes,
        )

        for img_id, item, (h, w), res in zip(img_ids, batch, sizes, batch_results):
            boxes = res["boxes"].cpu().numpy()
            scores = res["scores"].cpu().numpy()

            best_box = None
            best_score = -1.0
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = [float(v) for v in box]
                x1 = max(0.0, min(x1, float(w)))
                y1 = max(0.0, min(y1, float(h)))
                x2 = max(0.0, min(x2, float(w)))
                y2 = max(0.0, min(y2, float(h)))
                bw, bh = x2 - x1, y2 - y1
                if bw >= 4.0 and bh >= 4.0 and float(score) > best_score:
                    best_score = float(score)
                    best_box = [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)]

            if best_box is None:
                skipped.append({"image_id": img_id, "file_name": item["file_name"], "reason": "no_person_detected"})
                continue

            area = round(best_box[2] * best_box[3], 2)
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": best_box,
                    "area": area,
                    "iscrowd": 0,
                    "score": round(best_score, 4),
                }
            )
            ann_id += 1
        pbar.update(len(batch))
    pbar.close()

    return coco, skipped


def validate_coco_json(coco: dict[str, Any], image_dir: Path) -> None:
    """Strictly validate COCO JSON schema, referential integrity, and bbox bounds."""
    for key in ("images", "annotations", "categories"):
        if key not in coco or not isinstance(coco[key], list):
            raise ValueError(f"Missing or invalid COCO key: {key}")

    cat_ids = {c["id"] for c in coco["categories"]}
    if len(cat_ids) != len(coco["categories"]):
        raise ValueError("Duplicate category IDs in COCO JSON.")

    img_map = {}
    for im in coco["images"]:
        if im["id"] in img_map:
            raise ValueError(f"Duplicate image ID: {im['id']}")
        if not (image_dir / im["file_name"]).exists():
            raise FileNotFoundError(f"Missing image file: {im['file_name']}")
        if im["width"] <= 0 or im["height"] <= 0:
            raise ValueError(f"Invalid image dimensions for ID {im['id']}")
        img_map[im["id"]] = im

    ann_ids = set()
    for ann in coco["annotations"]:
        if ann["id"] in ann_ids:
            raise ValueError(f"Duplicate annotation ID: {ann['id']}")
        ann_ids.add(ann["id"])
        if ann["image_id"] not in img_map:
            raise ValueError(f"Annotation {ann['id']} references unknown image_id {ann['image_id']}")
        if ann["category_id"] not in cat_ids:
            raise ValueError(f"Annotation {ann['id']} references unknown category_id {ann['category_id']}")
        x, y, w, h = ann["bbox"]
        im = img_map[ann["image_id"]]
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 1e-3 or y + h > im["height"] + 1e-3:
            raise ValueError(f"Out-of-bounds bbox {ann['bbox']} for image {im['id']} ({im['width']}x{im['height']})")
        if ann.get("iscrowd") != 0:
            raise ValueError(f"Expected iscrowd=0 for annotation {ann['id']}")
        if abs(ann["area"] - w * h) > 0.1:
            raise ValueError(f"Area mismatch for annotation {ann['id']}: {ann['area']} vs {w*h}")

    print(
        f"[validate] COCO JSON valid: {len(coco['images'])} images, "
        f"{len(coco['annotations'])} annotations, {len(coco['categories'])} categories.",
        flush=True,
    )


def verify_annotations(
    coco: dict[str, Any],
    image_dir: Path,
    grid_path: Path = Path("runs/annotation_verification_grid.jpg"),
    report_path: Path = Path("data/verification_report.json"),
) -> dict[str, Any]:
    """Run statistical sanity checks and save a 3x3 visual verification montage."""
    img_map = {im["id"]: im for im in coco["images"]}
    scores: list[float] = []
    area_pcts: list[float] = []
    low_conf: list[dict[str, Any]] = []
    aspect_outliers: list[dict[str, Any]] = []
    tiny_boxes: list[dict[str, Any]] = []

    for ann in coco["annotations"]:
        im = img_map[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        area_pct = (ann["area"] / max(1, im["width"] * im["height"])) * 100.0
        aspect = h / max(1e-5, w)
        score = float(ann.get("score", 1.0))
        scores.append(score)
        area_pcts.append(area_pct)
        if score < 0.35:
            low_conf.append({"image_id": im["id"], "file_name": im["file_name"], "score": score})
        if aspect < 0.2 or aspect > 6.0:
            aspect_outliers.append({"image_id": im["id"], "file_name": im["file_name"], "aspect_h_over_w": round(aspect, 2)})
        if area_pct < 1.0:
            tiny_boxes.append({"image_id": im["id"], "file_name": im["file_name"], "area_pct": round(area_pct, 3)})

    report = {
        "total_images": len(coco["images"]),
        "total_annotations": len(coco["annotations"]),
        "annotation_coverage_pct": round(100.0 * len(coco["annotations"]) / max(1, len(coco["images"])), 2),
        "mean_confidence": round(float(np.mean(scores)), 4) if scores else 0.0,
        "min_confidence": round(float(np.min(scores)), 4) if scores else 0.0,
        "mean_area_pct": round(float(np.mean(area_pcts)), 2) if area_pcts else 0.0,
        "low_confidence_count": len(low_conf),
        "aspect_outlier_count": len(aspect_outliers),
        "tiny_box_count_under_1pct": len(tiny_boxes),
        "low_confidence_samples": low_conf[:10],
        "aspect_outliers": aspect_outliers[:10],
        "tiny_boxes": tiny_boxes[:10],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build a 3x3 visual verification montage so labels can be visually verified
    anns = coco["annotations"]
    if anns:
        step = max(1, len(anns) // 9)
        sample_anns = anns[::step][:9]
        tiles = []
        for ann in sample_anns:
            im = img_map[ann["image_id"]]
            img = cv2.imread(str(image_dir / im["file_name"]))
            if img is None:
                continue
            x, y, w, h = [int(round(v)) for v in ann["bbox"]]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            label = f"id={im['id']} s={ann.get('score', 0):.2f}"
            cv2.putText(img, label, (max(5, x), max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(cv2.resize(img, (320, 240)))
        while 0 < len(tiles) < 9:
            tiles.append(np.zeros((240, 320, 3), dtype=np.uint8))
        if len(tiles) == 9:
            rows = [np.hstack(tiles[i : i + 3]) for i in range(0, 9, 3)]
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(grid_path), np.vstack(rows))
            print(f"[verify] Saved 3x3 visual verification montage to {grid_path}", flush=True)

    print(f"[verify] Annotation verification report saved to {report_path}: coverage={report['annotation_coverage_pct']}%, mean_conf={report['mean_confidence']}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape exercise images with Playwright & auto-label with Grounding DINO.")
    parser.add_argument("--images-dir", default="data/images", help="Directory to store scraped images.")
    parser.add_argument("--output-json", default="data/annotations.json", help="Output COCO JSON path.")
    parser.add_argument("--target-count", type=int, default=165, help="Target number of scraped images (>=150).")
    parser.add_argument("--min-edge", type=int, default=800, help="Minimum long-edge pixel resolution.")
    parser.add_argument("--extra-dir", default="", help="Optional local dataset directory (e.g. Kaggle VHM) to sample.")
    parser.add_argument("--extra-count", type=int, default=0, help="Max extra images to sample from --extra-dir.")
    parser.add_argument("--box-threshold", type=float, default=0.28, help="Grounding DINO box confidence threshold.")
    parser.add_argument("--force-scrape", action="store_true", help="Ignore cached images and scrape fresh.")
    args = parser.parse_args()

    image_dir = Path(args.images_dir)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    manifest = scrape_wikimedia_images(
        out_dir=image_dir,
        target_count=args.target_count,
        min_edge=args.min_edge,
        force_scrape=args.force_scrape,
    )
    if args.extra_dir:
        manifest = collect_extra_images(
            extra_dir=Path(args.extra_dir),
            out_dir=image_dir,
            manifest=manifest,
            max_extra=args.extra_count,
            min_edge=args.min_edge,
        )

    if len(manifest) < 150:
        print(f"[warning] Collected {len(manifest)} images (<150). Continuing with available images.", flush=True)

    (out_json.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    coco, skipped = annotate_with_grounding_dino(
        manifest=manifest,
        image_dir=image_dir,
        box_threshold=args.box_threshold,
    )
    validate_coco_json(coco, image_dir)

    out_json.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    (out_json.parent / "skipped_annotations.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    verify_annotations(coco, image_dir)
    print(f"[done] Saved COCO JSON to {out_json} (skipped {len(skipped)} images with no person detection).", flush=True)


if __name__ == "__main__":
    main()
