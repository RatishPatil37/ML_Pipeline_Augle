"""Playwright exercise scraper, Wikimedia license provenance collector, and Grounding DINO COCO annotator."""

import argparse
import concurrent.futures
import hashlib
import html
import ipaddress
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

# Decompression bomb guard (~36 MP cap)
Image.MAX_IMAGE_PIXELS = 36_000_000

CATEGORY_SOURCES = [
    ("Weight_training", "Category:Weight_training"),
    ("Stretching", "Category:Stretching"),
    ("Calisthenics", "Category:Calisthenics"),
    ("Pilates", "Category:Pilates"),
    ("Gymnastics", "Category:Gymnastics"),
    ("CrossFit", "Category:CrossFit"),
    ("Push-ups", "Category:Push-ups"),
    ("Kettlebells", "Category:Kettlebells"),
    ("Aerobics", "Category:Aerobics"),
    ("Physical_exercise", "Category:Physical_exercise"),
]

MEDIASEARCH_QUERIES = [
    ("Yoga", "yoga pose exercise person"),
    ("Running", "marathon runner jogging park"),
]

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MEDIA_HOSTS = {"upload.wikimedia.org", "commons.wikimedia.org", "thumb.wikimedia.org"}
NOISE_KEYWORDS = ("icon", "logo", "poster", "diagram", "chart", "map", "flag", "appicon", "banner", "emblem", "pad")
PERMITTED_LICENSE_PREFIXES = ("cc ", "cc-", "cc0", "public domain", "pd", "gfdl", "gpl", "bsd", "mit", "attribution")
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_EDGE = 8000
HEADERS = {"User-Agent": "AugleAI-ExerciseDatasetBot/2.0 (Educational ML Pipeline)"}


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for content deduplication."""
    return hashlib.sha256(data).hexdigest()


def strip_html(raw: str) -> str:
    """Remove HTML tags and normalize whitespace for clean attribution text."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw or ""))
    return re.sub(r"\s+", " ", text).strip()[:200]


def is_allowed_media_url(url: str) -> bool:
    """Validate URL against strict HTTPS and Wikimedia domain allowlist (anti-SSRF)."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    try:
        ipaddress.ip_address(host)
        return False  # Reject raw IP literals
    except ValueError:
        pass
    return host in ALLOWED_MEDIA_HOSTS or host.endswith(".wikimedia.org")


def resolve_safe_image_path(image_dir: Path, file_name: str) -> Path:
    """Resolve image filename strictly inside image_dir, blocking path traversal."""
    if not file_name or "/" in file_name or "\\" in file_name or ":" in file_name or ".." in file_name:
        raise ValueError(f"Unsafe image file_name rejected: {file_name!r}")
    base = image_dir.resolve()
    candidate = (base / file_name).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Path traversal detected for file_name: {file_name!r}")
    return candidate


def is_permitted_license(license_name: str) -> bool:
    """Check whether Wikimedia Commons license string indicates an open/permitted license."""
    norm = (license_name or "").strip().lower()
    if not norm:
        return False
    return any(norm.startswith(prefix) for prefix in PERMITTED_LICENSE_PREFIXES)


def fetch_wikimedia_metadata(file_titles: list[str]) -> dict[str, dict[str, Any]]:
    """Batch-fetch original URLs, 1280px URLs, dimensions, and license metadata from Wikimedia API."""
    meta_by_title: dict[str, dict[str, Any]] = {}
    batch_size = 40
    for i in range(0, len(file_titles), batch_size):
        chunk = file_titles[i : i + batch_size]
        params = {
            "action": "query",
            "titles": "|".join(f"File:{t}" for t in chunk),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
        }
        try:
            resp = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
        except Exception as exc:
            print(f"[scrape] Warning: Wikimedia metadata query failed: {exc}", flush=True)
            continue

        for page in pages.values():
            title = str(page.get("title", ""))
            clean_title = title[5:] if title.startswith("File:") else title
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            ii = info_list[0]
            ext = ii.get("extmetadata") or {}
            lic_name = strip_html(ext.get("LicenseShortName", {}).get("value", ""))
            lic_url = strip_html(ext.get("LicenseUrl", {}).get("value", ""))
            artist = strip_html(ext.get("Artist", {}).get("value", "")) or "Wikimedia Commons contributor"
            dl_url = str(ii.get("thumburl") or ii.get("url") or "")
            orig_url = str(ii.get("url") or "")
            file_page_url = str(ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/File:{clean_title}")
            meta_by_title[clean_title.replace(" ", "_")] = {
                "download_url": dl_url,
                "original_url": orig_url,
                "file_page_url": file_page_url,
                "orig_width": int(ii.get("width", 0)),
                "orig_height": int(ii.get("height", 0)),
                "mime": str(ii.get("mime", "")),
                "license_name": lic_name,
                "license_url": lic_url,
                "attribution": artist,
            }
    return meta_by_title


def download_image_bounded(url: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes | None:
    """Download image bytes safely with URL allowlist and streaming byte cap."""
    if not is_allowed_media_url(url):
        return None
    try:
        with requests.get(url, headers=HEADERS, timeout=12, stream=True, allow_redirects=True) as resp:
            if resp.status_code != 200 or not is_allowed_media_url(resp.url):
                return None
            ctype = resp.headers.get("Content-Type", "").lower()
            if ctype and not ctype.startswith("image/"):
                return None
            declared = resp.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                return None
            chunks: list[bytes] = []
            total = 0
            for block in resp.iter_content(chunk_size=65536):
                if not block:
                    continue
                total += len(block)
                if total > max_bytes:
                    return None
                chunks.append(block)
            data = b"".join(chunks)
            return data if len(data) >= 15_000 else None
    except Exception:
        return None


def scrape_wikimedia_images(
    out_dir: Path,
    target_count: int = 175,
    min_edge: int = 800,
    per_query_cap: int = 28,
    force_scrape: bool = False,
) -> list[dict[str, Any]]:
    """Use Playwright to discover balanced Wikimedia exercise images with full license provenance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir.parent / "manifest.json"
    staging_dir = out_dir.parent / ".staging_images"

    if not force_scrape and manifest_file.exists():
        try:
            existing = json.loads(manifest_file.read_text(encoding="utf-8"))
            valid = [
                m for m in existing
                if not str(m.get("source_url", "")).startswith("local://")
                and m.get("license_name")
                and (out_dir / m["file_name"]).exists()
            ]
            if len(valid) >= target_count:
                print(f"[scrape] Found {len(valid)} provenance-verified cached images; skipping scrape.", flush=True)
                return valid[:target_count]
        except Exception:
            pass

    if staging_dir.exists():
        for old in staging_dir.glob("*"):
            if old.is_file():
                old.unlink()
    staging_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[scrape] Launching Playwright across {len(CATEGORY_SOURCES) + len(MEDIASEARCH_QUERIES)} exercise sources "
        f"(target={target_count}, per_category_cap={per_query_cap}, min_edge={min_edge}px)...",
        flush=True,
    )
    discovered: list[tuple[str, str]] = []
    seen_titles: set[str] = set()

    def _collect_hrefs(hrefs: list[str], cat_label: str) -> int:
        added = 0
        for href in hrefs:
            match = re.search(r"/wiki/File:([^?#]+)", href)
            if not match:
                continue
            raw_title = unquote(match.group(1)).replace(" ", "_")
            ext = Path(raw_title).suffix.lower()
            lower_title = raw_title.lower()
            if ext not in ALLOWED_EXTS or any(k in lower_title for k in NOISE_KEYWORDS):
                continue
            if raw_title in seen_titles:
                continue
            seen_titles.add(raw_title)
            discovered.append((raw_title, cat_label))
            added += 1
            if added >= per_query_cap * 2:
                break
        return added

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=HEADERS["User-Agent"])
        page = context.new_page()

        for cat_label, wiki_cat in CATEGORY_SOURCES:
            cat_url = f"https://commons.wikimedia.org/wiki/{wiki_cat}"
            try:
                page.goto(cat_url, wait_until="domcontentloaded", timeout=25000)
                hrefs = page.eval_on_selector_all(
                    "#mw-category-media a[href*='/wiki/File:']",
                    "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
                )
                added = _collect_hrefs(hrefs, cat_label)
                print(f"[scrape] {cat_label}: discovered {added} candidate files", flush=True)
            except Exception as exc:
                print(f"[scrape] Warning on {cat_label}: {exc}", flush=True)

        for cat_label, query in MEDIASEARCH_QUERIES:
            search_url = (
                "https://commons.wikimedia.org/w/index.php"
                f"?title=Special:MediaSearch&type=image&search={query.replace(' ', '+')}"
            )
            try:
                page.goto(search_url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(1800)
                hrefs = page.eval_on_selector_all(
                    "a.sdms-image-result, a[href*='/wiki/File:']",
                    "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
                )
                added = _collect_hrefs(hrefs, cat_label)
                print(f"[scrape] {cat_label}: discovered {added} candidate files", flush=True)
            except Exception as exc:
                print(f"[scrape] Warning on {cat_label}: {exc}", flush=True)

        browser.close()

    print(f"[scrape] Fetching license & attribution metadata for {len(discovered)} candidates...", flush=True)
    meta_map = fetch_wikimedia_metadata([t for t, _ in discovered])

    download_queue: list[tuple[str, str, dict[str, Any]]] = []
    for title, cat_label in discovered:
        meta = meta_map.get(title) or meta_map.get(title.replace("_", " "))
        if not meta:
            continue
        if not is_permitted_license(meta["license_name"]):
            continue
        if max(meta["orig_width"], meta["orig_height"]) < min_edge:
            continue
        if not is_allowed_media_url(meta["download_url"]):
            continue
        download_queue.append((title, cat_label, meta))

    print(f"[scrape] Downloading {len(download_queue)} license-verified candidates...", flush=True)

    def _worker(entry: tuple[str, str, dict[str, Any]]) -> tuple[bytes, str, str, dict[str, Any]] | None:
        title, cat_label, meta = entry
        data = download_image_bounded(meta["download_url"])
        if data is None and meta["original_url"] != meta["download_url"]:
            data = download_image_bounded(meta["original_url"])
        return (data, title, cat_label, meta) if data is not None else None

    seen_hashes: set[str] = set()
    cat_counts: dict[str, int] = {}
    manifest: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(_worker, download_queue):
            if len(manifest) >= target_count:
                break
            if result is None:
                continue
            data, _title, cat_label, meta = result
            if cat_counts.get(cat_label, 0) >= per_query_cap:
                continue
            digest = sha256_bytes(data)
            if digest in seen_hashes:
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if max(h, w) < min_edge or max(h, w) > MAX_IMAGE_EDGE or (w * h) > 36_000_000:
                continue

            idx = len(manifest) + 1
            safe_name = f"exercise_{idx:04d}.jpg"
            save_path = resolve_safe_image_path(staging_dir, safe_name)
            cv2.imwrite(str(save_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            seen_hashes.add(digest)
            cat_counts[cat_label] = cat_counts.get(cat_label, 0) + 1
            manifest.append(
                {
                    "file_name": safe_name,
                    "width": int(w),
                    "height": int(h),
                    "sha256": digest,
                    "source_url": meta["original_url"] or meta["download_url"],
                    "download_url": meta["download_url"],
                    "file_page_url": meta["file_page_url"],
                    "license_name": meta["license_name"],
                    "license_url": meta["license_url"],
                    "attribution": meta["attribution"],
                    "category": cat_label,
                }
            )
            if len(manifest) % 25 == 0:
                print(f"[scrape] Saved {len(manifest)}/{target_count} verified images...", flush=True)

    if not manifest:
        raise RuntimeError(
            "Playwright scrape collected 0 images (check internet/DNS connectivity). "
            "Existing data/images was preserved safely."
        )

    if force_scrape:
        for old in out_dir.glob("*"):
            if old.is_file():
                old.unlink()
    for staged in staging_dir.glob("*"):
        if staged.is_file():
            staged.replace(resolve_safe_image_path(out_dir, staged.name))
    try:
        staging_dir.rmdir()
    except OSError:
        pass

    print(f"[scrape] Finished with {len(manifest)} unique high-res images. Counts={cat_counts}", flush=True)
    return manifest


def collect_extra_images(
    extra_dir: Path, out_dir: Path, manifest: list[dict[str, Any]], max_extra: int, min_edge: int
) -> list[dict[str, Any]]:
    """Optionally ingest additional images from a local dataset folder (e.g. Kaggle VHM)."""
    if not extra_dir.exists() or max_extra <= 0:
        return manifest
    seen_hashes = {m["sha256"] for m in manifest}
    candidates = [p for p in extra_dir.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXTS]
    if not candidates:
        return manifest

    step = max(1, len(candidates) // max_extra)
    added = 0
    for path in candidates[::step]:
        if added >= max_extra:
            break
        raw = path.read_bytes()
        if len(raw) > MAX_DOWNLOAD_BYTES:
            continue
        digest = sha256_bytes(raw)
        if digest in seen_hashes:
            continue
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(h, w) < min_edge or max(h, w) > MAX_IMAGE_EDGE:
            continue
        idx = len(manifest) + 1
        safe_name = f"kaggle_{idx:04d}.jpg"
        save_path = resolve_safe_image_path(out_dir, safe_name)
        cv2.imwrite(str(save_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        seen_hashes.add(digest)
        manifest.append(
            {
                "file_name": safe_name,
                "width": int(w),
                "height": int(h),
                "sha256": digest,
                "source_url": f"https://www.kaggle.com/datasets/minhhong552/vhm-fitness-motion-60k-synthetic-rgb-and-pose#{path.name}",
                "file_page_url": "https://www.kaggle.com/datasets/minhhong552/vhm-fitness-motion-60k-synthetic-rgb-and-pose",
                "license_name": "Dataset License (Kaggle VHM)",
                "license_url": "https://www.kaggle.com/datasets/minhhong552/vhm-fitness-motion-60k-synthetic-rgb-and-pose",
                "attribution": "VHM Fitness Motion 60k Dataset",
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
    box_threshold: float = 0.28,
    text_threshold: float = 0.24,
    batch_size: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched zero-shot Grounding DINO detection and build COCO JSON with license table."""
    local_dir = Path("models/grounding-dino-tiny")
    source_id = str(local_dir) if (local_dir / "model.safetensors").exists() else model_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[annotate] Loading {source_id} on {device} (batch_size={batch_size})...", flush=True)
    processor = AutoProcessor.from_pretrained(source_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(source_id).to(device)
    model.eval()

    license_table: list[dict[str, Any]] = []
    license_id_map: dict[tuple[str, str], int] = {}

    def get_license_id(name: str, url: str) -> int:
        key = (name or "Unknown", url or "")
        if key not in license_id_map:
            lid = len(license_table) + 1
            license_id_map[key] = lid
            license_table.append({"id": lid, "name": key[0], "url": key[1]})
        return license_id_map[key]

    coco: dict[str, Any] = {
        "info": {
            "description": "Exercising Person Detection Dataset (Playwright + Grounding DINO)",
            "version": "2.0",
        },
        "licenses": license_table,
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
            img_path = resolve_safe_image_path(image_dir, item["file_name"])
            pil_img = Image.open(img_path).convert("RGB")
            w, h = pil_img.size
            pil_imgs.append(pil_img)
            sizes.append((h, w))
            img_ids.append(img_id)
            lid = get_license_id(item.get("license_name", ""), item.get("license_url", ""))
            coco["images"].append(
                {
                    "id": img_id,
                    "file_name": item["file_name"],
                    "width": w,
                    "height": h,
                    "license": lid,
                    "source_url": item["source_url"],
                    "file_page_url": item.get("file_page_url", ""),
                    "attribution": item.get("attribution", ""),
                    "category_tag": item["category"],
                }
            )

        inputs = processor(
            images=pil_imgs,
            text=[prompt] * len(pil_imgs),
            size={"shortest_edge": 384, "longest_edge": 512},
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
    """Strictly validate COCO JSON schema, safe image paths, referential integrity, and bbox bounds."""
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
        safe_path = resolve_safe_image_path(image_dir, im["file_name"])
        if not safe_path.exists():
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
            raise ValueError(f"Area mismatch for annotation {ann['id']}: {ann['area']} vs {w * h}")

    print(
        f"[validate] COCO JSON valid: {len(coco['images'])} images, "
        f"{len(coco['annotations'])} annotations, {len(coco['categories'])} categories.",
        flush=True,
    )


def _save_grid(tiles: list[np.ndarray], out_path: Path) -> None:
    """Arrange up to 9 image tiles into a 3x3 montage."""
    if not tiles:
        return
    padded = list(tiles[:9])
    while len(padded) < 9:
        padded.append(np.zeros((240, 320, 3), dtype=np.uint8))
    rows = [np.hstack(padded[i : i + 3]) for i in range(0, 9, 3)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


def verify_annotations(
    coco: dict[str, Any],
    image_dir: Path,
    grid_path: Path = Path("runs/annotation_verification_grid.jpg"),
    flagged_grid_path: Path = Path("runs/flagged_review_grid.jpg"),
    report_path: Path = Path("data/verification_report.json"),
) -> dict[str, Any]:
    """Run statistical sanity checks and save clean + flagged 3x3 visual verification montages."""
    img_map = {im["id"]: im for im in coco["images"]}
    ann_by_img = {ann["image_id"]: ann for ann in coco["annotations"]}
    scores: list[float] = []
    area_pcts: list[float] = []
    low_conf: list[dict[str, Any]] = []
    aspect_outliers: list[dict[str, Any]] = []
    tiny_boxes: list[dict[str, Any]] = []
    flagged_tiles: list[np.ndarray] = []

    for ann in coco["annotations"]:
        im = img_map[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        area_pct = (ann["area"] / max(1, im["width"] * im["height"])) * 100.0
        aspect = h / max(1e-5, w)
        score = float(ann.get("score", 1.0))
        scores.append(score)
        area_pcts.append(area_pct)
        reasons = []
        if score < 0.35:
            low_conf.append({"image_id": im["id"], "file_name": im["file_name"], "score": score})
            reasons.append(f"conf={score:.2f}")
        if aspect < 0.2 or aspect > 6.0:
            aspect_outliers.append({"image_id": im["id"], "file_name": im["file_name"], "aspect_h_over_w": round(aspect, 2)})
            reasons.append(f"ar={aspect:.2f}")
        if area_pct < 1.0:
            tiny_boxes.append({"image_id": im["id"], "file_name": im["file_name"], "area_pct": round(area_pct, 3)})
            reasons.append(f"area={area_pct:.2f}%")

        if reasons and len(flagged_tiles) < 9:
            img = cv2.imread(str(resolve_safe_image_path(image_dir, im["file_name"])))
            if img is not None:
                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 165, 255), 3)
                tile = cv2.resize(img, (320, 240))
                cv2.putText(tile, f"id={im['id']} {','.join(reasons)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                flagged_tiles.append(tile)

    for im in coco["images"]:
        if im["id"] not in ann_by_img and len(flagged_tiles) < 9:
            img = cv2.imread(str(resolve_safe_image_path(image_dir, im["file_name"])))
            if img is not None:
                tile = cv2.resize(img, (320, 240))
                cv2.putText(tile, f"id={im['id']} NO_BOX", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                flagged_tiles.append(tile)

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
        "low_confidence_samples": low_conf[:15],
        "aspect_outliers": aspect_outliers[:15],
        "tiny_boxes": tiny_boxes[:15],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    anns = coco["annotations"]
    if anns:
        step = max(1, len(anns) // 9)
        tiles: list[np.ndarray] = []
        for ann in anns[::step][:9]:
            im = img_map[ann["image_id"]]
            img = cv2.imread(str(resolve_safe_image_path(image_dir, im["file_name"])))
            if img is None:
                continue
            x, y, w, h = [int(round(v)) for v in ann["bbox"]]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            tile = cv2.resize(img, (320, 240))
            cv2.putText(tile, f"id={im['id']} s={ann.get('score', 0):.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            tiles.append(tile)
        _save_grid(tiles, grid_path)
        print(f"[verify] Saved 3x3 visual verification montage to {grid_path}", flush=True)

    if flagged_tiles:
        _save_grid(flagged_tiles, flagged_grid_path)
        print(f"[verify] Saved flagged review montage to {flagged_grid_path}", flush=True)

    print(
        f"[verify] Report saved to {report_path}: coverage={report['annotation_coverage_pct']}%, "
        f"mean_conf={report['mean_confidence']}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape licensed exercise images with Playwright & auto-label via Grounding DINO.")
    parser.add_argument("--images-dir", default="data/images", help="Directory to store scraped images.")
    parser.add_argument("--output-json", default="data/annotations.json", help="Output COCO JSON path.")
    parser.add_argument("--target-count", type=int, default=175, help="Target number of scraped images (>=150).")
    parser.add_argument("--min-edge", type=int, default=800, help="Minimum long-edge pixel resolution.")
    parser.add_argument("--per-query-cap", type=int, default=28, help="Max images per exercise category.")
    parser.add_argument("--extra-dir", default="", help="Optional local dataset directory (e.g. Kaggle VHM) to sample.")
    parser.add_argument("--extra-count", type=int, default=0, help="Max extra images to sample from --extra-dir.")
    parser.add_argument("--box-threshold", type=float, default=0.28, help="Grounding DINO box confidence threshold.")
    parser.add_argument("--force-scrape", action="store_true", help="Clear cached images and run fresh Playwright scrape.")
    args = parser.parse_args()

    image_dir = Path(args.images_dir)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    manifest = scrape_wikimedia_images(
        out_dir=image_dir,
        target_count=args.target_count,
        min_edge=args.min_edge,
        per_query_cap=args.per_query_cap,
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
