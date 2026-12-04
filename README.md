# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end, security-hardened AI engineering pipeline that scrapes licensed high-resolution images of people exercising via **Playwright**, captures per-image Wikimedia license/attribution provenance, auto-annotates bounding boxes with **Grounding DINO** in strict **COCO JSON** format, trains a **custom from-scratch CoordConv + GroupNorm Residual CNN** with aspect-preserving **OpenCV** letterbox & affine augmentations and **TensorBoard** tracking, and audits dataset health, provenance, and training metrics via a **ChromaDB RAG + Function-Calling CLI** (`Gemini` primary + local `Ollama` fallback).

---

## Project Deliverables

| File | Description |
| :--- | :--- |
| `collect_and_annotate.py` | Balanced Playwright scraper across 12 exercise sources, Wikimedia `imageinfo` license/attribution fetcher, SSRF/DoS/path-traversal guards, Grounding DINO COCO annotator, and visual verification grids |
| `dataset.py` | Custom `CocoExerciseDataset` with path-traversal defense, aspect-preserving `letterbox_resize`, OpenCV affine/flip/photometric augmentations, instance-scoped RNG, and numeric/visual geometry verification |
| `train.py` | Custom from-scratch `ExerciseLocalizer` CNN (CoordConv `(xx, yy)` channels, `GroupNorm` residual blocks, `1×1` projection + `8×8` spatial grid), manual PyTorch loop, `Smooth L1 + GIoU` loss, `CosineAnnealingLR`, early stopping, center-box baseline benchmark, and TensorBoard logging |
| `llm_auditor.py` | Security-hardened ChromaDB (`all-MiniLM-L6-v2`) RAG CLI with `gemini-3.5-flash-lite` (auto-fallback to `gemini-3.1-flash-lite` / `gemini-2.5-flash-lite` and local Ollama `llama3.1:8b-instruct-q5_K_M`), prompt-injection boundaries, bounded args, and 4 deterministic Python audit tools |
| `test_pipeline.py` | 22-case `pytest` pentest & ML regression suite (SSRF, path traversal, license checks, prompt injection, arg clamping, nested JSON parsing, COCO schema, letterbox geometry, model gradients & overfit sanity) |
| `requirements.txt` | Exact pinned versions of all 14 tested dependencies |
| `.env.example` | Environment variable template (`GEMINI_API_KEY`, `OLLAMA_HOST`, optional `HF_TOKEN`) |
| `README.md` | Setup guide, architecture & security justifications, visual inspection notes, and live run logs |

---

## Setup Guide

```bash
# 1. Install pinned Python dependencies
pip install -r requirements.txt

# 2. Install Playwright Chromium browser
python -m playwright install chromium

# 3. Configure LLM credentials via .env (optional; Ollama works locally with zero keys)
# Copy .env.example to .env and set GEMINI_API_KEY=...
# Local fallback uses Ollama on http://localhost:11434 (e.g. llama3.1:8b-instruct-q5_K_M)
```

---

## End-to-End Execution Commands

```bash
# Phase 1: Fresh Playwright scrape across balanced exercise categories + license provenance + Grounding DINO COCO JSON
python collect_and_annotate.py --force-scrape --target-count 180 --min-edge 800 --per-query-cap 20 --images-dir data/images --output-json data/annotations.json

# Phase 1.4: Verify OpenCV letterbox & affine corner geometry + save before/after overlay
python dataset.py --annotations data/annotations.json --images data/images --overlay runs/geometry_check.png

# Phase 2: Train custom from-scratch CoordConv CNN localizer with TensorBoard & JSONL logging
python train.py --annotations data/annotations.json --images data/images --output runs/exercise --epochs 18 --batch-size 8 --patience 6

# Optional: Inspect TensorBoard scalars and per-epoch train/val bounding-box overlays
tensorboard --logdir runs/exercise

# Phase 3: Run Agentic RAG Data Auditor (Gemini primary or local Ollama fallback)
python llm_auditor.py --annotations data/annotations.json --metrics runs/exercise/metrics.jsonl --provider gemini --demo
python llm_auditor.py --annotations data/annotations.json --metrics runs/exercise/metrics.jsonl --provider ollama --demo

# Automated Pentest & ML Regression Suite
python -m pytest -v test_pipeline.py
```

---

## Architecture, ML & Security Design

### 1. Custom From-Scratch CNN (`ExerciseLocalizer` in `train.py`)
- **No off-the-shelf backbone:** Implemented completely from scratch without ResNet, MobileNet, or pre-trained weights.
- **CoordConv Spatial Channels:** Prepends normalized meshgrid coordinates `(xx, yy) ∈ [-1, 1]` to RGB inputs (`5` input channels) so spatial convolutions explicitly encode absolute position alongside visual features.
- **Depth, `GroupNorm` & Skip Connections:** Four stride-2 `3×3` convolutional stages (`5 → 32 → 64 → 128 → 256` channels), each followed by a two-convolution `ResidualBlock` with identity skip connections. We use `GroupNorm(8, C)` instead of `BatchNorm2d` because small-batch training (`batch_size=8` on `124` images) causes noisy batch statistics and train/eval running-mean drift; `GroupNorm` is batch-size invariant and boosted small-batch convergence cleanly.
- **`1×1` Projection + `8×8` Spatial Grid:** Instead of flattening `256 × 4 × 4 = 4,096` channels directly into a dense head, a `1×1` conv compresses `256 → 48` channels before `AdaptiveAvgPool2d((8, 8))` (`3,072 → 128 → 4`), preserving `4×` higher spatial grid resolution while reducing overfitting.
- **`Smooth L1 + GIoU` Loss & Cosine Annealing:** Generalized IoU provides smooth gradients even when predicted and ground-truth boxes do not overlap initially. Trained with `AdamW(lr=1.5e-3)`, `CosineAnnealingLR`, gradient clipping (`max_norm=5.0`), validation early stopping, and an explicit center-box baseline benchmark (`[0.15, 0.15, 0.85, 0.85]`).

### 2. Geometry-Consistent OpenCV Pipeline (`dataset.py`)
- **Aspect-Preserving Letterbox Resize:** Scales images uniformly to fit `256×256` with neutral gray padding `(114, 114, 114)` (`letterbox_resize`) instead of squashing portrait/panoramic frames into squares, transforming all four bounding-box corners identically.
- **Seeded Affine & Photometric Augmentations:** Applies horizontal flip (`p=0.5`), rotation (`±10°`), scale (`0.92–1.08`), translation (`±4%`), and mild brightness/contrast jitter (`cv2.convertScaleAbs`) using an instance-scoped `np.random.default_rng(seed)`.

### 3. Provenance, Verification & Pentest Hardening
- **Provenance & Open Licenses (`collect_and_annotate.py`):** Fetches per-file `LicenseShortName`, `LicenseUrl`, `Artist`, and `descriptionurl` via Wikimedia Commons `imageinfo` API, rejecting unlicensed files and building a full COCO `licenses` table (`0` `local://` entries).
- **SSRF, DoS & Path Traversal Guards:** Enforces `https://` + `*.wikimedia.org` allowlist (blocking raw IPs, `file://`, and embedded credentials), `15 MB` streaming byte limit, `36 MP` `Image.MAX_IMAGE_PIXELS` decompression-bomb cap, and canonical `resolve_safe_image_path()` checks in both validator and PyTorch `Dataset`.
- **LLM Auditor Security (`llm_auditor.py`):** Sanitizes untrusted metadata, wraps retrieved RAG chunks in `<untrusted_dataset_context>` delimiters, clamps finite tool arguments (`threshold_pct ∈ [0.01, 100.0]`, `min_confidence ∈ [0.0, 1.0]`, allowlisted `metric_name`), and uses `json.JSONDecoder.raw_decode` for nested JSON tool calls.

---

## Real End-to-End Run Outputs

### Phase 1: Fresh Playwright Scrape, License Provenance & Grounding DINO (`collect_and_annotate.py --force-scrape`)

```text
[scrape] Launching Playwright across 12 exercise sources (target=180, per_category_cap=20, min_edge=800px)...
[scrape] Weight_training: discovered 40 candidate files
[scrape] Stretching: discovered 40 candidate files
[scrape] Calisthenics: discovered 40 candidate files
[scrape] Pilates: discovered 40 candidate files
[scrape] Gymnastics: discovered 40 candidate files
[scrape] CrossFit: discovered 40 candidate files
[scrape] Push-ups: discovered 40 candidate files
[scrape] Kettlebells: discovered 40 candidate files
[scrape] Aerobics: discovered 40 candidate files
[scrape] Physical_exercise: discovered 40 candidate files
[scrape] Yoga: discovered 12 candidate files
[scrape] Running: discovered 0 candidate files
[scrape] Fetching license & attribution metadata for 412 candidates...
[scrape] Downloading 352 license-verified candidates...
[scrape] Finished with 165 unique high-res images. Counts={'Weight_training': 15, 'Stretching': 20, 'Calisthenics': 20, 'Pilates': 20, 'Gymnastics': 20, 'CrossFit': 13, 'Push-ups': 12, 'Kettlebells': 11, 'Aerobics': 9, 'Physical_exercise': 13, 'Yoga': 12}
[annotate] Loading models\grounding-dino-tiny on cpu (batch_size=4)...
Auto-labeling: 100%|██████████| 165/165 [03:32<00:00,  1.29s/it]
[validate] COCO JSON valid: 165 images, 155 annotations, 1 categories.
[verify] Saved 3x3 visual verification montage to runs\annotation_verification_grid.jpg
[verify] Saved flagged review montage to runs\flagged_review_grid.jpg
[verify] Report saved to data\verification_report.json: coverage=93.94%, mean_conf=0.568
[done] Saved COCO JSON to data\annotations.json (skipped 10 images with no person detection).
```

- **Provenance & Licenses (165 images, 0 `local://`):** `Public domain: 56`, `CC BY-SA 4.0: 53`, `CC BY 2.0: 18`, `CC0: 10`, `CC BY-SA 3.0: 10`, `CC BY 4.0: 6`, `CC BY 3.0: 4`, `CC BY-SA 2.0: 4`, `CC BY-SA 2.5: 4`.
- **Visual Inspection (`runs/annotation_verification_grid.jpg` & `runs/flagged_review_grid.jpg`):**
  - Clean verification grid confirms accurate person boxes across squats, stretching, gymnastics, kettlebells, and push-ups.
  - Flagged review grid surfaced 6 low-confidence (`<0.35`), 1 aspect-ratio outlier, and 12 `<1%` area boxes: distant athletes in wide outdoor parks/arenas (`id=34, 44, 51, 54, 55`) are valid small detections, while `id=4` (isolated squat bar, `conf=0.2855`) and `id=45` (empty outdoor gym bars, `conf=0.3459`) are false positives documented transparently in `data/verification_report.json`.

### Phase 1.4: OpenCV Letterbox & Affine Geometry Verification (`dataset.py`)

```text
[geometry] Numeric letterbox & affine corner transformation check PASSED.
[geometry] Saved before/after overlay to runs/geometry_check.png
```

### Phase 2: Custom CoordConv CNN Training & TensorBoard (`train.py`)

```text
[train] Device=cpu, params=2,364,356, train=124, val=31, epochs=18, baseline_val_iou=0.31661
{"epoch": 1, "train_loss": 0.85102, "val_loss": 0.77798, "val_iou": 0.31851, "baseline_val_iou": 0.31661, "lr": 0.0015}
...
{"epoch": 10, "train_loss": 0.69486, "val_loss": 0.73237, "val_iou": 0.34202, "baseline_val_iou": 0.31661, "lr": 0.000755}
{"epoch": 14, "train_loss": 0.69207, "val_loss": 0.7233, "val_iou": 0.34877, "baseline_val_iou": 0.31661, "lr": 0.0002761}
...
{"epoch": 18, "train_loss": 0.67358, "val_loss": 0.73394, "val_iou": 0.33792, "baseline_val_iou": 0.31661, "lr": 2.13e-05}
[verify] Reloaded best.pt (epoch 14): verified val_iou=0.34877 (recorded=0.34877, baseline=0.31661)
[train] Finished. Best val_loss=0.72330. Checkpoint saved to runs\exercise\best.pt
```

TensorBoard verification:
```text
scalars: ['loss/train', 'loss/val', 'metrics/val_iou', 'metrics/baseline_val_iou', 'lr']
images: ['augmented_sample_with_boxes', 'val_sample_with_boxes']
```

### Phase 3: Agentic RAG Data Auditor Demo (`llm_auditor.py --demo`)

Executed cleanly on **both** `--provider gemini` (`gemini-3.5-flash-lite` with automatic `gemini-3.1-flash-lite` fallback during a transient 503 spike) and `--provider ollama` (`llama3.1:8b-instruct-q5_K_M`):

```text
[auditor] Indexed 27 chunks into ChromaDB.

=== Demo Scenario 1 (Gemini: gemini-3.5-flash-lite & Ollama: llama3.1:8b-instruct-q5_K_M) ===
Retrieved Chunks: ["coco:images:026-050", "coco:images:051-075", "coco:images:076-100", "coco:images:001-025"]
Tool Call: find_small_bboxes(threshold_pct=1) -> total_annotations=155, small_bbox_count=12
Smallest 5:
  1. exercise_0034.jpg (id=34): 1189.8 / 1228800 px (0.0968%)
  2. exercise_0051.jpg (id=51): 2274.45 / 2176000 px (0.1045%)
  3. exercise_0054.jpg (id=54): 3104.73 / 2176000 px (0.1427%)
  4. exercise_0055.jpg (id=55): 4315.41 / 2176000 px (0.1983%)
  5. exercise_0085.jpg (id=85): 2729.79 / 1080320 px (0.2527%)

=== Demo Scenario 2 (Gemini: gemini-3.1-flash-lite & Ollama: llama3.1:8b-instruct-q5_K_M) ===
Retrieved Chunks: ["coco:summary", "coco:images:076-100", "coco:images:151-165", "coco:images:051-075"]
Tool Call: check_annotation_health(min_confidence=0.35)
Result: 165 images, 155 annotations, 10 unannotated IDs ([50, 52, 53, 72, 75, 90, 95, 123, 124, 127]),
        0 out-of-bounds, 6 low-confidence (<0.35: [4, 34, 36, 45, 73, 154]), 1 aspect outlier, mean_score=0.568.

=== Demo Scenario 3 (Gemini: gemini-3.5-flash-lite & Ollama: llama3.1:8b-instruct-q5_K_M) ===
Retrieved Chunks: ["metrics:summary", "metrics:epoch:13", "metrics:epoch:11", "metrics:epoch:14"]
Tool Calls: get_license_and_provenance_summary() + get_training_summary(metric_name="val_loss")
Result: 165 HTTPS URLs (0 local://), 9 open licenses, Epoch 14 best val_loss=0.7233, best val_iou=0.34877
        (exceeding center-box baseline 0.31661 by +0.03216).
```

### Automated Pentest & Regression Suite (`python -m pytest -v test_pipeline.py`)

```text
22 passed, 1 warning in 24.58s
```

---

## Known Limitations

- Training ran on CPU (`124` training / `31` validation samples across `11` diverse exercise categories) for 18 epochs, improving from `0.31851` to `0.34877` `val_iou` (`+0.03216` over the `0.31661` center-box baseline). Predicting a single `[x1, y1, x2, y2]` box from scratch on 124 diverse multi-person/outdoor scenes has an inherent ceiling compared to multi-box detectors or GPU-scaled datasets.
- Grounding DINO keeps the single highest-confidence person box per image; the 10 frames with no detection above `0.28` are preserved in `data/skipped_annotations.json` without synthetic negative labels.
