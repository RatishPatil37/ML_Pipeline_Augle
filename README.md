# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end AI engineering pipeline that scrapes high-resolution images of people exercising via **Playwright**, automatically annotates bounding boxes using **Grounding DINO** in strict **COCO JSON** format, trains a **custom from-scratch PyTorch CNN localizer** with geometry-consistent **OpenCV** affine augmentations and **TensorBoard** tracking, and audits dataset health and training metrics via a **ChromaDB RAG + Function-Calling CLI**.

---

## Project Deliverables

| File | Description |
| :--- | :--- |
| `collect_and_annotate.py` | Playwright scraper (165 high-res exercise images) + Grounding DINO zero-shot COCO annotator + schema & statistical verification layer |
| `dataset.py` | Custom `CocoExerciseDataset` with OpenCV resizing, RGB normalization, affine/flip augmentations, and numeric/visual geometry verification |
| `train.py` | Custom from-scratch `ExerciseLocalizer` CNN (residual blocks + 4×4 spatial pooling), manual PyTorch loop, `Smooth L1 + IoU` loss, LR scheduler, early stopping, and TensorBoard logging |
| `llm_auditor.py` | ChromaDB + `sentence-transformers` RAG pipeline with Gemini (`gemini-3.5-flash-lite`) & native local Ollama fallback and 3 Python audit tools |
| `requirements.txt` | Exact pinned package versions tested in this environment |
| `README.md` | Setup guide, architecture justifications, verification design, and real end-to-end logged outputs |

---

## Setup Guide

```bash
# 1. Install pinned Python dependencies
pip install -r requirements.txt

# 2. Install Playwright Chromium browser
python -m playwright install chromium

# 3. Optional: Configure LLM credentials via .env (see .env.example)
# Copy .env.example to .env and add your GEMINI_API_KEY (for Gemini 3.5 Flash-Lite).
# Fallback (local Ollama — no paid API key required):
#   Ensure Ollama is running on http://localhost:11434 (e.g. llama3.1:8b-instruct-q5_K_M)
```

---

## End-to-End Execution Commands

```bash
# Phase 1: Scrape >=150 high-res exercise images, auto-label with Grounding DINO, validate & verify COCO JSON
python collect_and_annotate.py --target-count 165 --min-edge 800 --images-dir data/images --output-json data/annotations.json

# Phase 1.4: Verify OpenCV resize & affine corner geometry + save before/after overlay
python dataset.py --annotations data/annotations.json --images data/images --overlay runs/geometry_check.png

# Phase 2: Train custom from-scratch CNN localizer with TensorBoard & JSONL logging
python train.py --annotations data/annotations.json --images data/images --output runs/exercise --epochs 8 --batch-size 8

# Optional: Launch TensorBoard to inspect scalar curves and per-epoch augmented sample images
tensorboard --logdir runs/exercise

# Phase 3: Run Agentic RAG Data Auditor (two distinct tool-call demo scenarios or interactive CLI)
python llm_auditor.py --annotations data/annotations.json --metrics runs/exercise/metrics.jsonl --demo
```

---

## Architecture & Engineering Justifications

### 1. Custom From-Scratch CNN (`ExerciseLocalizer` in `train.py`)
- **No off-the-shelf backbone:** Built completely from scratch without ResNet, MobileNet, or pre-trained weights.
- **Depth & Kernel Sizes:** Four sequential downsampling stages (`3 → 32 → 64 → 128 → 256` channels) using `3×3` stride-2 convolutions (`BatchNorm2d` + `ReLU`) followed by a custom `ResidualBlock` at each scale. At `256×256` input resolution, 4 stride-2 stages produce a `16×16` feature map with sufficient receptive field to span full human poses while keeping CPU/edge training fast (<1M–2M params suited to ~165 images without severe overfitting).
- **Skip Connections:** Each stage includes an identity residual connection (`out = relu(bn2(conv2(relu(bn1(conv1(x))))) + x)`), stabilizing gradient backpropagation across 8 convolutional layers.
- **Spatial Pooling (`4×4`) vs. Global Pooling (`1×1`):** Global `AdaptiveAvgPool2d(1)` destroys all `(x, y)` spatial information before regression. Using `AdaptiveAvgPool2d((4, 4))` preserves a coarse `4×4` spatial grid (`256 × 4 × 4 = 4096` features) so the linear head (`4096 → 128 → 4`) can accurately localize where the person stands in the frame, followed by `Sigmoid` and coordinate ordering (`min/max`) to guarantee valid `[x1, y1, x2, y2]` boxes in `[0, 1]`.
- **Custom Loss, Scheduler & Early Stopping:** Hybrid `Smooth L1 + (1 - IoU)` loss balances smooth coordinate gradients (even when boxes do not overlap initially) with direct scale-invariant overlap optimization. Paired with `ReduceLROnPlateau` (`factor=0.5, patience=1`) and validation-loss early stopping (`patience=3`).

### 2. Geometry-Consistent OpenCV Pipeline (`dataset.py`)
- Images are resized to `256×256`, optionally horizontally flipped (`p=0.5`) and transformed via `cv2.getRotationMatrix2D` + `cv2.warpAffine` (rotation `±10°`, scale `0.92–1.08`, translation `±4%`).
- Rather than transforming `[x, y, w, h]` naively, all **four bounding-box corners** are projected through the exact same scaling, horizontal flip (`x' = size - x`), and `cv2.transform(corners, M)` affine matrix, then enclosed via axis-aligned `min/max` bounds and clipped to `[0, size]`.
- Images are normalized channel-wise with ImageNet mean/std, with `denormalize_image()` provided for TensorBoard image visualization.

### 3. Multi-Layer Verification Pipeline
1. **COCO Schema & Bounds Validator (`validate_coco_json`):** Enforces unique IDs, referential integrity, `iscrowd == 0`, `area == w * h`, and strict pixel bounds (`0 <= x, x+w <= W`, `0 <= y, y+h <= H`).
2. **Annotation Quality Audit (`verify_annotations`):** Computes annotation coverage %, confidence score statistics, aspect-ratio outliers (`h/w < 0.2` or `> 6.0`), `<1%` area outliers, writes `data/verification_report.json`, and saves a 3×3 annotated visual grid (`runs/annotation_verification_grid.jpg`).
3. **Geometry Check (`dataset.py`):** Runs a numeric assertion on a known affine translation and renders a side-by-side before/after augmentation overlay (`runs/geometry_check.png`).
4. **Checkpoint Verification (`train.py`):** Reloads `runs/exercise/best.pt` post-training and re-evaluates validation IoU against the recorded metric.

### 4. Agentic RAG Auditor (`llm_auditor.py`)
- **Chunking & Retrieval:** Indexes `coco:summary`, batches of 25 images (`coco:images:001-025`, ...), and per-epoch records (`metrics:epoch:01`, ...) into an in-memory **ChromaDB** collection embedded with `sentence-transformers/all-MiniLM-L6-v2`.
- **LLM & Fallback:** Uses **Google Gemini (`gemini-3.5-flash-lite`)** when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is configured, and automatically falls back to **local Ollama (`/api/chat`, e.g. `llama3.1:8b-instruct-q5_K_M`)** with zero paid API keys required.
- **Deterministic Python Tools:**
  - `find_small_bboxes(threshold_pct)`: computes exact pixel-area percentages `(w*h)/(W*H)*100` from COCO JSON.
  - `check_annotation_health()`: compares image vs. annotation IDs, checks bounds, low-confidence labels, aspect outliers, and category/tag distributions.
  - `get_training_summary()`: summarizes epoch progression and best validation checkpoints from `metrics.jsonl`.

---

## Real End-to-End Run Outputs

### Phase 1: Playwright Collection, Grounding DINO Auto-Labeling & Verification (`collect_and_annotate.py`)

```text
[scrape] Found 165 cached high-res images; skipping scrape.
[annotate] Loading models\grounding-dino-tiny on cpu (batch_size=4)...
Auto-labeling: 100%|██████████| 165/165 [02:38<00:00,  1.04it/s]
[validate] COCO JSON valid: 165 images, 154 annotations, 1 categories.
[verify] Saved 3x3 visual verification montage to runs\annotation_verification_grid.jpg
[verify] Annotation verification report saved to data\verification_report.json: coverage=93.33%, mean_conf=0.5791
[done] Saved COCO JSON to data\annotations.json (skipped 11 images with no person detection).
```

- **Scraped high-res images:** 165 unique SHA-256 deduplicated images (`min_edge >= 800px`)
- **Valid COCO annotations:** 154 (`person`, `iscrowd=0`, `coverage=93.33%`, `mean_conf=0.5791`)
- **Verification findings (`data/verification_report.json`):** 11 unannotated images, 0 out-of-bounds boxes, 7 low-confidence labels (`< 0.35`), 1 aspect-ratio outlier, 8 small boxes (`< 1%` image area)

### Phase 1.4: OpenCV Geometry Verification (`dataset.py`)

```text
[geometry] Numeric affine corner transformation check PASSED.
[geometry] Saved before/after overlay to runs/geometry_check.png
```

### Phase 2: Custom CNN Training & TensorBoard Logging (`train.py`)

```text
[train] Device=cpu, train=124, val=30, epochs=6
{"epoch": 1, "train_loss": 0.65534, "val_loss": 0.7453, "val_iou": 0.30097, "lr": 0.001}
{"epoch": 2, "train_loss": 0.61311, "val_loss": 0.76095, "val_iou": 0.29407, "lr": 0.001}
{"epoch": 3, "train_loss": 0.61589, "val_loss": 0.76092, "val_iou": 0.29406, "lr": 0.001}
{"epoch": 4, "train_loss": 0.5998, "val_loss": 0.71251, "val_iou": 0.32466, "lr": 0.0005}
{"epoch": 5, "train_loss": 0.59388, "val_loss": 0.69448, "val_iou": 0.33954, "lr": 0.0005}
{"epoch": 6, "train_loss": 0.59658, "val_loss": 0.72823, "val_iou": 0.3135, "lr": 0.0005}
[verify] Reloaded best.pt (epoch 5): verified val_iou=0.33954 (recorded=0.33954)
[train] Finished. Best val_loss=0.69448. Checkpoint saved to runs\exercise\best.pt
```

TensorBoard event verification:
```text
scalars: ['loss/train', 'loss/val', 'metrics/val_iou', 'lr']
images: ['augmented_sample_with_boxes'] steps: 4
```

### Phase 3: Agentic RAG Data Auditor Demo (`llm_auditor.py --demo`)

Verified with both **Google Gemini (`gemini-3.5-flash-lite`)** (primary) and **local Ollama (`llama3.1:8b-instruct-q5_K_M`)** (offline fallback):

```text
[auditor] Indexed 15 chunks into ChromaDB.

=== Demo Scenario 1 ===
Question: "Are any bounding boxes unusually small (under 1% of image area, i.e. threshold_pct=1.0), and what are the smallest 5 boxes?"
Provider/Model: gemini / gemini-3.5-flash-lite (also verified on ollama / llama3.1:8b-instruct-q5_K_M)
Retrieved Chunks: ["coco:images:126-150", "coco:images:151-165", "coco:images:101-125", "coco:images:026-050"]
Tool Call: find_small_bboxes(threshold_pct=1) -> total_annotations=154, small_bbox_count=8
Answer:
  8 bounding boxes are under 1% of image area. Smallest 5:
  1. image_id=146 (exercise_0146.jpg): 2181.42 / 2176000 px (0.1002%)
  2. image_id=143 (exercise_0143.jpg): 4740.69 / 2176000 px (0.2179%)
  3. image_id=157 (exercise_0157.jpg): 3409.10 / 970240 px (0.3514%)
  4. image_id=127 (exercise_0127.jpg): 5708.27 / 1081600 px (0.5278%)
  5. image_id=134 (exercise_0134.jpg): 7204.60 / 1100800 px (0.6545%)

=== Demo Scenario 2 ===
Question: "Verify the dataset annotation health (pass min_confidence=0.35): how many unannotated images, out-of-bounds boxes, low-confidence labels, and source category counts exist?"
Provider/Model: gemini / gemini-3.5-flash-lite
Retrieved Chunks: ["coco:summary", "coco:images:026-050", "coco:images:126-150", "coco:images:101-125"]
Tool Call: check_annotation_health(min_confidence=0.35) -> total_images=165, total_annotations=154
Answer:
  - Unannotated images: 11 (IDs: [4, 9, 20, 21, 100, 142, 144, 145, 147, 149, 156])
  - Out-of-bounds boxes: 0
  - Low-confidence labels (<0.35): 7 (IDs: [19, 68, 74, 127, 143, 146, 148])
  - Categories/tags: person=154 | Weight_training=114, Calisthenics=46, cached=5

=== Demo Scenario 3 ===
Question: "How did the custom CNN training perform across epochs (best val_loss, best val_iou, and learning rate progression)?"
Provider/Model: gemini / gemini-3.5-flash-lite
Retrieved Chunks: ["metrics:epoch:02", "metrics:epoch:03", "metrics:epoch:01", "metrics:epoch:06"]
Tool Call: get_training_summary(metric_name="val_loss")
Answer:
  - Best val_loss: 0.69448 (Epoch 5)
  - Best val_iou: 0.33954 (Epoch 5)
  - LR progression: 0.001 (Epochs 1–3) -> 0.0005 (Epochs 4–6 via ReduceLROnPlateau)
```

---

## Known Limitations & Notes

- Training ran on CPU for 6 epochs (`train=124, val=30`) on a 154-sample single-box dataset, reaching `val_iou=0.33954`. Longer training or GPU acceleration would improve localization precision further.
- For images containing multiple people (e.g. group calisthenics), the auto-labeling pipeline keeps the single highest-confidence primary person box per image; the remaining 11 images where Grounding DINO returned no box above threshold (`0.25`) are preserved in `data/annotations.json` without fabricated labels and surfaced cleanly by the RAG auditor.

