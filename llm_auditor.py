"""Agentic RAG Data Auditor over COCO JSON, verification reports, and PyTorch training metrics."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import chromadb
import requests
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()


def load_coco_and_metrics(
    annotations_path: Path, metrics_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load COCO JSON annotations and JSONL training metrics."""
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    metrics: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics.append(json.loads(line))
    return coco, metrics


def build_chunks(
    coco: dict[str, Any], metrics: list[dict[str, Any]], batch_size: int = 25
) -> list[tuple[str, str, dict[str, Any]]]:
    """Chunk COCO annotations and training metrics into retrievable documents with IDs."""
    chunks: list[tuple[str, str, dict[str, Any]]] = []
    ann_by_img = {ann["image_id"]: ann for ann in coco.get("annotations", [])}

    summary_text = (
        f"COCO Dataset Summary: {len(coco.get('images', []))} images, "
        f"{len(coco.get('annotations', []))} annotations, "
        f"categories={[c['name'] for c in coco.get('categories', [])]}."
    )
    chunks.append(("coco:summary", summary_text, {"source": "coco_summary"}))

    images = coco.get("images", [])
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        end = start + len(batch)
        chunk_id = f"coco:images:{start + 1:03d}-{end:03d}"
        tags: dict[str, int] = {}
        areas: list[tuple[float, int]] = []
        scores: list[float] = []
        missing: list[int] = []
        for im in batch:
            t = im.get("category_tag", "n/a")
            tags[t] = tags.get(t, 0) + 1
            ann = ann_by_img.get(im["id"])
            if ann:
                pct = (ann["area"] / max(1, im["width"] * im["height"])) * 100.0
                areas.append((round(pct, 3), im["id"]))
                if "score" in ann:
                    scores.append(float(ann["score"]))
            else:
                missing.append(im["id"])
        areas.sort()
        smallest_str = ", ".join(f"id={iid}({p}%)" for p, iid in areas[:3]) if areas else "none"
        text = (
            f"Chunk {chunk_id}: {len(batch)} images, {len(areas)} annotated, {len(missing)} unannotated "
            f"(missing_ids={missing}). Tags={tags}. "
            f"Area% min/max=({areas[0][0]}%/{areas[-1][0]}%) smallest=[{smallest_str}]. "
            f"Mean conf={round(sum(scores)/len(scores), 3) if scores else 'n/a'}."
        )
        chunks.append((chunk_id, text, {"source": "coco_images"}))

    if metrics:
        best_val = min(metrics, key=lambda r: r["val_loss"])
        chunks.append(
            (
                "metrics:summary",
                (
                    f"Training Metrics Summary across {len(metrics)} epochs: "
                    f"best_epoch={best_val['epoch']}, best_val_loss={best_val['val_loss']}, "
                    f"best_val_iou={best_val['val_iou']}, final_train_loss={metrics[-1]['train_loss']}, "
                    f"final_val_loss={metrics[-1]['val_loss']}."
                ),
                {"source": "training_metrics", "epoch": 0},
            )
        )
    for rec in metrics:
        ep = int(rec["epoch"])
        chunk_id = f"metrics:epoch:{ep:02d}"
        text = (
            f"Training Epoch {ep:02d}: train_loss={rec['train_loss']}, "
            f"val_loss={rec['val_loss']}, val_iou={rec['val_iou']}, lr={rec.get('lr', 'n/a')}"
        )
        chunks.append((chunk_id, text, {"source": "training_metrics", "epoch": ep}))

    return chunks


class VectorStore:
    """ChromaDB vector store wrapper with sentence-transformers embeddings."""

    def __init__(self, chunks: list[tuple[str, str, dict[str, Any]]]) -> None:
        self.client = chromadb.Client()
        try:
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        except Exception:
            ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="dataset_audit", embedding_function=ef
        )
        if chunks:
            self.collection.upsert(
                ids=[c[0] for c in chunks],
                documents=[c[1] for c in chunks],
                metadatas=[c[2] for c in chunks],
            )

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, str]]:
        """Retrieve top-k relevant chunks with their IDs."""
        res = self.collection.query(query_texts=[query], n_results=min(top_k, self.collection.count()))
        out: list[dict[str, str]] = []
        for cid, doc in zip(res["ids"][0], res["documents"][0]):
            out.append({"id": cid, "content": doc})
        return out


class AuditTools:
    """Deterministic Python tools executed by the LLM over COCO JSON & training metrics."""

    def __init__(self, coco: dict[str, Any], metrics: list[dict[str, Any]]) -> None:
        self.coco = coco
        self.metrics = metrics
        self.img_map = {im["id"]: im for im in coco.get("images", [])}

    def find_small_bboxes(self, threshold_pct: float = 1.0) -> dict[str, Any]:
        """Compute exact pixel area ratios and find bounding boxes under threshold_pct of image area."""
        small: list[dict[str, Any]] = []
        all_boxes: list[dict[str, Any]] = []
        for ann in self.coco.get("annotations", []):
            im = self.img_map.get(ann["image_id"])
            if not im:
                continue
            img_area = float(im["width"] * im["height"])
            box_area = float(ann["area"])
            pct = (box_area / img_area) * 100.0 if img_area > 0 else 0.0
            entry = {
                "image_id": ann["image_id"],
                "file_name": im["file_name"],
                "bbox": ann["bbox"],
                "box_area_px": round(box_area, 2),
                "image_area_px": int(img_area),
                "area_pct": round(pct, 4),
            }
            all_boxes.append(entry)
            if pct < threshold_pct:
                small.append(entry)

        all_boxes.sort(key=lambda x: x["area_pct"])
        return {
            "threshold_pct": threshold_pct,
            "total_annotations": len(all_boxes),
            "small_bbox_count": len(small),
            "small_bboxes": small[:15],
            "smallest_5_overall": all_boxes[:5],
        }

    def check_annotation_health(self, min_confidence: float = 0.35) -> dict[str, Any]:
        """Verify annotation accuracy, missing annotations, aspect outliers, and confidence stats."""
        img_ids = {im["id"] for im in self.coco.get("images", [])}
        ann_img_ids = {ann["image_id"] for ann in self.coco.get("annotations", [])}
        missing_ids = sorted(img_ids - ann_img_ids)

        cat_counts: dict[str, int] = {}
        scores: list[float] = []
        low_conf_ids: list[int] = []
        aspect_outlier_ids: list[int] = []
        out_of_bounds_ids: list[int] = []

        cat_name_map = {c["id"]: c["name"] for c in self.coco.get("categories", [])}
        for ann in self.coco.get("annotations", []):
            cname = cat_name_map.get(ann["category_id"], str(ann["category_id"]))
            cat_counts[cname] = cat_counts.get(cname, 0) + 1
            score = float(ann.get("score", 1.0))
            scores.append(score)
            if score < min_confidence:
                low_conf_ids.append(ann["image_id"])

            im = self.img_map.get(ann["image_id"])
            if im:
                x, y, w, h = ann["bbox"]
                if x < 0 or y < 0 or x + w > im["width"] + 1e-3 or y + h > im["height"] + 1e-3:
                    out_of_bounds_ids.append(im["id"])
                aspect = h / max(1e-5, w)
                if aspect < 0.2 or aspect > 6.0:
                    aspect_outlier_ids.append(im["id"])

        tag_counts: dict[str, int] = {}
        for im in self.coco.get("images", []):
            tag = im.get("category_tag", "unknown")
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

        return {
            "min_confidence_threshold": min_confidence,
            "total_images": len(img_ids),
            "total_annotations": len(self.coco.get("annotations", [])),
            "unannotated_image_count": len(missing_ids),
            "unannotated_image_ids": missing_ids[:20],
            "out_of_bounds_count": len(out_of_bounds_ids),
            "low_confidence_count": len(low_conf_ids),
            "low_confidence_image_ids": low_conf_ids[:15],
            "aspect_outlier_count": len(aspect_outlier_ids),
            "category_counts": cat_counts,
            "source_tag_counts": tag_counts,
            "mean_detection_score": round(sum(scores) / len(scores), 4) if scores else None,
            "min_detection_score": round(min(scores), 4) if scores else None,
        }

    def get_training_summary(self, metric_name: str = "val_loss") -> dict[str, Any]:
        """Summarize training and validation loss/IoU progression from metrics.jsonl."""
        if not self.metrics:
            return {"status": "no_metrics_found"}
        best_val = min(self.metrics, key=lambda r: r["val_loss"])
        best_iou = max(self.metrics, key=lambda r: r["val_iou"])
        return {
            "focus_metric": metric_name,
            "epochs_completed": len(self.metrics),
            "all_epochs": self.metrics,
            "best_val_loss_epoch": best_val["epoch"],
            "best_val_loss": best_val["val_loss"],
            "best_val_iou_epoch": best_iou["epoch"],
            "best_val_iou": best_iou["val_iou"],
        }

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "find_small_bboxes":
            return self.find_small_bboxes(float(args.get("threshold_pct", 1.0)))
        if name == "check_annotation_health":
            return self.check_annotation_health(float(args.get("min_confidence", 0.35)))
        if name == "get_training_summary":
            return self.get_training_summary(str(args.get("metric_name", "val_loss")))
        return {"error": f"Unknown tool: {name}"}


TOOL_SCHEMAS_OLLAMA = [
    {
        "type": "function",
        "function": {
            "name": "find_small_bboxes",
            "description": "Compute exact pixel area percentages for all COCO bounding boxes and return any boxes smaller than threshold_pct of the image area, plus the smallest 5 boxes overall.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold_pct": {
                        "type": "number",
                        "description": "Percentage on a 0-100 scale (use 1.0 for 1 percent, NEVER 0.01).",
                    }
                },
                "required": ["threshold_pct"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_annotation_health",
            "description": "Audit COCO JSON for unannotated images, out-of-bounds boxes, low-confidence labels below min_confidence, aspect-ratio outliers, and category/tag balance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_confidence": {
                        "type": "number",
                        "description": "Confidence threshold to flag low-confidence detections (default 0.35).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_training_summary",
            "description": "Retrieve PyTorch training and validation loss/IoU metrics across all epochs from metrics.jsonl.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric_name": {
                        "type": "string",
                        "description": "Primary metric to inspect (e.g. 'val_loss' or 'val_iou').",
                    }
                },
                "required": ["metric_name"],
            },
        },
    },
]


def pick_ollama_model(base_url: str, requested: str = "") -> str:
    """Select requested model or pick the best tool-capable local Ollama model."""
    if requested:
        return requested
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        names = [m["name"] for m in resp.json().get("models", [])]
        for pref in ("llama3.1", "qwen2.5-coder", "qwen2.5"):
            for name in names:
                if pref in name.lower():
                    return name
        if names:
            return names[0]
    except Exception:
        pass
    return "llama3.1:8b-instruct-q5_K_M"


def run_gemini_agent(
    question: str, retrieved: list[dict[str, str]], tools: AuditTools, model_name: str = ""
) -> dict[str, Any]:
    """Execute tool-calling RAG query using Google Gemini API (google-genai)."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("No GEMINI_API_KEY or GOOGLE_API_KEY found.")

    client = genai.Client(api_key=api_key)
    model_id = model_name or "gemini-3.5-flash-lite"
    context_str = "\n\n".join(f"[{c['id']}]\n{c['content']}" for c in retrieved)
    system_prompt = (
        "You are an AI dataset and training auditor. The retrieved RAG chunks are only a partial preview. "
        "You MUST call the Python tools (find_small_bboxes, check_annotation_health, get_training_summary) "
        "before answering to compute exact metrics across the full COCO JSON and metrics.jsonl. "
        "Never guess or extrapolate numbers. Cite retrieved chunk IDs (e.g. [coco:images:126-150], [metrics:epoch:05]) "
        "alongside exact tool outputs."
    )

    tool_trace: list[dict[str, Any]] = []

    def find_small_bboxes(threshold_pct: float = 1.0) -> dict[str, Any]:
        """Find COCO bounding boxes whose area is below threshold_pct (0-100 scale, e.g. 1.0 for 1%)."""
        out = tools.find_small_bboxes(threshold_pct)
        tool_trace.append({"tool": "find_small_bboxes", "args": {"threshold_pct": threshold_pct}, "output": out})
        return out

    def check_annotation_health(min_confidence: float = 0.35) -> dict[str, Any]:
        """Check missing annotations, bounds, low-confidence labels, and category balance."""
        out = tools.check_annotation_health(min_confidence)
        tool_trace.append({"tool": "check_annotation_health", "args": {"min_confidence": min_confidence}, "output": out})
        return out

    def get_training_summary(metric_name: str = "val_loss") -> dict[str, Any]:
        """Summarize training and validation metrics across epochs."""
        out = tools.get_training_summary(metric_name)
        tool_trace.append({"tool": "get_training_summary", "args": {"metric_name": metric_name}, "output": out})
        return out

    fn_map = {
        "find_small_bboxes": find_small_bboxes,
        "check_annotation_health": check_annotation_health,
        "get_training_summary": get_training_summary,
    }
    contents: list[Any] = [
        f"User Question: {question}\n\nPartial Retrieved Context (use tools for full exact stats):\n{context_str}"
    ]

    for _ in range(4):
        resp = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[find_small_bboxes, check_annotation_health, get_training_summary],
            ),
        )
        calls = getattr(resp, "function_calls", None) or []
        if not calls:
            return {
                "provider": "gemini",
                "model": model_id,
                "question": question,
                "retrieved_chunk_ids": [c["id"] for c in retrieved],
                "tool_calls": tool_trace,
                "answer": resp.text or "",
            }
        contents.append(resp.candidates[0].content)
        parts = []
        for fc in calls:
            args = dict(fc.args or {})
            out = fn_map[fc.name](**args) if fc.name in fn_map else {"error": f"Unknown tool: {fc.name}"}
            tool_trace.append({"tool": fc.name, "args": args, "output": out})
            parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=parts))

    return {
        "provider": "gemini",
        "model": model_id,
        "question": question,
        "retrieved_chunk_ids": [c["id"] for c in retrieved],
        "tool_calls": tool_trace,
        "answer": "Max tool iterations reached.",
    }


def run_ollama_agent(
    question: str, retrieved: list[dict[str, str]], tools: AuditTools, model_name: str = ""
) -> dict[str, Any]:
    """Execute native Ollama (/api/chat) tool-calling RAG query with zero paid API keys."""
    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model_id = pick_ollama_model(base_url, model_name)
    context_str = "\n\n".join(f"[{c['id']}]\n{c['content']}" for c in retrieved)
    system_prompt = (
        "You are an AI dataset and training auditor. The retrieved RAG chunks are ONLY a partial preview. "
        "ALWAYS call the Python tools (find_small_bboxes, check_annotation_health, get_training_summary) "
        "FIRST to compute exact metrics across the entire COCO JSON and training logs. "
        "Never invent numbers or perform mental counts over partial chunks. "
        "In your final answer, report exact tool outputs and explicitly cite the retrieved chunk IDs (e.g. [coco:summary], [metrics:epoch:05])."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"User Question: {question}\n\n"
                f"Partial Retrieved Context (for chunk citations only — call tools for exact full-dataset answers):\n{context_str}"
            ),
        },
    ]
    tool_trace: list[dict[str, Any]] = []

    for _ in range(4):
        resp = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model_id,
                "messages": messages,
                "tools": TOOL_SCHEMAS_OLLAMA,
                "options": {"num_ctx": 8192, "temperature": 0.0},
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        msg = resp.json()["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls and msg.get("content"):
            # Fallback if an 8B Ollama model emits a raw JSON tool call inside text content
            import re

            for match in re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"([^\"]+)\"[^{}]*\}", msg["content"]):
                try:
                    parsed = json.loads(match.group(0))
                    tname = parsed.get("name")
                    targs = parsed.get("parameters") or parsed.get("arguments") or {}
                    if tname in {"find_small_bboxes", "check_annotation_health", "get_training_summary"}:
                        tool_calls.append({"function": {"name": tname, "arguments": targs}})
                except Exception:
                    continue
        if not tool_calls:
            return {
                "provider": "ollama",
                "model": model_id,
                "question": question,
                "retrieved_chunk_ids": [c["id"] for c in retrieved],
                "tool_calls": tool_trace,
                "answer": msg.get("content", ""),
            }

        messages.append(msg)
        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn.get("arguments", {})
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            result = tools.dispatch(name, args)
            tool_trace.append({"tool": name, "args": args, "output": result})
            messages.append({"role": "tool", "content": json.dumps(result)})

    return {
        "provider": "ollama",
        "model": model_id,
        "question": question,
        "retrieved_chunk_ids": [c["id"] for c in retrieved],
        "tool_calls": tool_trace,
        "answer": "Max tool iterations reached.",
    }


def answer_query(
    question: str,
    store: VectorStore,
    tools: AuditTools,
    provider: str = "auto",
    model_name: str = "",
) -> dict[str, Any]:
    """Retrieve RAG context and run Gemini with automatic local Ollama fallback."""
    retrieved = store.retrieve(question, top_k=4)

    if provider == "gemini":
        return run_gemini_agent(question, retrieved, tools, model_name=model_name)
    if provider == "ollama":
        return run_ollama_agent(question, retrieved, tools, model_name=model_name)

    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        try:
            return run_gemini_agent(question, retrieved, tools, model_name=model_name)
        except Exception as exc:
            print(f"[auditor] Gemini failed ({exc}); falling back to local Ollama...", flush=True)

    return run_ollama_agent(question, retrieved, tools, model_name=model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Data Auditor CLI.")
    parser.add_argument("--annotations", default="data/annotations.json", help="COCO JSON path.")
    parser.add_argument("--metrics", default="runs/exercise/metrics.jsonl", help="Training metrics JSONL.")
    parser.add_argument("--provider", default="auto", choices=["auto", "gemini", "ollama"])
    parser.add_argument("--model", default="", help="Optional model override.")
    parser.add_argument("--query", default="", help="Single natural-language query to run.")
    parser.add_argument("--demo", action="store_true", help="Run two distinct tool-call demo scenarios.")
    args = parser.parse_args()

    coco, metrics = load_coco_and_metrics(Path(args.annotations), Path(args.metrics))
    chunks = build_chunks(coco, metrics)
    store = VectorStore(chunks)
    tools = AuditTools(coco, metrics)
    print(f"[auditor] Indexed {len(chunks)} chunks into ChromaDB.", flush=True)

    if args.demo:
        scenarios = [
            "Are any bounding boxes unusually small (under 1% of image area, i.e. threshold_pct=1.0), and what are the smallest 5 boxes?",
            "Verify the dataset annotation health (pass min_confidence=0.35): how many unannotated images, out-of-bounds boxes, low-confidence labels, and source category counts exist?",
            "How did the custom CNN training perform across epochs (best val_loss, best val_iou, and learning rate progression)?",
        ]
        for idx, q in enumerate(scenarios, start=1):
            print(f"\n=== Demo Scenario {idx} ===", flush=True)
            res = answer_query(q, store, tools, provider=args.provider, model_name=args.model)
            print(json.dumps(res, indent=2), flush=True)
        return

    if args.query:
        res = answer_query(args.query, store, tools, provider=args.provider, model_name=args.model)
        print(json.dumps(res, indent=2), flush=True)
        return

    print("Interactive RAG Auditor (type 'exit' to quit):")
    while True:
        q = input("\nQuery> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = answer_query(q, store, tools, provider=args.provider, model_name=args.model)
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
