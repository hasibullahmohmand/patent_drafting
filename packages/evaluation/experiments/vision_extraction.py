"""Multimodal test: a vision-capable free model reads synthetic technical drawings.

Inputs are the generated drawings of ``evaluation.benchmarks.synthetic_drawings`` (synthetic, authorized
for external calls). For each drawing the local OCR engine runs first, then the vision model is asked
for reference labels, components and label bounding boxes. Detections are validated
(``agents.visual_evidence.validate``) and scored against the drawing-code annotations:

* label precision / recall (labels reported vs labels drawn);
* component match (reported component equals the drawn component name, Turkish-lowercased);
* bounding-box IoU between the model box and the annotated label box (only for boxes in the image);
* how many detections were OCR-confirmed (highlightable).

Usage:
    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.vision_extraction --model nvidia/nemotron-3.5-super-vl:free
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from agents import visual_evidence as VE
from graphs.drafting.e2e import AgentFailed, call_agent
from graphs.drafting.e2e_checks import tr_lower
from models.cache import ResponseCache
from models.openrouter import OpenRouterChatModel, fetch_catalog


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / union, 4) if union > 0 else 0.0


def score(detections: list[dict], annotations: list[dict]) -> dict:
    gold = {a["label"]: a for a in annotations}
    found = {d["label"]: d for d in detections}
    tp = [l for l in found if l in gold]
    ious = [iou(found[l]["model_bbox"], gold[l]["label_bbox"]) for l in tp if found[l]["model_bbox"] and found[l]["bbox_in_image"]]
    comp = [l for l in tp if found[l].get("component") and tr_lower(found[l]["component"]) == tr_lower(gold[l]["component"])]
    return {"labels_drawn": len(gold), "labels_reported": len(found), "label_precision": round(len(tp) / len(found), 4) if found else None,
            "label_recall": round(len(tp) / len(gold), 4), "component_exact_match": f"{len(comp)}/{len(tp)}",
            "bbox_reported": sum(1 for l in tp if found[l]["model_bbox"]), "bbox_iou_mean": round(sum(ious) / len(ious), 4) if ious else None,
            "bbox_iou_values": ious, "ocr_confirmed": sum(1 for d in detections if d["status"] == "ocr_confirmed"),
            "spurious_labels": sorted(set(found) - set(gold))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--drawings", type=Path, default=Path("../data/synthetic/drawings"))
    ap.add_argument("--out", type=Path, default=Path("../data/experiments/vision"))
    a = ap.parse_args(argv)
    if not a.model.endswith(":free"):
        print("only explicit :free models", file=sys.stderr)
        return 2
    entry = next((m for m in fetch_catalog()["data"] if m["id"] == a.model), None)
    if entry is None or "image" not in (entry.get("architecture") or {}).get("input_modalities", []):
        print(f"{a.model} is not in the catalog or does not accept images", file=sys.stderr)
        return 2
    params = entry.get("supported_parameters") or []
    llm = OpenRouterChatModel(model_id=a.model, temperature=0.0, seed=42 if "seed" in params else None, json_mode="response_format" in params,
                              accepts_images=True, require_parameters=True, timeout_seconds=300)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "apps" / "api" / "src"))
    from patent_api.services.documents import run_ocr

    figs = json.loads((a.drawings / "annotations.json").read_text(encoding="utf-8"))
    out = a.out / f"vision_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rows = []
    for f in figs:
        fig = {**f, "page": None, "ocr": run_ocr(Path(f["path"]))}
        hints = [{"ref": x["label"], "name": x["component"]} for x in f["annotations"]]
        sha = hashlib.sha256(Path(f["path"]).read_bytes()).hexdigest()
        row = {"case_id": f["case_id"], "figure": f["path"], "ocr_labels": [l["text"] for l in fig["ocr"]["lines"]]}
        for variant, h in (("no_text_hints", []), ("with_text_hints", hints)):
            parsed, errors = None, []
            for wait in (0, 30, 90):  # same model only; transient provider errors are retried, never routed elsewhere
                time.sleep(wait)
                try:
                    parsed, call = call_agent(llm, agent="visual_evidence", prompt_version=VE.PROMPT_VERSION, system=VE.SYSTEM_PROMPT,
                                              user=VE.build_user(fig, h), budget=2500, required=VE.REQUIRED_KEYS, classification="synthetic",
                                              cache=ResponseCache(), config=None, images=[{"path": f["path"], "sha256": sha}])
                    break
                except (AgentFailed, RuntimeError) as exc:
                    errors.append(str(exc)[:300])
            if parsed is None:
                row[variant] = {"status": "failed", "errors": errors}
                print(f["case_id"], variant, "FAILED", errors[-1][:200])
                continue
            det = VE.validate(parsed, fig)
            row[variant] = {"status": "ok", "attempt_errors": errors, "raw_output": call["raw_output"], "latency_s": call["latency_s"], "output_tokens": call.get("output_tokens"),
                            "cache_hit": call.get("cache_hit"), "detections": det, "score": score(det, f["annotations"])}
            print(f["case_id"], variant, json.dumps(row[variant]["score"], ensure_ascii=False))
        rows.append(row)
    (out / "results.json").write_text(json.dumps({"model_id": a.model, "label": "real_model_output_on_synthetic_drawings",
                                                  "annotation_source": "drawing code (exact positions)", "rows": rows}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
