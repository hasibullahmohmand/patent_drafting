"""Element-extraction experiments A–D: input preparation, model runs, evaluation artifacts.

Why this module exists
----------------------
It builds identical-format requests for the four controlled conditions, runs them through one
generator with one prompt version and fixed generation settings, and writes:

    <out>/config.json            model configuration, prompt version, settings, seeds
    <out>/inputs_manifest.jsonl  per case/condition: document, text length, truncation, images
    <out>/predictions/*.json     raw model output, parsed JSON, parse errors, runtime
    <out>/metrics.json           strict and optimistic-bound P/R/F1 per condition (if a model ran)
    <out>/unresolved_matches.csv predictions needing manual mapping
    <out>/reference_elements*.   auto-generated (unverified) references used for evaluation

Backends: ``dry-run`` prepares and records inputs only (no predictions, no metrics — nothing is
fabricated); ``qwen`` runs ``models.qwen_vl.QwenVLGenerator`` on a CUDA GPU (Colab).
Images for B/D are those labelled ``current_invention`` (expert labels from the image-label
annotation CSV override heuristic ones). Cases without such images skip B/D rather than
silently repeating A/C.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agents.element_suggestions import CONDITIONS, PROMPT_VERSION, ElementExtractor, ExtractionRequest, build_messages
from evaluation.benchmarks.pilot_cases import build_reference_elements, load_case_data, write_reference_annotation_csv
from evaluation.extraction_metrics import evaluate_case, load_manual_mappings, load_reference_annotations, write_unresolved_csv
from rag.ingestion.jsonl_io import write_json, write_jsonl


@dataclass
class ExtractionConfig:
    cases_dir: Path
    kb_dir: Path
    output_dir: Path
    backend: str = "dry-run"
    conditions: tuple[str, ...] = ("A", "B", "C", "D")
    case_ids: tuple[str, ...] = ()
    max_chars: int = 12000
    max_images: int = 4
    max_new_tokens: int = 1024
    seed: int = 42
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    dtype: str = "auto"
    quantization: str | None = None
    max_pixels: int = 768 * 28 * 28
    reference_annotations: Path | None = None
    manual_mappings: Path | None = None
    model_kwargs: dict = field(default_factory=dict)


def _expert_image_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig") as h:
        return {r["image_id"]: r["expert_label"].strip() for r in csv.DictReader(h) if (r.get("expert_label") or "").strip()}


def build_requests(cfg: ExtractionConfig) -> tuple[list[ExtractionRequest], list[dict]]:
    model_dir = cfg.cases_dir / "model_inputs"
    expert = _expert_image_labels(cfg.cases_dir / "image_label_annotation.csv")
    payloads: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for f in sorted(model_dir.glob("*/*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        payloads[p["case_id"]][p["role"]].append(p)
    requests, manifest = [], []
    for case_id in sorted(payloads):
        if cfg.case_ids and case_id not in cfg.case_ids:
            continue
        for cond in cfg.conditions:
            spec = CONDITIONS[cond]
            docs = payloads[case_id].get(spec["role"], [])
            base = {"case_id": case_id, "condition": cond, "document_role": spec["role"]}
            if not docs:
                manifest.append({**base, "status": "skipped", "reason": f"no_model_input_document:{spec['role']}"})
                continue
            doc = max(docs, key=lambda p: len(p["text"]))  # main document if several (e.g. 2 reports)
            text = doc["text"][: cfg.max_chars]
            images, image_ids, label_sources = [], [], []
            if spec["images"]:
                for img in doc["images"]:
                    lbl, src = (expert[img["image_id"]], "expert_verified") if img["image_id"] in expert else (img["label"], img["label_source"])
                    if lbl == "current_invention" and len(images) < cfg.max_images:
                        images.append(cfg.cases_dir / img["relative_path"])
                        image_ids.append(img["image_id"])
                        label_sources.append(src)
                if not images:
                    manifest.append({**base, "status": "skipped", "reason": "no_current_invention_images", "document_id": doc["document_id"]})
                    continue
            req = ExtractionRequest(
                case_id=case_id, condition=cond, document_id=doc["document_id"], document_role=spec["role"],
                text=text, images=tuple(images), image_ids=tuple(image_ids), text_truncated=len(doc["text"]) > cfg.max_chars,
            )
            requests.append(req)
            manifest.append({
                **base, "status": "prepared", "document_id": doc["document_id"], "text_chars": len(text),
                "text_truncated": req.text_truncated, "images": list(image_ids), "image_label_sources": label_sources,
                "alternative_documents_not_used": len(docs) - 1,
            })
    return requests, manifest


def run_extraction_experiment(cfg: ExtractionConfig) -> dict:
    out = cfg.output_dir
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    requests, manifest = build_requests(cfg)
    with (out / "inputs_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as h:
        for row in manifest:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")

    case_data = load_case_data(cfg.cases_dir)
    with (cfg.kb_dir / "elements.jsonl").open(encoding="utf-8") as h:
        kb_elements = [json.loads(line) for line in h]
    references = build_reference_elements(case_data, kb_elements)
    write_jsonl(out / "reference_elements.jsonl", references)
    write_reference_annotation_csv(references, out / "reference_elements_annotation.csv")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    config.update({"prompt_version": PROMPT_VERSION, "requests_prepared": len(requests)})
    if requests:  # store one rendered prompt for transparency (text abbreviated)
        system, user = build_messages(requests[0])
        config["system_prompt"] = system
        config["user_prompt_template_example"] = user[:600] + ("…" if len(user) > 600 else "")

    if cfg.backend == "dry-run":
        config["status"] = "dry_run_inputs_only_no_model_outputs"
        write_json(out / "config.json", config)
        return config

    if cfg.backend != "qwen":
        raise ValueError(f"unknown backend {cfg.backend!r}")
    from models.qwen_vl import QwenVLGenerator

    t0 = time.perf_counter()
    generator = QwenVLGenerator(cfg.model_id, dtype=cfg.dtype, quantization=cfg.quantization, max_pixels=cfg.max_pixels, seed=cfg.seed, **cfg.model_kwargs)
    load_s = time.perf_counter() - t0
    config["model_config"] = generator.config
    extractor = ElementExtractor(generator, max_new_tokens=cfg.max_new_tokens, run_id=out.name)

    refs_by_case = defaultdict(list)
    for r in references:
        refs_by_case[r.case_id].append(r)
    annotations = load_reference_annotations(cfg.reference_annotations)
    manual = load_manual_mappings(cfg.manual_mappings)
    per_condition = defaultdict(list)
    runtimes, case_results = [], []
    for req in requests:
        try:
            res = extractor.extract(req)
        except Exception as exc:  # noqa: BLE001 - e.g. CUDA OOM; record and continue
            write_json(out / "predictions" / f"{req.case_id.replace(':', '_')}__{req.condition}.json",
                       {"case_id": req.case_id, "condition": req.condition, "error": f"{type(exc).__name__}: {exc}"[:500]})
            continue
        evaluation = evaluate_case(res.elements, refs_by_case.get(req.case_id, []), annotations, manual)
        write_json(out / "predictions" / f"{req.case_id.replace(':', '_')}__{req.condition}.json", {
            "case_id": req.case_id, "condition": req.condition, "document_id": req.document_id,
            "image_ids": list(req.image_ids), "raw_output": res.raw_output, "parsed": res.parsed,
            "parse_error": res.parse_error, "extracted_elements": [e.model_dump(mode="json") for e in res.elements],
            "runtime": res.runtime, "evaluation": {k: v for k, v in evaluation.items() if k != "rows"}, "match_rows": evaluation["rows"],
        })
        per_condition[req.condition].append((req.case_id, evaluation, res))
        runtimes.append({"case_id": req.case_id, "condition": req.condition, **res.runtime})
        case_results.append((req.case_id, req.condition, evaluation))

    ref_names = {r.reference_element_id: (r.patent_name or (r.excel_names[0] if r.excel_names else "")) for r in references}
    write_unresolved_csv(case_results, out / "unresolved_matches.csv", ref_names)
    metrics = {}
    for cond, items in sorted(per_condition.items()):
        tp = sum(e["matched"] for _, e, _ in items)
        npred = sum(e["predictions"] for _, e, _ in items)
        nref = sum(e["references"] for _, e, _ in items)
        p, r = (tp / npred if npred else 0.0), (tp / nref if nref else 0.0)
        metrics[cond] = {
            "cases": len(items),
            "micro_strict": {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0},
            "macro_strict_f1": round(sum(e["strict"]["f1"] for _, e, _ in items) / len(items), 4),
            "macro_optimistic_bound_f1": round(sum(e["optimistic_bound"]["f1"] for _, e, _ in items) / len(items), 4),
            "unresolved_predictions": sum(e["unresolved"] for _, e, _ in items),
            "parse_failures": sum(1 for _, _, res in items if res.parse_error),
            "references_verified": all(e["references_verified"] for _, e, _ in items),
        }
    write_json(out / "metrics.json", {
        "evaluation_status": "against_auto_generated_unverified_references" if not all(m["references_verified"] for m in metrics.values()) else "against_expert_verified_references",
        "warning": "Unresolved predictions are counted as false positives in strict scores; optimistic bounds are not results.",
        "metrics_by_condition": metrics,
    })
    write_json(out / "runtime.json", {"model_load_seconds": round(load_s, 2), "requests": runtimes})
    config["status"] = "completed"
    write_json(out / "config.json", config)
    return config | {"metrics": metrics}
