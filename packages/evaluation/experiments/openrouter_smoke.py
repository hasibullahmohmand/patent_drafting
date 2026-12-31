"""CLI: OpenRouter free-variant verification and structured-JSON smoke test (synthetic input only).

    python -m evaluation.experiments.openrouter_smoke                 # metadata only: catalog, key limits, free-variant checks
    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.openrouter_smoke --run

Steps:

1. Fetch the public model catalog (no credentials) and store a dated snapshot.
2. Read account limits for the configured key (the key and its masked label are never stored).
3. Verify the explicit ``:free`` variant of each candidate: listed, every price exactly zero, text
   input, structured-output parameters. Unusable variants are reported and skipped; the paid
   model is **never** used as a substitute.
4. With ``--run``: one call per usable free variant on an invented mechanical component text,
   traced locally (no LangSmith), JSON parsed and checked against the expected elements.

Outputs: ``data/experiments/model_smoke/openrouter_free_<timestamp>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agents.json_output import ParseError, parse_json_object
from evaluation.reports import write_excel_report, write_jsonl_rows
from evaluation.tracing import TraceRecorder
from evaluation.tracing.guard import ensure_no_hosted_tracing
from evaluation.tracing.records import classify_exception
from models.catalog import verify_free_variants
from models.env import REPO_ROOT
from models.openrouter import OpenRouterChatModel, fetch_catalog, fetch_key_status

PROMPT_VERSION = "smoke_structured_json.v1"
DATA_CLASSIFICATION = "synthetic"
# Invented example written for this test. It describes no real product, project or invention.
SYNTHETIC_TEXT = (
    "SENTETİK ÖRNEK. Buluş, bir test tezgâhı için döner tabla kilitleme mekanizmasıdır. Mekanizma; bir taban plakası (1), "
    "taban plakasına yataklanan bir döner tabla (2), döner tablanın çevresinde açılmış kilit yuvaları (3), kilit yuvalarına "
    "giren yaylı bir kilit pimi (4) ve kilit pimini geri çeken bir kam kolu (5) içermektedir. Kam kolu (5) döndürüldüğünde "
    "kilit pimi (4) kilit yuvasından (3) çıkar ve döner tabla (2) serbestçe döner."
)
EXPECTED = {"1": "taban plakası", "2": "döner tabla", "3": "kilit yuvaları", "4": "kilit pimi", "5": "kam kolu"}
SYSTEM = ("You extract the physical components of a mechanical invention from Turkish text. Return only a JSON object, no prose, "
          'with the form {"elements": [{"name": str, "reference": str, "function": str}]}. Use the component names exactly as '
          "written in the text (Turkish), the reference numeral shown in parentheses, and a short Turkish function description.")


def check_output(parsed: dict) -> dict:
    elements = parsed.get("elements")
    if not isinstance(elements, list):
        return {"schema_valid": False, "reason": "elements is not a list"}
    well_formed = [e for e in elements if isinstance(e, dict) and all(isinstance(e.get(k), str) and e.get(k).strip()
                                                                      for k in ("name", "reference", "function"))]
    refs = {e["reference"].strip("() ") for e in well_formed}
    low = SYNTHETIC_TEXT.lower()
    verbatim = [e["name"] for e in well_formed if e["name"].lower() in low]
    return {"schema_valid": len(well_formed) == len(elements) and bool(elements), "n_elements": len(elements),
            "expected_refs_found": sorted(refs & set(EXPECTED)), "unexpected_refs": sorted(refs - set(EXPECTED)),
            "reference_recall": round(len(refs & set(EXPECTED)) / len(EXPECTED), 3), "names_verbatim": len(verbatim)}


def run_one(variant: dict, recorder: TraceRecorder, max_tokens: int) -> dict:
    model = OpenRouterChatModel(model_id=variant["model_id"], temperature=0.0, max_tokens=max_tokens,
                                seed=42 if variant["supports_seed"] else None, json_mode=variant["supports_response_format"],
                                require_parameters=True, timeout_seconds=180)
    row = {"model_id_requested": variant["model_id"], "label": variant["label"], "prompt_version": PROMPT_VERSION,
           "data_classification": DATA_CLASSIFICATION, "sent_parameters": {"temperature": 0.0, "max_tokens": max_tokens,
                                                                           "seed": 42 if variant["supports_seed"] else None,
                                                                           "response_format": "json_object" if variant["supports_response_format"] else None,
                                                                           "allow_fallbacks": False, "require_parameters": True}}
    recorder.start_trace(f"smoke|{variant['model_id']}", data_classification=DATA_CLASSIFICATION, run_label=variant["model_id"])
    start = time.perf_counter()
    try:
        msg = model.invoke([SystemMessage(SYSTEM), HumanMessage(SYNTHETIC_TEXT)], data_classification=DATA_CLASSIFICATION,
                           config={"metadata": {"agent": "smoke", "prompt_version": PROMPT_VERSION}, "callbacks": [recorder.handler()],
                                   "run_name": "openrouter_smoke"})
    except Exception as exc:  # recorded with its class; no retry with another model
        row.update(status="error", error_class=classify_exception(exc).value, error=f"{type(exc).__name__}: {exc}"[:500],
                   latency_s=round(time.perf_counter() - start, 3))
        recorder.end_trace()
        return row
    meta, usage = msg.response_metadata or {}, msg.usage_metadata or {}
    raw = msg.content if isinstance(msg.content, str) else str(msg.content)
    row.update(status="ok", model_id_returned=meta.get("model_name"), provider=meta.get("provider"), generation_id=meta.get("generation_id"),
               finish_reason=meta.get("finish_reason"), latency_s=meta.get("latency_s"), input_tokens=usage.get("input_tokens"),
               output_tokens=usage.get("output_tokens"), reasoning_tokens=meta.get("reasoning_tokens"), cost_usd=meta.get("cost_usd"),
               raw_output=raw[:4000])
    try:
        parsed = parse_json_object(raw, ("elements",))
        row.update(json_valid=True, **check_output(parsed))
    except ParseError as exc:
        row.update(json_valid=False, schema_valid=False, parse_error=str(exc)[:300])
    trace = recorder.end_trace()
    row["trace_id"] = trace.trace_id
    return row


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.openrouter_smoke")
    p.add_argument("--run", action="store_true", help="send the synthetic smoke prompt to each usable free variant")
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "data" / "experiments" / "model_smoke")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--models", default=None, help="comma-separated :free IDs to run (default: every verified free variant)")
    p.add_argument("--pause-seconds", type=float, default=4.0, help="pause between calls (free-tier rate limits)")
    args = p.parse_args(argv)
    ensure_no_hosted_tracing()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.output_root / f"openrouter_free_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    catalog_raw = fetch_catalog()
    snapshot = REPO_ROOT / "data" / "experiments" / "model_catalog" / f"openrouter_models_{stamp}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(json.dumps(catalog_raw, ensure_ascii=False), encoding="utf-8")
    catalog = {m["id"]: m for m in catalog_raw["data"]}
    try:
        key_status = fetch_key_status()
    except Exception as exc:
        key_status = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    variants = verify_free_variants(catalog)
    (out / "key_status.json").write_text(json.dumps(key_status, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "free_variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    if args.run:
        recorder = TraceRecorder(out, experiment_id=f"openrouter_smoke:{stamp}")
        wanted = set(args.models.split(",")) if args.models else None
        usable = [v for v in variants if v["usable"] and (wanted is None or v["model_id"] in wanted)]
        for i, v in enumerate(usable):
            if i:
                time.sleep(args.pause_seconds)
            rows.append(run_one(v, recorder, args.max_tokens))
        rows += [{"model_id_requested": v["model_id"], "label": v["label"], "status": "skipped_not_verified_free", "reason": v["reason"]}
                 for v in variants if not v["usable"] and (wanted is None or v["model_id"] in wanted)]
        write_jsonl_rows(out / "smoke_results.jsonl", rows)
    summary = {"timestamp": stamp, "catalog_snapshot": str(snapshot), "catalog_models": len(catalog), "key_status": key_status,
               "free_variants": [{k: v.get(k) for k in ("model_id", "listed", "usable", "reason", "input_modalities", "supports_response_format",
                                                         "supports_structured_outputs", "supports_seed")} for v in variants],
               "inference_run": args.run, "data_classification": DATA_CLASSIFICATION, "prompt_version": PROMPT_VERSION,
               "results": [{k: r.get(k) for k in ("model_id_requested", "model_id_returned", "status", "error_class", "json_valid", "schema_valid",
                                                  "reference_recall", "input_tokens", "output_tokens", "reasoning_tokens", "latency_s", "cost_usd",
                                                  "finish_reason")} for r in rows]}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_excel_report(out / "smoke_report.xlsx", {"results": rows, "free_variants": variants, "key_status": [key_status]},
                       notes=["OpenRouter free-variant smoke test on an invented (synthetic) mechanical text.", "Connectivity check, not a model comparison."])
    print(json.dumps({"output_dir": str(out), **{k: summary[k] for k in ("key_status", "free_variants", "results")}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
