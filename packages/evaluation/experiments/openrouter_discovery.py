"""CLI: OpenRouter model discovery for the priority families (metadata only, no inference).

    python -m evaluation.experiments.openrouter_discovery

Writes ``data/experiments/model_discovery/discovery_<timestamp>/`` with the raw catalog snapshot, a
family table (exact IDs, modalities, context, structured-output support, pricing, free flag),
provider endpoint availability for every free candidate, and account limits. Routers
(``openrouter/*``) and floating aliases (``~...``) are listed as excluded, never as candidates.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime

from evaluation.reports import write_excel_report
from models.env import REPO_ROOT
from models.openrouter import fetch_catalog, fetch_credit_status, fetch_endpoints, fetch_key_status

FAMILIES = {
    "nvidia_nemotron": lambda i: i.startswith("nvidia/") and "nemotron" in i,
    "deepseek": lambda i: i.startswith("deepseek/"),
    "anthropic_claude": lambda i: i.startswith("anthropic/"),
    "openai_gpt": lambda i: i.startswith("openai/"),
    "google_gemini": lambda i: i.startswith("google/gemini"),
    "qwen": lambda i: i.startswith("qwen/"),
}
NON_TEXT_OUTPUT_HINT = ("lyria",)


def _price(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def describe(m: dict) -> dict:
    p, arch, params = m.get("pricing") or {}, m.get("architecture") or {}, m.get("supported_parameters") or []
    prices = {k: _price(v) for k, v in p.items()}
    mid = m["id"]
    excluded = ("router" if mid.split("/")[0] == "openrouter" else "floating_alias" if mid.startswith("~") or "-latest" in mid else None)
    return {"model_id": mid, "name": m.get("name"), "created": m.get("created"), "context_length": m.get("context_length"),
            "input_modalities": arch.get("input_modalities"), "output_modalities": arch.get("output_modalities"),
            "usd_per_m_input": None if prices.get("prompt") is None else round(prices["prompt"] * 1e6, 4),
            "usd_per_m_output": None if prices.get("completion") is None else round(prices["completion"] * 1e6, 4),
            "is_free": bool(prices) and all(v == 0 for v in prices.values()),
            "response_format": "response_format" in params, "structured_outputs": "structured_outputs" in params,
            "seed": "seed" in params, "reasoning": "reasoning" in params, "tools": "tools" in params,
            "max_completion_tokens": (m.get("top_provider") or {}).get("max_completion_tokens"), "excluded_reason": excluded}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPO_ROOT / "data" / "experiments" / "model_discovery" / f"discovery_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    raw = fetch_catalog()
    (out / "catalog_snapshot.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    rows = [describe(m) for m in raw["data"]]
    family_rows = [{"family": f, **r} for f, pred in FAMILIES.items() for r in rows if pred(r["model_id"])]
    free = [r for r in rows if r["is_free"]]
    candidates = [r for r in free if not r["excluded_reason"] and "text" in (r["input_modalities"] or []) and "text" in (r["output_modalities"] or [])
                  and not any(h in r["model_id"] for h in NON_TEXT_OUTPUT_HINT)]
    availability = []
    for r in candidates:
        try:
            eps = fetch_endpoints(r["model_id"])
            availability.append({"model_id": r["model_id"], "endpoints": len(eps), "providers": [e["provider_name"] for e in eps],
                                 "served_model_ids": [e["model_id"] for e in eps], "status": [e["status"] for e in eps],
                                 "uptime_last_30m": [e["uptime_last_30m"] for e in eps], "uptime_last_1d": [e["uptime_last_1d"] for e in eps],
                                 "max_completion_tokens": [e["max_completion_tokens"] for e in eps]})
        except Exception as exc:
            availability.append({"model_id": r["model_id"], "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    key_status, credits = fetch_key_status(), fetch_credit_status()
    summary = {"timestamp": stamp, "catalog_models": len(rows),
               "families": {f: {"models": sum(1 for r in family_rows if r["family"] == f),
                                "free_ids": [r["model_id"] for r in family_rows if r["family"] == f and r["is_free"]]} for f in FAMILIES},
               "free_text_candidates": [r["model_id"] for r in candidates],
               "excluded_free_ids": {r["model_id"]: r["excluded_reason"] or "non-text output" for r in free if r not in candidates},
               "key_status": key_status, "credit_status": credits, "availability": availability}
    (out / "discovery_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_excel_report(out / "model_discovery.xlsx", {"priority_families": family_rows, "free_candidates": candidates,
                                                     "free_availability": availability, "all_free": free, "account": [{**key_status, **credits}]},
                       notes=[f"OpenRouter catalog snapshot {stamp} (public catalog + authenticated endpoint/limit metadata).", "No inference was run."])
    print(json.dumps({"output_dir": str(out), **{k: summary[k] for k in ("catalog_models", "families", "free_text_candidates", "excluded_free_ids",
                                                                       "credit_status")}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
