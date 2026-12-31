"""Run the end-to-end drafting workflow on synthetic cases and save a step-by-step view.

    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m graphs.drafting.run_e2e --cases synthetic:P9101 \
        --model nvidia/nemotron-3-ultra-550b-a55b:free

* Only ``synthetic`` cases are accepted here (external API). The model must be listed in the live
  OpenRouter catalog with zero pricing; nothing is substituted (no paid fallback, no router IDs).
* Retrieval: BGE-M3 dense + BM25 + exact name (``R5_context_fusion``) over the synthetic knowledge
  base, with the case's own family excluded. ``--lexical-only`` uses ``R5_lexical_fusion`` instead.
* Output: ``data/demo/<stamp>/`` with ``workflow_<case>.json`` (every step), ``draft_<case>.txt``,
  ``report.html`` (local static page), ``config.json`` and local traces (``spans.jsonl``, ``events.jsonl``).
  No judge runs here; evaluation of saved outputs is a separate step.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evaluation.experiments.agent_experiment import synthetic_environment
from evaluation.tracing import TraceRecorder
from evaluation.tracing.events import stream_with_events
from evaluation.tracing.guard import ensure_no_hosted_tracing
from graphs.drafting.e2e import E2EConfig, E2EDeps, build_e2e_graph
from graphs.drafting.e2e_report import write_report
from models.cache import ResponseCache
from models.env import REPO_ROOT
from models.openrouter import OpenRouterChatModel, fetch_catalog
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex

OUT_ROOT = REPO_ROOT / "data" / "demo"


def _is_zero(v) -> bool:
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


def verify_free_model(model_id: str, catalog: dict | None = None) -> dict:
    if model_id.startswith(("openrouter/", "~")) or not model_id.endswith(":free"):
        raise SystemExit(f"{model_id}: only explicit ':free' model IDs are allowed (no routers or aliases)")
    entries = {m["id"]: m for m in (catalog or fetch_catalog())["data"]}
    m = entries.get(model_id)
    if m is None:
        raise SystemExit(f"{model_id} is not listed in the OpenRouter catalog")
    nonzero = {k: v for k, v in (m.get("pricing") or {}).items() if not _is_zero(v)}
    if nonzero:
        raise SystemExit(f"{model_id} is not free: {nonzero}")
    params = m.get("supported_parameters") or []
    return {"model_id": model_id, "pricing": m.get("pricing"), "response_format": "response_format" in params, "seed": "seed" in params,
            "reasoning": "reasoning" in params, "max_completion_tokens": (m.get("top_provider") or {}).get("max_completion_tokens"),
            "context_length": m.get("context_length")}


def build_index(corpus, lexical_only: bool) -> tuple[KnowledgeBaseIndex, dict]:
    if lexical_only:
        return KnowledgeBaseIndex(corpus), {"dense": None}
    from rag.retrieval.dense_cache import build_dense_search

    search, meta = build_dense_search(corpus)
    return KnowledgeBaseIndex(corpus, dense_search=search), {"dense": {k: v for k, v in meta.items() if k != "encoder"}, "_encoder": meta["encoder"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="synthetic:P9101")
    ap.add_argument("--model", default="nvidia/nemotron-3-ultra-550b-a55b:free")
    ap.add_argument("--reasoning-effort", default="low", help="default for all agents: low|medium|high|off|none (none = not sent)")
    ap.add_argument("--reasoning-by-agent", default="element_extraction=off,definition_alternatives=off",
                    help="per-agent overrides, e.g. critic=low,claims_generation=low ('' for none)")
    ap.add_argument("--lexical-only", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args(argv)
    ensure_no_hosted_tracing()

    corpus, source = synthetic_environment()
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    for c in cases:
        if source.load(c).data_classification.value != "synthetic":
            raise SystemExit(f"{c}: only synthetic cases may be sent to an external model")
    info = verify_free_model(args.model)
    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    if effort and not info["reasoning"]:
        print(f"note: {args.model} does not list 'reasoning'; running without reasoning effort", flush=True)
        effort = None
    llm = OpenRouterChatModel(model_id=args.model, temperature=0.0, seed=42 if info["seed"] else None, json_mode=info["response_format"],
                              reasoning_effort=effort, require_parameters=True, timeout_seconds=args.timeout)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"e2e_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    index, retrieval_meta = build_index(corpus, args.lexical_only)
    encoder = retrieval_meta.pop("_encoder", None)
    retrieval_meta["index_seconds"] = round(time.perf_counter() - t0, 2)
    overrides = dict(p.split("=", 1) for p in args.reasoning_by_agent.split(",") if "=" in p) if effort else {}
    cfg = E2EConfig(model_id=args.model, reasoning_effort=effort, reasoning_by_agent=overrides,
                    retrieval_method="R5_lexical_fusion" if args.lexical_only else "R5_context_fusion")
    deps = E2EDeps(llm=llm, kb_index=index, case_source=source, cache=ResponseCache(enabled=not args.no_cache))
    graph = build_e2e_graph(cfg, deps)
    (out / "config.json").write_text(json.dumps({"e2e_config": cfg.to_dict(), "model": info, "cases": cases, "data_classification": "synthetic",
                                                 "retrieval": retrieval_meta, "corpus": "synthetic_pilot_v1 knowledge base",
                                                 "judge": None, "note": "production workflow; no evaluation scores"},
                                                ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    recorder = TraceRecorder(out, experiment_id=f"e2e_demo:{stamp}")
    results = []
    for case_id in cases:
        recorder.start_trace(f"e2e|{case_id}", case_id=case_id, data_classification="synthetic", run_label=args.model)
        conf = {"configurable": {"thread_id": f"e2e|{case_id}"}, "callbacks": [recorder.handler()]}
        start = time.perf_counter()
        try:
            state = stream_with_events(graph, {"case_id": case_id}, conf, out / "events.jsonl", run_label=case_id)
            status = "completed" if state.get("final") else "stopped"
            error = None
        except Exception as exc:
            state, status, error = dict(graph.get_state(conf).values), "failed", f"{type(exc).__name__}: {exc}"[:1500]
        trace = recorder.end_trace()
        wall = round(time.perf_counter() - start, 2)
        view = {"case_id": case_id, "status": status, "error": error, "wall_seconds": wall, "trace_id": trace.trace_id,
                "model_id": args.model, "state": state}
        name = case_id.replace(":", "_")
        (out / f"workflow_{name}.json").write_text(json.dumps(view, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if state.get("final"):
            (out / f"draft_{name}.txt").write_text(state["final"]["document_text"], encoding="utf-8")
        calls = state.get("calls") or []
        print(f"[{status}] {case_id} wall={wall}s calls={len(calls)} out_tokens={sum(c.get('output_tokens') or 0 for c in calls)} "
              f"cache_hits={sum(bool(c.get('cache_hit')) for c in calls)} error={error}", flush=True)
        results.append(view)
    if encoder is not None:
        retrieval_meta["encoder_loads"] = encoder.loads
    write_report(out, results, json.loads((out / "config.json").read_text(encoding="utf-8")))
    print(f"output_dir {out}", flush=True)
    return 0 if all(r["status"] == "completed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
