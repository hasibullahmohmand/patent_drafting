"""CLI: real OpenRouter free-model smoke tests and controlled model comparison for invention analysis.

    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.model_comparison --mode smoke \
        --models nvidia/nemotron-3-ultra-550b-a55b:free,z-ai/glm-5.3:free --cases synthetic:P9101 --reps 1
    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.model_comparison --mode compare \
        --models A,B,C --cases all --reps 3 --judge-model J

Every call runs inside a small LangGraph graph (``invention_analysis`` -> ``validate`` -> ``judge``)
with the local trace handler (LangChain callbacks) and the LangGraph event stream; nothing goes to
LangSmith. Inputs are the invented cases of ``synthetic_pilot_v1`` only, identical for every model.

Models must be listed in the live catalog with every price exactly zero; anything else is refused
(no paid fallback). Rate-limited calls are retried on the **same** model with back-off and are
reported separately from quality failures and infrastructure failures.
"""

from __future__ import annotations

import argparse
import json
import operator
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agents import invention_analysis as IA
from agents.json_output import ParseError, parse_json_object
from evaluation.benchmarks import synthetic_cases as SC
from evaluation.invention_analysis_eval import consistency, score
from evaluation.judge import RUBRICS, LLMJudge
from evaluation.reports import write_excel_report, write_jsonl_rows
from evaluation.tracing import TraceRecorder
from evaluation.tracing.events import stream_with_events
from evaluation.tracing.guard import ensure_no_hosted_tracing
from evaluation.tracing.records import ErrorClass, classify_exception
from models.env import REPO_ROOT
from models.openrouter import OpenRouterChatModel, fetch_catalog

DATA_CLASSIFICATION = "synthetic"
STATUS = ("success", "quality_failure", "rate_limited", "infrastructure_failure", "policy_blocked", "model_mismatch")
RESULT_LABEL = "real_model_output_on_synthetic_cases"


class RunState(TypedDict, total=False):
    case_id: str
    call: dict
    parsed: dict
    metrics: dict
    judge: dict
    validations: Annotated[list, operator.add]


# ---------------------------------------------------------------------------- model verification
def verify_free(model_ids: list[str]) -> dict[str, dict]:
    catalog = {m["id"]: m for m in fetch_catalog()["data"]}
    out = {}
    for mid in model_ids:
        m = catalog.get(mid)
        if m is None:
            out[mid] = {"verified_free": False, "reason": "not listed in catalog"}
            continue
        prices = m.get("pricing") or {}
        nonzero = {k: v for k, v in prices.items() if _f(v) != 0.0}
        params = m.get("supported_parameters") or []
        out[mid] = {"verified_free": not nonzero and not mid.startswith("~") and not mid.startswith("openrouter/"),
                    "reason": f"non-zero pricing {nonzero}" if nonzero else "ok", "pricing": prices,
                    "response_format": "response_format" in params, "seed": "seed" in params,
                    "context_length": m.get("context_length"), "max_completion_tokens": (m.get("top_provider") or {}).get("max_completion_tokens"),
                    "input_modalities": (m.get("architecture") or {}).get("input_modalities")}
    return out


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build_model(mid: str, info: dict, max_tokens: int) -> OpenRouterChatModel:
    cap = info.get("max_completion_tokens") or max_tokens
    return OpenRouterChatModel(model_id=mid, temperature=0.0, max_tokens=min(max_tokens, cap), seed=42 if info["seed"] else None,
                               json_mode=info["response_format"], require_parameters=True, timeout_seconds=420)


def status_of(exc: BaseException) -> str:
    cls = classify_exception(exc)
    return {ErrorClass.RATE_LIMITED: "rate_limited", ErrorClass.POLICY_BLOCKED: "policy_blocked",
            ErrorClass.MODEL_MISMATCH: "model_mismatch"}.get(cls, "infrastructure_failure")


# ---------------------------------------------------------------------------- graph
def make_graph(model: OpenRouterChatModel, judge: LLMJudge | None, retries: tuple[int, ...]):
    def invention_analysis(state: dict, config: RunnableConfig = None) -> dict:
        case = SC.case_by_id(state["case_id"])
        system, user = IA.build_messages(case.text, case.role)
        attempts = []
        for attempt, wait in enumerate((0, *retries), start=1):
            if wait:
                time.sleep(wait)
            start = time.perf_counter()
            try:
                msg = model.invoke([SystemMessage(system), HumanMessage(user)], data_classification=DATA_CLASSIFICATION,
                                   config={"metadata": {"agent": "invention_analysis", "prompt_version": IA.PROMPT_VERSION, "attempt": attempt},
                                           "run_name": "invention_analysis.llm", "callbacks": (config or {}).get("callbacks")})
            except Exception as exc:
                attempts.append({"attempt": attempt, "status": status_of(exc), "error": f"{type(exc).__name__}: {exc}"[:600],
                                 "latency_s": round(time.perf_counter() - start, 3)})
                if attempts[-1]["status"] != "rate_limited":
                    break
                continue
            meta, usage = msg.response_metadata or {}, msg.usage_metadata or {}
            raw = msg.content if isinstance(msg.content, str) else str(msg.content)
            call = {"status": "ok", "attempts": attempts + [{"attempt": attempt, "status": "ok"}], "model_id_returned": meta.get("model_name"),
                    "provider": meta.get("provider"), "generation_id": meta.get("generation_id"), "finish_reason": meta.get("finish_reason"),
                    "latency_s": meta.get("latency_s"), "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                    "reasoning_tokens": meta.get("reasoning_tokens"), "cost_usd": meta.get("cost_usd"), "raw_output": raw}
            return {"call": call}
        return {"call": {"status": attempts[-1]["status"], "attempts": attempts, "error": attempts[-1]["error"], "latency_s": attempts[-1]["latency_s"]}}

    def validate(state: dict, config: RunnableConfig = None) -> dict:
        call = state["call"]
        if call["status"] != "ok":
            return {}
        case = SC.case_by_id(state["case_id"])
        try:
            parsed = parse_json_object(call["raw_output"], IA.REQUIRED_KEYS)
        except ParseError as exc:
            reason = "truncated_output" if call.get("finish_reason") == "length" else str(exc)
            _emit("json_valid", False, reason, config)
            return {"metrics": {"json_valid": False, "parse_error": reason, "structurally_valid": False}}
        m = score(case, parsed)
        m["json_valid"] = True
        checks = {"json_valid": (True, ""), "structurally_valid": (m["structurally_valid"], "; ".join(m["structural_issues"][:3])),
                  "no_prior_art_leak": (not m["prior_art_leaks"], str(m["prior_art_leaks"])),
                  "no_unsupported_elements": (not m["unsupported_elements"], str(m["unsupported_elements"])),
                  "evidence_verbatim": ((m["evidence_verbatim_rate"] or 0) == 1.0, f"rate={m['evidence_verbatim_rate']}"),
                  "definitions_without_violations": (not m["definition_violations"], str(m["definition_violations"][:2]))}
        rows = []
        for name, (ok, msg) in checks.items():
            _emit(name, ok, msg, config)
            rows.append({"node": "validate", "name": name, "passed": bool(ok), "message": msg[:300]})
        return {"parsed": parsed, "metrics": m, "validations": rows}

    def judge_node(state: dict, config: RunnableConfig = None) -> dict:
        if judge is None or not (state.get("metrics") or {}).get("json_valid"):
            return {}
        case = SC.case_by_id(state["case_id"])
        compact = json.dumps({k: state["parsed"].get(k) for k in ("physical_elements", "functional_elements", "technical_features",
                                                                  "technical_relationships", "excluded_prior_art_elements")},
                             ensure_ascii=False, indent=1)[:12000]
        for wait in (0, *retries):
            if wait:
                time.sleep(wait)
            try:
                r = judge.evaluate(RUBRICS["invention_analysis.v1"], case.text, compact, config=config)
                return {"judge": {"status": "ok", **r.to_dict()}}
            except Exception as exc:
                st = status_of(exc)
                if st != "rate_limited":
                    return {"judge": {"status": st, "error": f"{type(exc).__name__}: {exc}"[:400]}}
        return {"judge": {"status": "rate_limited"}}

    g = StateGraph(RunState)
    g.add_node("invention_analysis", invention_analysis)
    g.add_node("validate", validate)
    g.add_node("judge", judge_node)
    g.add_edge(START, "invention_analysis")
    g.add_edge("invention_analysis", "validate")
    g.add_edge("validate", "judge")
    g.add_edge("judge", END)
    return g.compile(checkpointer=InMemorySaver())  # stream_with_events reads the final state from the checkpointer


def _emit(name, passed, message, config):
    try:
        dispatch_custom_event("validator_result", {"name": name, "passed": bool(passed), "message": str(message)[:300]}, config=config)
    except RuntimeError:
        pass


def final_status(state: dict) -> str:
    call = state.get("call") or {}
    if call.get("status") != "ok":
        return call.get("status", "infrastructure_failure")
    m = state.get("metrics") or {}
    return "success" if m.get("json_valid") and m.get("structurally_valid") else "quality_failure"


# ---------------------------------------------------------------------------- aggregation, reports, plots
NUMERIC = ("element_precision", "element_recall", "element_f1", "hallucination_count", "evidence_verbatim_rate", "reference_accuracy",
           "terminology_exact_rate", "terminology_token_f1", "feature_correctness_proxy", "relationship_validity", "definition_faithfulness_proxy",
           "three_definitions_rate", "n_physical", "n_functional", "n_features")


def aggregate(rows: list[dict], models: list[str]) -> list[dict]:
    out = []
    for mid in models:
        rs = [r for r in rows if r["model_id"] == mid]
        ok = [r for r in rs if r["metrics"].get("json_valid")]
        agg = {"model_id": mid, "runs": len(rs), **{f"status_{s}": sum(1 for r in rs if r["status"] == s) for s in STATUS},
               "json_valid_rate": round(len(ok) / len(rs), 4) if rs else None,
               "structurally_valid_rate": round(sum(1 for r in rs if r["metrics"].get("structurally_valid")) / len(rs), 4) if rs else None}
        for k in NUMERIC:
            vals = [r["metrics"][k] for r in ok if isinstance(r["metrics"].get(k), (int, float))]
            agg[k] = round(statistics.mean(vals), 4) if vals else None
        lat = [r["latency_s"] for r in rs if r["status"] in ("success", "quality_failure") and r.get("latency_s") is not None]
        agg["latency_mean_s"] = round(statistics.mean(lat), 2) if lat else None
        agg["latency_median_s"] = round(statistics.median(lat), 2) if lat else None
        for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
            agg[f"{k}_mean"] = round(statistics.mean(vals), 1) if vals else None
        costs = [r["cost_usd"] for r in rs if isinstance(r.get("cost_usd"), (int, float))]
        agg["actual_cost_usd_total"] = round(sum(costs), 6) if costs else None
        js = [r["judge"] for r in rs if (r.get("judge") or {}).get("status") == "ok"]
        for c in RUBRICS["invention_analysis.v1"].criteria:
            vals = [j["scores"][c.criterion_id]["score"] for j in js if j["scores"].get(c.criterion_id, {}).get("valid")]
            agg[f"judge_{c.criterion_id}"] = round(statistics.mean(vals), 3) if vals else None
        agg["judge_valid_evaluations"] = len(js)
        out.append(agg)
    return out


def consistency_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = {}
    for r in rows:
        if r["metrics"].get("json_valid"):
            groups.setdefault((r["model_id"], r["case_id"]), []).append(r["metrics"])
    return [{"model_id": m, "case_id": c, **consistency(runs)} for (m, c), runs in sorted(groups.items()) if len(runs) > 1]


def plots(out: Path, summary: list[dict], rows: list[dict]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "plots").mkdir(exist_ok=True)
    labels = [s["model_id"].split("/")[-1].replace(":free", "") for s in summary]
    paths = []

    def bar(metrics, title, fname, ylim=(0, 1.05)):
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(metrics) * len(labels) / 2), 4))
        w = 0.8 / len(labels)
        for i, s in enumerate(summary):
            ax.bar([j + i * w for j in range(len(metrics))], [s.get(m) or 0 for m in metrics], w, label=labels[i])
        ax.set_xticks([j + w * (len(labels) - 1) / 2 for j in range(len(metrics))])
        ax.set_xticklabels([m.replace("judge_", "") for m in metrics], rotation=20, ha="right")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "plots" / fname, dpi=130)
        plt.close(fig)
        paths.append(str(out / "plots" / fname))

    bar(["element_precision", "element_recall", "element_f1", "terminology_exact_rate", "feature_correctness_proxy",
         "definition_faithfulness_proxy", "evidence_verbatim_rate", "json_valid_rate"], "Deterministic metrics (synthetic cases)", "quality_metrics.png")
    bar([f"judge_{c.criterion_id}" for c in RUBRICS["invention_analysis.v1"].criteria], "Provisional LLM-judge scores (0-2)", "judge_scores.png", (0, 2.1))
    bar(["latency_mean_s"], "Mean latency (s)", "latency.png", None)
    bar(["input_tokens_mean", "output_tokens_mean", "reasoning_tokens_mean"], "Mean tokens per call", "tokens.png", None)
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = [0] * len(summary)
    for s_name in STATUS:
        vals = [s[f"status_{s_name}"] for s in summary]
        if any(vals):
            ax.bar(labels, vals, bottom=bottom, label=s_name)
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_title("Run status")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out / "plots" / "status.png", dpi=130)
    plt.close(fig)
    paths.append(str(out / "plots" / "status.png"))
    return paths


# ---------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.model_comparison")
    p.add_argument("--mode", choices=("smoke", "compare"))
    p.add_argument("--models", help="comma-separated exact model IDs (must be verified free)")
    p.add_argument("--rescore", type=Path, default=None, help="recompute metrics of an existing run directory (no API calls)")
    p.add_argument("--cases", default="synthetic:P9101", help="comma-separated synthetic case IDs or 'all'")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--pause-seconds", type=float, default=4.0)
    p.add_argument("--retry-waits", default="30,75", help="seconds to wait before same-model retries after a rate limit")
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "data" / "experiments" / "model_comparison")
    args = p.parse_args(argv)
    ensure_no_hosted_tracing()
    if args.rescore:
        rescore(args.rescore)
        return 0
    if not (args.mode and args.models):
        p.error("--mode and --models are required unless --rescore is given")
    models = [m for m in args.models.split(",") if m]
    cases = [c.case_id for c in SC.CASES] if args.cases == "all" else args.cases.split(",")
    retries = tuple(int(x) for x in args.retry_waits.split(",") if x)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.output_root / f"{args.mode}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    verified = verify_free(models + ([args.judge_model] if args.judge_model else []))
    refused = {m: v["reason"] for m, v in verified.items() if not v["verified_free"]}
    config = {"mode": args.mode, "models": models, "cases": cases, "reps": args.reps, "judge_model": args.judge_model, "max_tokens": args.max_tokens,
              "temperature": 0.0, "seed": 42, "prompt_version": IA.PROMPT_VERSION, "judge_prompt": "judge.v1 / invention_analysis.v1",
              "data_classification": DATA_CLASSIFICATION, "dataset": SC.DATASET_ID, "retry_waits": retries, "verification": verified,
              "refused_not_free": refused, "provider_policy": {"allow_fallbacks": False, "require_parameters": True}, "started": stamp,
              "result_label": RESULT_LABEL}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.judge_model in refused:
        raise SystemExit(f"judge model refused: {refused[args.judge_model]}")
    judge = None
    if args.judge_model:
        if args.judge_model in models:
            raise SystemExit("the judge must be independent of the compared models")
        jm = build_model(args.judge_model, verified[args.judge_model], 6000)
        judge = LLMJudge(jm, args.judge_model, data_classification=DATA_CLASSIFICATION)

    recorder = TraceRecorder(out, experiment_id=f"model_comparison:{args.mode}:{stamp}")
    rows, first = [], True
    for rep in range(1, args.reps + 1):
        for case_id in cases:
            for mid in models:
                if mid in refused:
                    rows.append({"model_id": mid, "case_id": case_id, "rep": rep, "status": "policy_blocked", "error": f"not verified free: {refused[mid]}",
                                 "metrics": {}, "judge": None})
                    continue
                if not first:
                    time.sleep(args.pause_seconds)
                first = False
                graph = make_graph(build_model(mid, verified[mid], args.max_tokens), judge, retries)
                recorder.start_trace(f"{mid}|{case_id}|rep{rep}", case_id=case_id, data_classification=DATA_CLASSIFICATION, run_label=mid)
                cfg = {"configurable": {"thread_id": f"{mid}|{case_id}|{rep}"}, "callbacks": [recorder.handler()]}
                try:
                    state = stream_with_events(graph, {"case_id": case_id}, cfg, out / "events.jsonl", run_label=f"{mid}|{case_id}|rep{rep}")
                except Exception as exc:  # graph-level failure: recorded, run continues
                    state = {"call": {"status": "infrastructure_failure", "error": f"{type(exc).__name__}: {exc}"[:600]}}
                trace = recorder.end_trace()
                call = state.get("call") or {}
                row = {"model_id": mid, "case_id": case_id, "rep": rep, "status": final_status(state), "trace_id": trace.trace_id,
                       **{k: call.get(k) for k in ("model_id_returned", "provider", "generation_id", "finish_reason", "latency_s", "input_tokens",
                                                   "output_tokens", "reasoning_tokens", "cost_usd", "error")},
                       "attempts": call.get("attempts"), "metrics": state.get("metrics") or {}, "judge": state.get("judge"),
                       "validations": state.get("validations", [])}
                rows.append(row)
                resp_dir = out / "responses" / mid.replace("/", "__").replace(":", "_")
                resp_dir.mkdir(parents=True, exist_ok=True)
                (resp_dir / f"{case_id.replace(':', '_')}_rep{rep}.json").write_text(json.dumps(
                    {"model_id": mid, "case_id": case_id, "rep": rep, "status": row["status"], "raw_output": call.get("raw_output"),
                     "parsed": state.get("parsed"), "judge": state.get("judge")}, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[{row['status']}] {mid} {case_id} rep{rep} f1={row['metrics'].get('element_f1')} "
                      f"lat={row.get('latency_s')} tok={row.get('input_tokens')}/{row.get('output_tokens')}", flush=True)

    finalize(out, rows, models, config, [t.to_dict() for t in recorder.finished_traces])
    return 0


def rescore(out: Path) -> None:
    """Recompute deterministic metrics from saved responses (no API calls), e.g. after a scorer fix."""
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        f = out / "responses" / r["model_id"].replace("/", "__").replace(":", "_") / f"{r['case_id'].replace(':', '_')}_rep{r['rep']}.json"
        saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if saved.get("parsed"):
            m = score(SC.case_by_id(r["case_id"]), saved["parsed"])
            m["json_valid"] = True
            r["metrics"] = m
            r["status"] = "success" if m["structurally_valid"] else "quality_failure"
    config["rescored"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "traces.jsonl").exists() else []
    finalize(out, rows, config["models"], config, traces)


def finalize(out: Path, rows: list[dict], models: list[str], config: dict, traces: list[dict]) -> None:
    write_jsonl_rows(out / "results.jsonl", rows)
    summary = aggregate(rows, models)
    cons = consistency_rows(rows)
    for s in summary:
        cs = [c for c in cons if c["model_id"] == s["model_id"]]
        for k in ("gold_set_jaccard", "element_name_jaccard", "element_f1_std"):
            vals = [c[k] for c in cs if c[k] is not None]
            s[f"consistency_{k}"] = round(statistics.mean(vals), 4) if vals else None
    plot_paths = plots(out, summary, rows)
    metrics = {"config": {k: config.get(k) for k in ("mode", "models", "cases", "reps", "judge_model", "prompt_version", "rescored")}, "by_model": summary,
               "consistency": cons, "plots": plot_paths, "result_label": RESULT_LABEL,
               "caveats": ["Synthetic invented cases (4 short Turkish texts); not real patents.",
                           "Judge scores come from one free LLM and are provisional, not ground truth.",
                           "Deterministic metrics ending in _proxy are lexical approximations."]}
    (out / "metrics_by_model.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    per_run = [{"model_id": r["model_id"], "case_id": r["case_id"], "rep": r["rep"], "status": r["status"], "latency_s": r.get("latency_s"),
                "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"), "reasoning_tokens": r.get("reasoning_tokens"),
                "cost_usd": r.get("cost_usd"), "finish_reason": r.get("finish_reason"), "model_id_returned": r.get("model_id_returned"),
                "provider": r.get("provider"), "error": r.get("error"), "attempts": len(r.get("attempts") or []),
                **{k: r["metrics"].get(k) for k in ("json_valid", "structurally_valid", *NUMERIC)},
                "missed_gold": r["metrics"].get("missed_gold"), "prior_art_leaks": r["metrics"].get("prior_art_leaks"),
                "unsupported_elements": r["metrics"].get("unsupported_elements"), "structural_issues": r["metrics"].get("structural_issues")} for r in rows]
    judge_rows = [{"model_id": r["model_id"], "case_id": r["case_id"], "rep": r["rep"], "judge_status": (r.get("judge") or {}).get("status"),
                   **{f"{cid}": (v or {}).get("score") for cid, v in ((r.get("judge") or {}).get("scores") or {}).items()},
                   **{f"{cid}_valid": (v or {}).get("valid") for cid, v in ((r.get("judge") or {}).get("scores") or {}).items()},
                   "label": (r.get("judge") or {}).get("label_type")} for r in rows if r.get("judge")]
    errors = [{"model_id": r["model_id"], "case_id": r["case_id"], "rep": r["rep"], "status": r["status"], "error": r.get("error"),
               "attempts": r.get("attempts"), "parse_error": r["metrics"].get("parse_error"), "structural_issues": r["metrics"].get("structural_issues")}
              for r in rows if r["status"] != "success"]
    spans = [json.loads(line) for line in (out / "spans.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "spans.jsonl").exists() else []
    write_excel_report(out / "model_comparison.xlsx", {
        "summary_by_model": summary, "per_run": per_run, "consistency": cons, "judge_provisional": judge_rows, "errors_and_failures": errors,
        "verification": [{"model_id": k, **{kk: (json.dumps(vv) if isinstance(vv, (dict, list)) else vv) for kk, vv in v.items()}} for k, v in config["verification"].items()],
        "traces": traces,
        "spans": [{k: s.get(k) for k in ("trace_id", "span_id", "parent_span_id", "kind", "name", "node_name", "model_id", "prompt_version", "attempt",
                                         "status", "error_class", "latency_ms", "token_usage", "cost_usd")} for s in spans],
    }, notes=[f"Real OpenRouter outputs on invented synthetic cases ({SC.DATASET_ID}); mode={config['mode']}; {config['started']}"
              + (f"; rescored {config['rescored']}" if config.get("rescored") else "") + ".",
              "Statuses: success | quality_failure (invalid JSON/schema) | rate_limited | infrastructure_failure | policy_blocked | model_mismatch.",
              "Judge columns are provisional LLM scores (llm_judge_not_ground_truth).", "Metrics with _proxy are lexical approximations."])
    print(json.dumps({"output_dir": str(out), "summary": summary}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
