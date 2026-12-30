"""Controlled agent experiments on the drafting graph, with local traces only.

Four experiment types stay separate, and every arm of an experiment may differ from the others only
in the factor group its type declares (``validate_single_factor``):

* ``model_comparison``      — extraction/definition model specs
* ``prompt_ablation``       — prompt versions
* ``retrieval_ablation``    — retrieval method, query variant, k, number of candidates shown
* ``architecture_ablation`` — two-branch vs single-branch definitions, retrieval vs parametric

Modes (same node code in both):

* ``end_to_end``   — full graph, review nodes on ``auto_approve`` (recorded as not expert-reviewed);
* ``oracle_input`` — each evaluated agent runs alone in a single-node graph on gold inputs
  (extraction: intake output; retrieval: gold elements; definitions: gold elements plus a candidate
  list that is guaranteed to contain every gold-relevant definition, padded with the method's own
  retrieved non-relevant candidates). ``propagation`` rows compare the two.

Every model call, retrieval and validator is recorded as a span in ``spans.jsonl``; graph events
go to ``events.jsonl``. External (OpenRouter) arms are refused unless ``allow_external=True`` *and*
the adapter's own kill switch and data-classification checks pass. ``estimate_only`` replays the
whole experiment with a deterministic stand-in to measure prompt sizes and price them from the
catalog snapshot; no network call is made.
"""

from __future__ import annotations

import copy
import json
import platform
import re
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from agents.element_suggestions import CONDITIONS
from domain.identifiers import stable_id
from domain.normalization import turkish_lower
from evaluation import agent_eval as AE
from evaluation.benchmarks import synthetic_cases as SC
from evaluation.benchmarks.synthetic_responders import make_responder
from evaluation.judge import RUBRICS, LLMJudge
from evaluation.reports import write_excel_report, write_jsonl_rows
from evaluation.tracing import TraceRecorder
from evaluation.tracing.events import stream_with_events
from evaluation.tracing.guard import ensure_no_hosted_tracing
from graphs.drafting.config import DraftingConfig
from graphs.drafting.graph import build_drafting_graph, build_single_node_graph
from graphs.drafting.nodes import DraftingDeps, make_nodes
from graphs.drafting.sources import CaseInput, InMemoryCaseSource, held_out_for_family
from models.base import DataClassification, ModelSpec
from models.factory import build_chat_model
from models.fake import message_text
from rag.retrieval.corpus import family_key
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex
from rag.retrieval.specificity import specificity_flags

EXPERIMENT_TYPES = {
    "model_comparison": {"extraction_model", "definition_model"},
    "prompt_ablation": {"extraction_prompt_version", "general_prompt_version", "case_specific_prompt_version"},
    "retrieval_ablation": {"retrieval_method", "query_variant", "retrieval_k", "definition_candidates", "use_retrieval"},
    "architecture_ablation": {"architecture", "use_retrieval"},
}
ORACLE_NODES = ("suggest_elements", "contextual_rag", "element_definitions")
MODES = ("end_to_end", "oracle_input")
CHARS_PER_TOKEN_ESTIMATE = 3.0  # conservative for Turkish text with BPE tokenizers; estimate only
RESULT_LABEL = "synthetic_pilot_not_research_result"


@dataclass
class Arm:
    name: str
    config: DraftingConfig
    fake_responder: str | None = None  # "oracle" | "noisy" for provider "fake"


@dataclass
class AgentExperiment:
    experiment_type: str
    name: str
    arms: list[Arm]
    case_ids: list[str] = field(default_factory=lambda: [c.case_id for c in SC.CASES])
    modes: tuple[str, ...] = MODES
    oracle_nodes: tuple[str, ...] = ORACLE_NODES
    judge_model: ModelSpec | None = None
    judge_fake_responder: str | None = None
    dataset_id: str = SC.DATASET_ID
    notes: str = ""


class ExperimentDesignError(ValueError):
    pass


def _comparable(cfg: DraftingConfig) -> dict:
    d = cfg.to_dict()
    d.pop("run_id", None)
    return d


def validate_single_factor(exp: AgentExperiment) -> dict:
    """Arms may differ only in the factor group of the experiment type; returns the varied fields."""
    if exp.experiment_type not in EXPERIMENT_TYPES:
        raise ExperimentDesignError(f"unknown experiment type {exp.experiment_type!r}; use one of {sorted(EXPERIMENT_TYPES)}")
    if not exp.arms:
        raise ExperimentDesignError("an experiment needs at least one arm")
    if len({a.name for a in exp.arms}) != len(exp.arms):
        raise ExperimentDesignError("arm names must be unique")
    allowed = EXPERIMENT_TYPES[exp.experiment_type]
    base = _comparable(exp.arms[0].config)
    varied: dict[str, list] = {}
    for arm in exp.arms[1:]:
        other = _comparable(arm.config)
        for key in base:
            if base[key] != other[key]:
                if key not in allowed:
                    raise ExperimentDesignError(
                        f"arm {arm.name!r} differs from {exp.arms[0].name!r} in {key!r}, which is outside the "
                        f"{exp.experiment_type} factor group {sorted(allowed)}")
                varied.setdefault(key, [base[key]]).append(other[key])
    if len({a.fake_responder for a in exp.arms}) > 1 and exp.experiment_type != "model_comparison":
        raise ExperimentDesignError("fake responders differ between arms; that is a model difference")
    return varied


# ---------------------------------------------------------------------------- synthetic environment
def synthetic_environment() -> tuple[list, InMemoryCaseSource]:
    corpus = SC.synthetic_corpus()
    cases = {}
    for c in SC.CASES:
        fam = family_key(c.case_id.split(":")[1])
        cases[c.case_id] = CaseInput(c.case_id, DataClassification.SYNTHETIC, fam,
                                     [{"document_id": "doc_" + c.case_id, "role": c.role, "text": c.text, "images": []}],
                                     c.title, held_out_for_family(corpus, fam))
    return corpus, InMemoryCaseSource(cases)


def _counting(responder, sink: list):
    def respond(messages, metadata):
        out = responder(messages, metadata)
        sink.append({"prompt_version": metadata.get("prompt_version"), "agent": metadata.get("agent"),
                     "input_chars": sum(len(message_text(m)) for m in messages), "output_chars": len(out)})
        return out
    return respond


def _model(spec: ModelSpec, fake_responder: str | None, *, estimate_sink: list | None):
    if estimate_sink is not None:  # replay with a deterministic stand-in, never the network
        return build_chat_model(ModelSpec("fake", f"estimate-standin-for/{spec.model_id}"),
                                responder=_counting(make_responder("oracle"), estimate_sink))
    if spec.provider == "fake":
        return build_chat_model(spec, responder=make_responder(fake_responder or "oracle"))
    return build_chat_model(spec)


# ---------------------------------------------------------------------------- oracle inputs
_COUNTERPART = {"A": "C", "C": "A", "B": "D", "D": "B"}  # same modality, other document role


def condition_for_case(condition: str, role: str) -> str:
    """Keep the modality factor fixed while matching the case's document role (BBF vs research report)."""
    if CONDITIONS[condition]["role"] == role:
        return condition
    other = _COUNTERPART[condition]
    return other if CONDITIONS[other]["role"] == role else condition


def _evidence_sentence(text: str, name: str) -> str | None:
    low = turkish_lower(name)
    return next((s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if low in turkish_lower(s)), None)


def gold_approved(case: SC.SyntheticCase) -> list[dict]:
    """Gold elements with the first document sentence naming them as evidence (taken from the input itself)."""
    return [{"approved_element_id": stable_id("appr", [case.case_id, g.name]), "case_id": case.case_id, "name": g.name,
             "source_local_reference": g.reference, "derived_from": [], "approved_by": f"oracle:{SC.DATASET_ID}",
             "note": "gold_input", "evidence_quote": _evidence_sentence(case.text, g.name)} for g in case.elements]


def _corpus_candidate(e) -> dict:
    flags = specificity_flags(e.definition_text)
    return {"definition_id": e.definition_id, "element_name": e.element_name, "text": e.definition_text, "family_key": e.family_key,
            "score": None, "rank": None, "specificity_markers": list(flags["specificity_markers"]),
            "potentially_reusable_general": flags["potentially_reusable_general"]}


def oracle_retrieval(retrieved: dict, corpus_by_id: dict, n: int) -> dict:
    """Gold-relevant candidates first (grade desc), padded with the method's non-relevant results."""
    out = {}
    for eid, entry in retrieved.items():
        qrels = SC.qrels_for(entry["name"])
        relevant = sorted((d for d, g in qrels.items() if g >= 1 and d in corpus_by_id), key=lambda d: (-qrels[d], d))
        cands = [_corpus_candidate(corpus_by_id[d]) for d in relevant]
        cands += [dict(c) for c in entry["candidates"] if c["definition_id"] not in relevant][: max(0, n - len(cands))]
        for i, c in enumerate(cands, start=1):
            c["rank"] = i
        out[eid] = {**entry, "method": "oracle_relevant_first", "candidates": cands}
    return out


# ---------------------------------------------------------------------------- runner
def _invoke(graph, state, *, recorder: TraceRecorder, events_path: Path, trace_name: str, case_id: str, arm: str, mode: str, cls: str):
    recorder.start_trace(trace_name, case_id=case_id, data_classification=cls, run_label=f"{arm}|{mode}",
                         metadata={"arm": arm, "mode": mode})
    config = {"configurable": {"thread_id": trace_name}, "callbacks": [recorder.handler()]}
    error = None
    try:
        result = stream_with_events(graph, state, config, events_path, run_label=f"{arm}|{mode}|{case_id}")
    except Exception as exc:  # recorded, not hidden: the trace/span carries the classified error
        result, error = dict(state), f"{type(exc).__name__}: {exc}"
    trace = recorder.end_trace()
    return result, trace, error


def run_agent_experiment(exp: AgentExperiment, output_dir: Path, *, allow_external: bool = False, estimate_only: bool = False,
                         overwrite: bool = False) -> dict:
    ensure_no_hosted_tracing()
    varied = validate_single_factor(exp)
    external = sorted({s.model_id for a in exp.arms for s in (a.config.extraction_model, a.config.definition_model) if s.provider != "fake"}
                      | ({exp.judge_model.model_id} if exp.judge_model and exp.judge_model.provider != "fake" else set()))
    if external and not (allow_external or estimate_only):
        raise ExperimentDesignError(f"arms use external models {external}; pass allow_external=True (and set the adapter kill switch) "
                                    "or estimate_only=True")
    output_dir = Path(output_dir)
    if (output_dir / "config.json").exists() and not overwrite:
        raise FileExistsError(f"{output_dir} already holds an experiment; choose a new directory or pass overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("results.jsonl", "spans.jsonl", "traces.jsonl", "events.jsonl", "propagation.jsonl"):
        (output_dir / name).unlink(missing_ok=True)

    corpus, source = synthetic_environment()
    corpus_by_id = {e.definition_id: e for e in corpus}
    index = KnowledgeBaseIndex(corpus)
    started = time.time()
    config_record = {"experiment_type": exp.experiment_type, "name": exp.name, "dataset_id": exp.dataset_id, "varied_factors": varied,
                     "modes": list(exp.modes), "oracle_nodes": list(exp.oracle_nodes), "case_ids": exp.case_ids, "estimate_only": estimate_only,
                     "allow_external": allow_external, "external_models": external, "notes": exp.notes, "result_label": RESULT_LABEL,
                     "arms": [{"name": a.name, "fake_responder": a.fake_responder, "config": a.config.to_dict()} for a in exp.arms],
                     "judge_model": asdict(exp.judge_model) if exp.judge_model else None, "started": datetime.now().isoformat(timespec="seconds")}
    (output_dir / "config.json").write_text(json.dumps(config_record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    recorder = TraceRecorder(output_dir, experiment_id=f"{exp.experiment_type}:{exp.name}")
    events_path = output_dir / "events.jsonl"
    rows, propagation, estimates = [], [], {}
    for arm in exp.arms:
        sink: list | None = [] if estimate_only else None
        arm_cfg = replace(arm.config, run_id=f"{exp.name}:{arm.name}", element_review_policy="auto_approve", definition_review_policy="auto_approve")
        ext_llm = _model(arm_cfg.extraction_model, arm.fake_responder, estimate_sink=sink)
        def_llm = ext_llm if arm_cfg.definition_model == arm_cfg.extraction_model else _model(arm_cfg.definition_model, arm.fake_responder, estimate_sink=sink)
        deps = DraftingDeps(ext_llm, def_llm, index, source)
        judge = None
        if exp.judge_model is not None:
            jllm = _model(exp.judge_model, exp.judge_fake_responder, estimate_sink=sink)
            judge = LLMJudge(jllm, exp.judge_model.model_id, data_classification=DataClassification.SYNTHETIC.value)
        for case_id in exp.case_ids:
            case = SC.case_by_id(case_id)
            cfg = replace(arm_cfg, condition=condition_for_case(arm_cfg.condition, case.role))
            per_mode = {}
            if "end_to_end" in exp.modes:
                graph = build_drafting_graph(cfg, deps)
                state, trace, error = _invoke(graph, {"case_id": case_id}, recorder=recorder, events_path=events_path,
                                              trace_name=f"{arm.name}|e2e|{case_id}", case_id=case_id, arm=arm.name, mode="end_to_end", cls="synthetic")
                metrics = {"extraction": AE.score_extraction(case, state), "retrieval": AE.score_retrieval(case, state, cfg.retrieval_k),
                           "definitions": AE.score_definitions(case, state), "validators": AE.validator_summary(state)}
                if judge:
                    metrics["judge"] = _judge_definitions(judge, state, recorder, case_id, arm.name)
                per_mode["end_to_end"] = metrics
                rows.append(_row(exp, arm, case_id, "end_to_end", None, trace, error, metrics, state))
            if "oracle_input" in exp.modes:
                nodes = make_nodes(cfg, deps)
                base_state = {"case_id": case_id, "validations": [], "errors": []}
                base_state.update(nodes["document_intake"](base_state))
                gold = gold_approved(case)
                oracle_metrics = {}
                if (base_state.get("intake") or {}).get("status") != "ok":
                    rows.append({"experiment_type": exp.experiment_type, "experiment": exp.name, "arm": arm.name, "case_id": case_id,
                                 "mode": "oracle_input", "node": None, "skipped": f"intake_status={base_state.get('intake', {}).get('status')}",
                                 "trace_id": None, "trace_status": "skipped", "latency_ms": None, "total_tokens": 0, "cost_usd": None,
                                 "runner_error": None, "metrics": {}, "state_errors": base_state.get("errors", []), "failed_validators": [],
                                 "outputs": {}, "result_label": RESULT_LABEL})
                for node in (exp.oracle_nodes if (base_state.get("intake") or {}).get("status") == "ok" else ()):
                    st = copy.deepcopy(base_state)
                    st["validations"], st["errors"] = [], []
                    if node in ("contextual_rag", "element_definitions"):
                        st["approved_elements"] = copy.deepcopy(gold)
                    if node == "element_definitions":
                        if cfg.use_retrieval:
                            retrieved = nodes["contextual_rag"](copy.deepcopy(st)).get("retrieval", {}).get("by_element", {})
                            st["retrieval"] = {"status": "ok", "by_element": oracle_retrieval(retrieved, corpus_by_id, cfg.definition_candidates)}
                        else:
                            st["retrieval"] = {"status": "disabled_by_configuration"}
                    graph = build_single_node_graph(node, cfg, deps)
                    state, trace, error = _invoke(graph, st, recorder=recorder, events_path=events_path,
                                                  trace_name=f"{arm.name}|oracle:{node}|{case_id}", case_id=case_id, arm=arm.name,
                                                  mode=f"oracle_input:{node}", cls="synthetic")
                    if node == "suggest_elements":
                        m = {"extraction": AE.score_extraction(case, state)}
                    elif node == "contextual_rag":
                        m = {"retrieval": AE.score_retrieval(case, state, cfg.retrieval_k)}
                    else:
                        m = {"definitions": AE.score_definitions(case, state)}
                    m["validators"] = AE.validator_summary(state, node)
                    oracle_metrics[node] = m
                    rows.append(_row(exp, arm, case_id, "oracle_input", node, trace, error, m, state))
                per_mode["oracle_input"] = oracle_metrics
            if len(per_mode) == 2:
                propagation.append(_propagation(exp, arm, case_id, per_mode["end_to_end"], per_mode["oracle_input"], cfg.retrieval_k))
        if sink is not None:
            estimates[arm.name] = _estimate(arm, sink, exp.judge_model)

    write_jsonl_rows(output_dir / "results.jsonl", rows)
    write_jsonl_rows(output_dir / "propagation.jsonl", propagation)
    summary = summarise(rows, propagation, exp)
    summary["runtime"] = {"wall_seconds": round(time.time() - started, 2), "python": platform.python_version(), "platform": platform.platform()}
    if estimate_only:
        summary["cost_estimate"] = estimates
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _excel(output_dir, rows, propagation, summary, recorder)
    return summary


def _judge_definitions(judge: LLMJudge, state: dict, recorder: TraceRecorder, case_id: str, arm: str) -> list[dict]:
    """Judge scores are diagnostics produced by a model, never ground truth."""
    results = []
    text = state.get("input_document", {}).get("text", "")
    retrieval = (state.get("retrieval") or {}).get("by_element", {})
    recorder.start_trace(f"{arm}|judge|{case_id}", case_id=case_id, data_classification="synthetic", run_label=f"{arm}|judge")
    cfg = {"callbacks": [recorder.handler()]}
    for a in state.get("approved_elements", []):
        eid = a["approved_element_id"]
        g = ((state.get("general_definitions") or {}).get(eid) or {}).get("result") or {}
        c = ((state.get("case_specific_definitions") or {}).get(eid) or {}).get("result") or {}
        cands = "\n".join(f"[{x['definition_id']}] {x['text']}" for x in retrieval.get(eid, {}).get("candidates", [])[:5])
        if g.get("general_definition"):
            r = judge.evaluate(RUBRICS["definition_general.v1"], f"ELEMENT: {a['name']}\nCANDIDATES:\n{cands}", g["general_definition"], config=cfg)
            results.append({"element": a["name"], "branch": "general", **r.to_dict()})
        if c.get("case_specific_description"):
            r = judge.evaluate(RUBRICS["definition_case_specific.v1"], f"ELEMENT: {a['name']}\nINVENTION TEXT:\n{text[:4000]}",
                               c["case_specific_description"], config=cfg)
            results.append({"element": a["name"], "branch": "case_specific", **r.to_dict()})
    recorder.end_trace()
    return results


def _row(exp, arm, case_id, mode, node, trace, error, metrics, state) -> dict:
    return {"experiment_type": exp.experiment_type, "experiment": exp.name, "arm": arm.name, "case_id": case_id, "mode": mode, "node": node,
            "condition_effective": (state.get("extraction") or {}).get("condition"), "trace_id": trace.trace_id, "trace_status": trace.status, "latency_ms": trace.latency_ms, "total_tokens": trace.total_tokens,
            "cost_usd": trace.total_cost_usd, "runner_error": error, "metrics": metrics,
            "state_errors": state.get("errors", []), "failed_validators": [v for v in state.get("validations", []) if not v["passed"]],
            "outputs": {k: state.get(k) for k in ("extracted_elements", "research_features", "excluded_prior_art", "general_definitions",
                                                  "case_specific_definitions", "single_branch_definitions", "approved_definitions") if state.get(k)},
            "result_label": RESULT_LABEL}


def _delta(oracle, e2e):
    return round(oracle - e2e, 4) if isinstance(oracle, (int, float)) and isinstance(e2e, (int, float)) else None


def _propagation(exp, arm, case_id, e2e: dict, oracle: dict, k: int) -> dict:
    row = {"experiment": exp.name, "arm": arm.name, "case_id": case_id}
    if "contextual_rag" in oracle:
        for key in (f"recall@{k}", f"ndcg@{k}"):
            row[f"retrieval_{key}_e2e"] = e2e["retrieval"].get(key)
            row[f"retrieval_{key}_oracle"] = oracle["contextual_rag"]["retrieval"].get(key)
            row[f"retrieval_{key}_delta"] = _delta(row[f"retrieval_{key}_oracle"], row[f"retrieval_{key}_e2e"])
    if "element_definitions" in oracle:
        for key in ("general_no_match_accuracy", "general_cited_relevant_precision", "general_concept_coverage_proxy", "case_fact_coverage_proxy"):
            row[f"definitions_{key}_e2e"] = e2e["definitions"].get(key)
            row[f"definitions_{key}_oracle"] = oracle["element_definitions"]["definitions"].get(key)
            row[f"definitions_{key}_delta"] = _delta(row[f"definitions_{key}_oracle"], row[f"definitions_{key}_e2e"])
    row["interpretation"] = "delta = oracle_input - end_to_end; a positive delta estimates error propagated from upstream nodes"
    return row


def _flatten(prefix: str, d: dict, out: dict) -> None:
    for k, v in d.items():
        if isinstance(v, dict):
            _flatten(f"{prefix}{k}.", v, out)
        elif v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)):
            out[f"{prefix}{k}"] = v


def summarise(rows: list[dict], propagation: list[dict], exp: AgentExperiment) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        flat: dict = {}
        _flatten("", r["metrics"], flat)
        flat.update({"latency_ms": r["latency_ms"], "total_tokens": r["total_tokens"], "runner_error": 1 if r["runner_error"] else 0})
        groups.setdefault((r["arm"], r["mode"], r["node"] or "all"), []).append(flat)
    table = []
    for (arm, mode, node), flats in groups.items():
        agg = {"arm": arm, "mode": mode, "node": node, "cases": len(flats)}
        for k in sorted({k for f in flats for k in f}):
            vals = [f[k] for f in flats if isinstance(f.get(k), (int, float))]
            agg[k] = round(sum(vals) / len(vals), 4) if vals else None
        table.append(agg)
    return {"experiment_type": exp.experiment_type, "experiment": exp.name, "dataset_id": exp.dataset_id, "result_label": RESULT_LABEL,
            "by_arm_mode_node": table, "propagation_rows": len(propagation),
            "caveat": "Synthetic pilot: verifies the pipeline and metrics. Not evidence about model quality on real patents."}


def _estimate(arm: Arm, sink: list, judge_model: ModelSpec | None) -> dict:
    from models.catalog import CANDIDATES_BY_ID, estimate_cost_usd

    out = {"calls": len(sink), "input_chars": sum(s["input_chars"] for s in sink),
           "method": f"replayed prompts with a deterministic stand-in; tokens = chars / {CHARS_PER_TOKEN_ESTIMATE}; "
                     "typical output = stand-in output x 2; worst case output = max_tokens per call"}
    per_model = {}
    for s in sink:
        if s.get("agent") == "judge":
            spec = judge_model
        elif s.get("agent") == "suggest_elements":
            spec = arm.config.extraction_model
        else:
            spec = arm.config.definition_model
        if spec is None or spec.provider == "fake":
            continue
        m = per_model.setdefault(spec.model_id, {"calls": 0, "input_tokens": 0, "typical_output_tokens": 0, "max_output_tokens": 0})
        m["calls"] += 1
        m["input_tokens"] += int(s["input_chars"] / CHARS_PER_TOKEN_ESTIMATE)
        m["typical_output_tokens"] += int(2 * s["output_chars"] / CHARS_PER_TOKEN_ESTIMATE)
        m["max_output_tokens"] += spec.max_tokens
    for model_id, m in per_model.items():
        if model_id in CANDIDATES_BY_ID:
            m["usd_typical"] = round(estimate_cost_usd(model_id, m["input_tokens"], m["typical_output_tokens"]), 5)
            m["usd_worst_case"] = round(estimate_cost_usd(model_id, m["input_tokens"], m["max_output_tokens"]), 5)
        else:
            m["usd_typical"] = m["usd_worst_case"] = None
    out["per_model"] = per_model
    return out


def _excel(output_dir: Path, rows, propagation, summary, recorder: TraceRecorder) -> None:
    spans = []
    if (output_dir / "spans.jsonl").exists():
        spans = [json.loads(line) for line in (output_dir / "spans.jsonl").read_text(encoding="utf-8").splitlines()]
    traces = [t.to_dict() for t in recorder.finished_traces]
    per_case = []
    for r in rows:
        flat = {"arm": r["arm"], "case_id": r["case_id"], "mode": r["mode"], "node": r["node"], "trace_status": r["trace_status"],
                "runner_error": r["runner_error"]}
        _flatten("", r["metrics"], flat)
        per_case.append(flat)
    failures = [{"arm": r["arm"], "case_id": r["case_id"], "mode": r["mode"], "node": v["node"], "check": v["name"], "severity": v.get("severity"),
                 "message": v.get("message"), "details": v.get("details")} for r in rows for v in r["failed_validators"]]
    judge = [{"arm": r["arm"], "case_id": r["case_id"], **j} for r in rows for j in r["metrics"].get("judge", [])]
    errors = [{"arm": r["arm"], "case_id": r["case_id"], "mode": r["mode"], **e} for r in rows for e in r["state_errors"]]
    errors += [{"arm": r["arm"], "case_id": r["case_id"], "mode": r["mode"], "error_class": "runner_error", "message": r["runner_error"]}
               for r in rows if r["runner_error"]]
    errors += [{"span": s["name"], "kind": s["kind"], "node": s.get("node_name"), "error_class": s.get("error_class"), "message": s.get("error_message")}
               for s in spans if s.get("status") == "error"]
    write_excel_report(output_dir / "evaluation_report.xlsx", {
        "summary": summary["by_arm_mode_node"], "per_case_metrics": per_case, "propagation": propagation, "validator_failures": failures,
        "judge_scores": judge, "errors": errors, "traces": traces,
        "spans": [{k: s.get(k) for k in ("trace_id", "span_id", "parent_span_id", "kind", "name", "node_name", "model_id", "prompt_version",
                                         "attempt", "status", "error_class", "latency_ms", "token_usage", "input_hash", "output_preview")} for s in spans],
    }, notes=[f"Experiment: {summary['experiment_type']} / {summary['experiment']}", f"Dataset: {summary['dataset_id']}",
              f"Label: {RESULT_LABEL}", summary["caveat"],
              "Judge scores are model outputs (llm_judge_not_ground_truth). Auto-approved reviews are not expert reviews.",
              "Coverage metrics marked _proxy use keyword stems and are approximate."])
