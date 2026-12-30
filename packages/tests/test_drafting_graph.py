"""Drafting graph slice on synthetic cases with the deterministic fake model (offline)."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
from langgraph.types import Command

from evaluation import validators as V
from evaluation.benchmarks.synthetic_cases import CASES
from evaluation.benchmarks.synthetic_responders import invalid_json_first, judge_response, make_responder
from evaluation.experiments.agent_experiment import synthetic_environment
from evaluation.judge import RUBRICS, LLMJudge
from evaluation.tracing import TraceRecorder
from graphs.drafting.config import DraftingConfig
from graphs.drafting.graph import build_drafting_graph, build_single_node_graph
from graphs.drafting.nodes import DraftingDeps
from graphs.drafting.sources import CaseInput, InMemoryCaseSource
from models.base import DataClassification, ModelSpec
from models.factory import build_chat_model
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex

SPEC = ModelSpec("fake", "fake/oracle-v1")
CASE = "synthetic:P9101"


def _deps(kind="oracle", responder=None, source=None, oracle=None):
    corpus, synthetic_source = synthetic_environment()
    llm = build_chat_model(SPEC, responder=responder or make_responder(kind))
    return DraftingDeps(llm, llm, KnowledgeBaseIndex(corpus), source or synthetic_source, oracle or {})


def _cfg(**kw):
    return DraftingConfig(extraction_model=SPEC, definition_model=SPEC, **kw)


def _auto(**kw):
    return _cfg(element_review_policy="auto_approve", definition_review_policy="auto_approve", **kw)


def test_interrupt_resume_with_local_trace(tmp_path):
    graph = build_drafting_graph(_cfg(), _deps())
    rec = TraceRecorder(tmp_path)
    rec.start_trace("t", case_id=CASE, data_classification="synthetic")
    conf = {"configurable": {"thread_id": "1"}, "callbacks": [rec.handler()]}
    r = graph.invoke({"case_id": CASE}, conf)
    assert "__interrupt__" in r and len(r["extracted_elements"]) == 4
    ids = [{"extracted_element_id": e["extracted_element_id"]} for e in r["extracted_elements"]]
    r = graph.invoke(Command(resume={"approved": ids[:3], "added": [{"name": "ek eleman"}], "reviewer": "test"}), conf)
    assert "__interrupt__" in r and len(r["approved_elements"]) == 4
    assert any(a["note"] == "added_by_reviewer" for a in r["approved_elements"])
    r = graph.invoke(Command(resume={"approved": [a["approved_element_id"] for a in r["approved_elements"]], "edits": {}, "reviewer": "test"}), conf)
    assert len(r["approved_definitions"]) == 4
    trace = rec.end_trace()
    assert trace.status == "ok"
    spans = rec.spans_for_trace(trace.trace_id)
    by_id = {s["span_id"]: s for s in spans}
    llm = [s for s in spans if s["kind"] == "llm"]
    assert llm and all(by_id[s["parent_span_id"]]["kind"] == "node" for s in llm)
    assert all(s["model_id"] == "fake/oracle-v1" and s["prompt_version"] and s["attempt"] == 1 and s["token_usage"].get("total_tokens") for s in llm)
    assert {s["node_name"] for s in spans if s["kind"] == "node"} >= {"document_intake", "suggest_elements", "contextual_rag", "element_definitions"}
    assert Counter(s["kind"] for s in spans)["validator"] > 0 and all(s["input_hash"] for s in llm)


def test_leakage_own_family_never_retrieved():
    r = build_drafting_graph(_auto(), _deps()).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    fams = {c["family_key"] for e in r["retrieval"]["by_element"].values() for c in e["candidates"]}
    assert "P9101" not in fams and fams
    assert not [v for v in r["validations"] if not v["passed"]]


def test_two_branches_are_separate_and_auto_policy_is_labelled():
    r = build_drafting_graph(_auto(), _deps()).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    assert r["general_definitions"] and r["case_specific_definitions"]
    assert all(v.get("knowledge_source") == "historical_patents" for v in r["general_definitions"].values() if v.get("prompt_version"))
    assert r["element_review"]["reviewer"] == "auto_policy:not_expert_reviewed"
    assert "single_branch_definitions" not in r


def test_single_branch_and_parametric_ablations_run():
    r = build_drafting_graph(_auto(architecture="single_branch"), _deps()).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    assert r["single_branch_definitions"] and not r["general_definitions"]
    r = build_drafting_graph(_auto(use_retrieval=False), _deps()).invoke({"case_id": CASE}, {"configurable": {"thread_id": "2"}})
    assert all(v["knowledge_source"] == "model_parametric_ablation" for v in r["general_definitions"].values())


def test_oracle_review_policy_uses_gold_names():
    oracle = {CASE: {"approved_elements": ["taşıyıcı plaka"], "source": "synthetic_gold"}}
    cfg = _cfg(element_review_policy="oracle", definition_review_policy="oracle")
    r = build_drafting_graph(cfg, _deps(oracle=oracle)).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    assert [a["name"] for a in r["approved_elements"]] == ["taşıyıcı plaka"]
    assert r["element_review"]["reviewer"] == "oracle:synthetic_gold"


def test_intake_rejects_final_patent_and_flags_pii():
    case = CASES[0]
    docs = [{"document_id": "fp", "role": "final_patent", "text": case.text, "images": []},
            {"document_id": "bbf", "role": case.role, "text": case.text + " İletişim: test.kisi@example.com", "images": []}]
    src = InMemoryCaseSource({"synthetic:X": CaseInput("synthetic:X", DataClassification.SYNTHETIC, "P9101", docs, case.title)})
    r = build_drafting_graph(_auto(), _deps(source=src)).invoke({"case_id": "synthetic:X"}, {"configurable": {"thread_id": "1"}})
    assert r["intake"]["rejected"][0]["role"] == "final_patent"
    assert r["intake"]["status"] == "blocked" and "extracted_elements" not in r


def test_invalid_json_is_retried_and_recorded():
    deps = _deps(responder=invalid_json_first(make_responder("oracle"), times=1))
    r = build_drafting_graph(_auto(), deps).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    attempts = r["extraction"]["attempts"]
    assert r["extraction"]["status"] == "ok" and len(attempts) == 2 and attempts[0]["status"] == "parse_error"


def test_noisy_model_errors_are_detected_by_validators():
    r = build_drafting_graph(_auto(), _deps("noisy")).invoke({"case_id": CASE}, {"configurable": {"thread_id": "1"}})
    failed = {v["name"] for v in r["validations"] if not v["passed"]}
    assert {"evidence_verbatim", "reference_numbers_explicit", "general_cites_only_retrieved_candidates", "general_no_specific_transfer"} <= failed


def test_single_node_graph_runs_alone():
    deps = _deps()
    state = {"case_id": CASE, "input_document": {"document_id": "d", "role": CASES[0].role, "text": CASES[0].text, "images": []},
             "data_classification": "synthetic"}
    r = build_single_node_graph("suggest_elements", _auto(), deps).invoke(state, {"configurable": {"thread_id": "1"}})
    assert len(r["extracted_elements"]) == 4


def test_validators_unit():
    cands = [{"definition_id": "a", "family_key": "P9201", "text": "x"}]
    assert all(v.passed for v in V.validate_retrieval(cands, "P9101", set(), 10))
    bad = V.validate_retrieval([{"definition_id": "a", "family_key": "P9101", "text": "x"}], "P9101", set(), 10)
    assert not all(v.passed for v in bad)
    res = V.validate_general_definition({"general_definition": "d", "source_definition_ids": ["zzz"], "no_suitable_candidate": False}, ["a"], "")
    assert not next(v for v in res if v.name == "general_cites_only_retrieved_candidates").passed


def test_judge_evidence_must_be_verbatim():
    llm = build_chat_model(ModelSpec("fake", "fake/judge"), responder=lambda m, meta: judge_response(m[-1].content))
    judge = LLMJudge(llm, "fake/judge", data_classification="synthetic")
    out = judge.evaluate(RUBRICS["definition_general.v1"], "ELEMENT: yay", "Yay, enerjiyi depolayan esnek bir elemandır.")
    assert out.parse_error is None and all(s["valid"] for s in out.scores.values())
    liar = build_chat_model(ModelSpec("fake", "fake/liar"), responder=lambda m, meta: '{"criteria": [{"criterion_id": "grounded_in_sources", "score": 2, "evidence": ["uydurma alıntı burada"]}]}')
    out = LLMJudge(liar, "fake/liar", data_classification="synthetic").evaluate(RUBRICS["definition_general.v1"], "m", "o")
    assert not any(s["valid"] for s in out.scores.values())
    assert out.to_dict()["label_type"] == "llm_judge_not_ground_truth"


def test_config_rejects_unknown_policy():
    with pytest.raises(ValueError):
        replace(_cfg(), element_review_policy="yolo")
