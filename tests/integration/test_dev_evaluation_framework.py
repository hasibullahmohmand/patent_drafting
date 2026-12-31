"""Unit and acceptance tests for Dev Evaluation Framework (Phases 1–10)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from openpyxl import load_workbook
from pydantic import BaseModel

from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.evaluation.ablation import (
    QUERY_VARIATIONS,
    build_ablation_query_text,
    run_synthetic_corpus_ablation,
)
from packages.evaluation.datasets import (
    assert_no_gold_leakage,
    build_synthetic_open_retrieval_corpus,
    get_development_dataset,
    get_holdout_dataset,
)
from packages.evaluation.edd_engine import (
    aggregate_node_metrics,
    classify_error_propagation,
    compare_before_after,
    estimate_experiment_api_calls,
)
from packages.evaluation.evaluators import (
    LLMJudgeService,
    evaluate_extraction_deterministic,
    evaluate_extraction_reference_based,
    run_judge_calibration,
)
from packages.evaluation.excel_report import (
    REQUIRED_WORKSHEETS,
    generate_experiment_excel_report,
)
from packages.evaluation.tracing import (
    LocalTraceCallbackHandler,
    LocalTraceCollector,
    is_evaluation_enabled,
    is_tracing_enabled,
)
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    SecurityPolicyError,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.models.errors import ModelError
from packages.models.llm_gateway import (
    LLMGateway,
    LLMProviderRegistry,
    LLMRequest,
    MockLLMProvider,
    OpenRouterLLMProvider,
    fetch_openrouter_key_quota,
    fetch_openrouter_models,
)


class _DummyOut(BaseModel):
    ok: bool


# ---------------------------------------------------------------------------
# Phase 1 & 10: Production Isolation
# ---------------------------------------------------------------------------


def test_eval_and_tracing_disabled_by_default_in_production(monkeypatch) -> None:
    monkeypatch.delenv("PATENT_EVAL_ENABLED", raising=False)
    monkeypatch.delenv("PATENT_TRACING_ENABLED", raising=False)
    assert is_evaluation_enabled() is False
    assert is_tracing_enabled() is False


# ---------------------------------------------------------------------------
# Phase 2: OpenRouter Provider, Catalog, Quota, Governance, Error Handling
# ---------------------------------------------------------------------------


def test_openrouter_blocks_paid_and_router_models_by_default() -> None:
    with pytest.raises(ModelError, match="Paid OpenRouter model"):
        OpenRouterLLMProvider(model_id="openai/gpt-4o", api_key="sk-or-test")

    with pytest.raises(ModelError, match="restricted to smoke tests"):
        OpenRouterLLMProvider(model_id="openrouter/free", api_key="sk-or-test")

    # Smoke test opt-in works
    p_smoke = OpenRouterLLMProvider(
        model_id="openrouter/free",
        api_key="sk-or-test",
        allow_router_model=True,
    )
    assert p_smoke.spec.model_id == "openrouter/free"


def test_openrouter_catalog_quota_budgets_errors_and_governance() -> None:
    # 1. Mock catalog filtering
    def _catalog_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "z-ai/glm-5.3:free",
                            "name": "GLM 5.3 Free",
                            "context_length": 1048576,
                            "pricing": {"prompt": "0", "completion": "0"},
                            "supported_parameters": ["structured_outputs", "response_format"],
                            "architecture": {"input_modalities": ["text"]},
                        },
                        {
                            "id": "paid/model",
                            "name": "Paid Model",
                            "context_length": 128000,
                            "pricing": {"prompt": "0.001", "completion": "0.002"},
                            "supported_parameters": ["structured_outputs"],
                            "architecture": {"input_modalities": ["text"]},
                        },
                    ]
                },
            )
        if req.url.path.endswith("/key"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "label": "dev-free-key",
                        "limit": 0.0,
                        "limit_remaining": 0.0,
                        "usage": 0.0,
                        "is_free_tier": True,
                        "rate_limit": {"requests": 20, "interval": "10s"},
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_catalog_handler)
    free_models = fetch_openrouter_models(
        only_free=True, require_structured_outputs=True, transport=transport
    )
    assert len(free_models) == 1
    assert free_models[0].model_id == "z-ai/glm-5.3:free"

    quota = fetch_openrouter_key_quota(api_key="sk-or-dummy", transport=transport)
    assert quota.is_free_tier is True
    assert quota.rate_limit_requests == 20

    # 2. HTTP 429, 402, 400 structured output, malformed JSON, budget exhaustion
    status_seq = [429, 402, 400, 200, 200]
    call_idx = {"i": 0}

    def _chat_handler(req: httpx.Request) -> httpx.Response:
        i = call_idx["i"]
        call_idx["i"] += 1
        code = status_seq[i]
        if code == 400:
            return httpx.Response(400, text="response_format structured_outputs unsupported")
        if code == 200 and i == 3:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "{not-valid-json"}}]},
            )
        if code == 200:
            return httpx.Response(
                200,
                json={
                    "model": "z-ai/glm-5.3:free",
                    "provider": "Z.ai-Direct",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        return httpx.Response(code, text="error")

    provider = OpenRouterLLMProvider(
        model_id="z-ai/glm-5.3:free",
        api_key="sk-or-secret-key-1234567890",
        request_budget=5,
        token_budget=100,
        transport=httpx.MockTransport(_chat_handler),
    )
    req = LLMRequest(
        prompt_version="v1",
        system_prompt="sys",
        user_prompt="usr",
        output_schema_name="DummyOut",
    )

    with pytest.raises(ModelError, match="429"):
        provider.generate_json(req, timeout_seconds=5.0)
    with pytest.raises(ModelError, match="402"):
        provider.generate_json(req, timeout_seconds=5.0)
    with pytest.raises(ModelError, match="rejected structured output"):
        provider.generate_json(req, timeout_seconds=5.0)
    with pytest.raises(ModelError, match="malformed JSON"):
        provider.generate_json(req, timeout_seconds=5.0)

    resp = provider.generate_json(req, timeout_seconds=5.0)
    assert resp.actual_provider == "Z.ai-Direct"
    assert resp.usage.total_tokens == 15

    # 6th call exceeds request_budget=5
    with pytest.raises(ModelError, match="request budget exhausted"):
        provider.generate_json(req, timeout_seconds=5.0)

    # 3. Governance MUST block RESTRICTED data from OpenRouter!
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    reg.register("openrouter", provider)
    gw = LLMGateway(reg, gov)
    with pytest.raises(SecurityPolicyError):
        gw.invoke_structured(
            provider_key="openrouter",
            request=req,
            response_model=_DummyOut,
            actor_id="dev",
            project_key="PRJ-SECRET",
            classification=DataClassification.RESTRICTED,
            explicit_external_authorization=True,
        )


# ---------------------------------------------------------------------------
# Phase 3: Local Trace & Span Hierarchy, Deduplication, Secret Sanitization
# ---------------------------------------------------------------------------


def test_local_trace_hierarchy_dedup_parallel_and_sanitization(tmp_path: Path) -> None:
    collector = LocalTraceCollector(
        experiment_id="exp-trace-test",
        case_id="CASE-DEV-01",
        repetition=1,
        storage_dir=tmp_path,
        enabled=True,
    )

    with collector.span(
        workflow_node="technical_extraction",
        operation="technical_extraction",
        input_payload={"doc": "abc"},
    ) as parent_h:
        with collector.span(
            workflow_node="element_extraction",
            operation="element_extraction",
            input_payload={"step": 1},
            attempt_number=2,
        ) as child_h:
            child_h["output_payload"] = {"count": 4}
        parent_h["output_payload"] = {"done": True}

    # Exception sanitization must redact secrets
    with pytest.raises(RuntimeError):
        with collector.span(workflow_node="critic", operation="critic"):
            raise RuntimeError("Failed with api_key=sk-supersecretvalue1234567890")

    # Parallel spans stay isolated
    def _worker(idx: int) -> None:
        with collector.span(workflow_node=f"parallel_{idx}", operation="bm25_retrieval"):
            pass

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Callback deduplication
    cb = LocalTraceCallbackHandler(collector)
    rid = uuid4()
    cb.on_chain_start({"name": "advance_stage"}, {"a": 1}, run_id=rid)
    cb.on_chain_start({"name": "advance_stage"}, {"a": 1}, run_id=rid)  # duplicate!
    cb.on_chain_end(
        {"current_stage": "expert_technical_review", "waiting_for_expert": True}, run_id=rid
    )
    cb.on_chain_end(
        {"current_stage": "expert_technical_review", "waiting_for_expert": True}, run_id=rid
    )

    summary = collector.finalize(status="ok")
    spans = collector.spans
    assert summary.span_count == len(spans)

    # Verify parent-child hierarchy
    child_sp = next(s for s in spans if s.operation == "element_extraction")
    parent_sp = next(s for s in spans if s.operation == "technical_extraction")
    assert child_sp.parent_span_id == parent_sp.span_id
    assert child_sp.attempt_number == 2

    # Verify secret redaction
    err_sp = next(s for s in spans if s.operation == "critic")
    assert err_sp.status == "error"
    assert "sk-supersecret" not in (err_sp.sanitized_error_message or "")
    assert "[REDACTED]" in (err_sp.sanitized_error_message or "")

    # Verify callback deduplication (only 1 interrupted LangGraph span)
    lg_spans = [s for s in spans if s.operation.startswith("langgraph:")]
    assert len(lg_spans) == 1
    assert lg_spans[0].status == "interrupted"

    # Verify JSONL files written
    assert (tmp_path / "spans.jsonl").exists()
    assert (tmp_path / "traces.jsonl").exists()


# ---------------------------------------------------------------------------
# Phase 4, 5, 6, 7, 8, 9: Dataset, Evaluators, Judge, Propagation, Ablation, Excel
# ---------------------------------------------------------------------------


def test_datasets_evaluators_judge_propagation_ablation_and_excel(tmp_path: Path) -> None:
    dev = get_development_dataset()
    holdout = get_holdout_dataset()
    assert len(dev) == 4
    assert len(holdout) == 2
    assert {c.case_id for c in dev}.isdisjoint({c.case_id for c in holdout})
    for c in (*dev, *holdout):
        assert c.reference_label_status == "synthetic_dev_reference_not_expert_approved"
        assert len(c.document_hash) == 64

    with pytest.raises(ValueError, match="Gold reference leakage"):
        assert_no_gold_leakage("Please match expected_elements from gold", dev[0])

    # Judge governance & calibration
    gov = GovernanceService()
    reg = LLMProviderRegistry()

    class _CalMock(MockLLMProvider):
        def generate_json(self, request, *, timeout_seconds: float):
            data = json.loads(request.user_prompt)
            s = json.dumps(data["actual_output"], ensure_ascii=False).lower()
            bad = "lazer" in s or "9999" in s or "açmaz" in s
            self.register_response(
                request.output_schema_name,
                {
                    "score": 0.1 if bad else 0.95,
                    "verdict": "fail" if bad else "pass",
                    "rationale": "Calibration check",
                    "error_types": ["hallucination"] if bad else [],
                    "affected_fields": [],
                    "evidence_references": [],
                },
            )
            return super().generate_json(request, timeout_seconds=timeout_seconds)

    reg.register("judge", _CalMock())
    judge = LLMJudgeService(gateway=LLMGateway(reg, gov), judge_provider_key="judge")
    cal = run_judge_calibration(judge_service=judge)
    assert cal["calibration_accuracy"] == 1.0

    # Error propagation separates root cause from propagated upstream error
    prop = classify_error_propagation(
        case_id="CASE-DEV-01",
        trace_id="tr-1",
        ordered_nodes=("technical_extraction", "claim_assembly", "specification_generation"),
        e2e_results={
            "technical_extraction": ("sp-1", "fail", ("semantic_extraction_error",)),
            "claim_assembly": ("sp-2", "fail", ()),
            "specification_generation": ("sp-3", "fail", ("schema_error",)),
        },
        isolated_results={
            "technical_extraction": "fail",
            "claim_assembly": "pass",
            "specification_generation": "fail",
        },
    )
    by_node = {r.workflow_node: r for r in prop}
    assert by_node["technical_extraction"].error_class == "root_cause_error"
    assert by_node["claim_assembly"].error_class == "propagated_upstream_error"
    assert by_node["specification_generation"].error_class == "independent_downstream_error"
    assert "claim_assembly" in by_node["technical_extraction"].downstream_impacted_nodes

    # Quota estimation & before/after comparison
    est = estimate_experiment_api_calls(case_count=4, generator_model_count=2, repetitions=3)
    assert est.nominal_calls == 4 * 2 * 3 * 4
    m_before = aggregate_node_metrics(
        workflow_node="technical_extraction",
        model_id="m1",
        verdicts=["fail", "fail", "pass", "uncertain", "blocked"],
        latencies_ms=[10.0, 20.0, 30.0, 40.0, 50.0],
        tokens=[100, 100, 100, 100, 0],
        costs_usd=[0.0] * 5,
        scores_by_repetition=[0.2, 0.3, 0.9],
        propagation_records=list(prop),
    )
    assert m_before.evaluated_count == 4
    assert m_before.skipped_or_blocked_count == 1
    assert m_before.uncertain_count == 1
    assert m_before.pass_rate_fraction == "1/4"

    m_after = aggregate_node_metrics(
        workflow_node="technical_extraction",
        model_id="m1",
        verdicts=["pass", "pass", "pass"],
        latencies_ms=[10.0, 12.0, 15.0],
        tokens=[100, 100, 100],
        costs_usd=[0.0] * 3,
        scores_by_repetition=[0.95, 0.96, 0.94],
        propagation_records=[],
    )
    ba = compare_before_after(before_metrics=(m_before,), after_metrics=(m_after,))
    assert ba[0]["delta_pass_rate"] == 0.75

    # RAG Ablation
    corpus = build_synthetic_open_retrieval_corpus()
    ev = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="s1", original_location="s1:p1"),
        excerpt="Sıcaklık sensörü (20) yakıt sıcaklığını ölçer.",
    )
    el = UniversalElement(
        element_id="el-1",
        canonical_name="Sıcaklık Sensörü",
        category="sensor",
        reference_numbers=("20",),
        technical_function="yakıt sıcaklığını ölçer",
        status=EpistemicStatus.VERIFIED,
        basis=KnowledgeBasis.CASE_SPECIFIC,
        expert_decision=ExpertDecisionStatus.APPROVED,
        freshness=FreshnessStatus.CURRENT,
        evidence=(ev,),
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-ABL",
        title="Termal Kontrol",
        version_number=1,
        approved_by="expert",
        elements=(el,),
        propositions=(),
    )
    q_texts = {
        v: build_ablation_query_text(element=el, snapshot=snap, variation=v)
        for v in QUERY_VARIATIONS
    }
    assert len(q_texts) == 7
    abl = run_synthetic_corpus_ablation(
        experiment_id="exp-1",
        corpus=corpus,
        queries=[("Sıcaklık Sensörü", q_texts["element_function"], 90001)],
        corpus_representation="B",
        query_variation="element_function",
        ablation_axis="query_variation",
    )
    assert abl.recall_at_5 == 1.0

    # Evaluators check
    det_eval = evaluate_extraction_deterministic(
        case=dev[0], snapshot=snap, trace_id="tr-1", span_id="sp-1"
    )
    assert det_eval.metrics["element_count"] == 1
    ref_eval = evaluate_extraction_reference_based(
        case=dev[0], snapshot=snap, trace_id="tr-1", span_id="sp-1"
    )
    assert ref_eval.metrics["element_precision"] == 1.0

    # Excel 10-worksheet report generation & secret redaction check
    xlsx_path = tmp_path / "eval_report.xlsx"
    generate_experiment_excel_report(
        output_path=xlsx_path,
        experiment_summary={
            "experiment_id": "exp-1",
            "secret_test": "api_key=sk-1234567890abcdef1234",
        },
        traces=[{"trace_id": "tr-1", "case_id": "CASE-DEV-01", "status": "ok"}],
        spans=[{"trace_id": "tr-1", "span_id": "sp-1", "case_id": "CASE-DEV-01"}],
        node_metrics=[m_before.to_dict(), m_after.to_dict()],
        error_analysis=[r.to_dict() for r in prop],
        judge_results=[
            {"case_id": "CASE-DEV-01", "trace_id": "tr-1", "span_id": "sp-1", "verdict": "pass"}
        ],
        retrieval_results=[{"experiment_group": "retrieval_bm25_B", "coverage": 1.0}],
        ablation_results=[abl.to_dict()],
        model_comparison=[{"provider_key": "mock", "model_id": "m1", "evidence_correctness": 1.0}],
        before_after=list(ba),
    )
    wb = load_workbook(xlsx_path)
    assert tuple(wb.sheetnames) == REQUIRED_WORKSHEETS
    # Verify secret was redacted in Experiment Summary
    sum_vals = [row[1] for row in wb["Experiment Summary"].iter_rows(min_row=2, values_only=True)]
    assert all("sk-1234567890" not in str(v) for v in sum_vals)
    assert any("[REDACTED]" in str(v) for v in sum_vals)
