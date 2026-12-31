"""Consolidated acceptance & regression tests for Packages A–M (Section 17)."""

import json
import zipfile

import httpx
import pytest
from patent_api.auth import AuthBoundary, AuthenticationError
from pypdf import PdfWriter

from packages.agents.extraction import TechnicalExtractionAgent
from packages.documents.parsing import (
    DocumentParserService,
    ProjectSourceRegistry,
    verify_source_integrity,
)
from packages.domain.enums import EvidenceType, RetrievalMethod
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ModularClaimAssembler,
    ProtectionStrategy,
    ProtectionTarget,
    export_claim_draft_docx,
)
from packages.drafting.terminology import ContextAwareQueryBuilder
from packages.evaluation.experiment_runner import (
    build_experiment_suite_template,
    run_retrieval_benchmark,
)
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    SecurityPolicyError,
)
from packages.graphs.workflow import (
    DependencyTracker,
    PatentDraftingWorkflow,
    WorkflowCheckpoint,
)
from packages.knowledge.reconciliation import (
    ExpertTechnicalReviewService,
    reconcile_knowledge,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
)
from packages.models.llm_gateway import (
    AnthropicLLMProvider,
    LLMGateway,
    LLMProviderRegistry,
    LLMRequest,
    MockLLMProvider,
    OpenAILLMProvider,
)
from packages.rag.suitability import (
    CandidateDefinitionContext,
    DeterministicSuitabilityEvaluator,
    TargetElementContext,
)
from packages.validation.claim_validator import DeterministicClaimValidator


def _ev(source_id: str = "src-1", text: str = "Kanıt metni.") -> Evidence:
    return Evidence(
        source_reference=SourceReference(source_id=source_id, page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt=text,
    )


def test_auth_boundary_rejects_spoofed_unauthenticated_requests():
    auth = AuthBoundary(mode="token", api_tokens={"valid-secret-token": "expert-1"})
    with pytest.raises(AuthenticationError):
        auth.authenticate(None)
    with pytest.raises(AuthenticationError):
        auth.authenticate("Bearer wrong-token")

    actor = auth.authenticate("Bearer valid-secret-token")
    assert actor.actor_id == "expert-1"


def test_negated_and_unknown_propositions_cannot_be_promoted_by_bulk_approval():
    el = UniversalElement(
        element_id="el-sensor",
        canonical_name="Sensör",
        technical_function="sıcaklığı ölçer",
        evidence=(_ev(),),
    )
    neg_prop = QualifiedProposition(
        proposition_id="p-neg",
        subject_element_id="el-sensor",
        predicate="içerir",
        object_value="cıva",
        status=EpistemicStatus.NEGATED,
        evidence=(_ev(),),
    )
    unk_prop = QualifiedProposition(
        proposition_id="p-unk",
        subject_element_id="el-sensor",
        predicate="çalışma_voltajı",
        object_value="belirsiz",
        status=EpistemicStatus.UNKNOWN,
        evidence=(_ev(),),
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-1",
        version_number=1,
        title="Test",
        elements=(el,),
        propositions=(neg_prop, unk_prop),
    )

    reviewer = ExpertTechnicalReviewService()
    approved = reviewer.approve_snapshot(snap, expert_id="expert-1")
    by_id = {p.proposition_id: p for p in approved.propositions}
    assert by_id["p-neg"].status == EpistemicStatus.NEGATED
    assert by_id["p-unk"].status == EpistemicStatus.UNKNOWN

    with pytest.raises(ValueError, match="cannot be converted to VERIFIED"):
        reviewer.approve_snapshot(
            snap,
            expert_id="expert-1",
            approved_proposition_ids={"p-neg"},
        )


def test_condition_aware_reconciliation_does_not_flag_different_conditions():
    el = UniversalElement(
        element_id="el-1",
        canonical_name="Sensör",
        technical_function="ölçer",
        evidence=(_ev(),),
    )
    p1 = QualifiedProposition(
        proposition_id="p1",
        subject_element_id="el-1",
        predicate="direnç",
        object_value="100 ohm",
        condition="20°C ortamında",
        evidence=(_ev(),),
    )
    p2 = QualifiedProposition(
        proposition_id="p2",
        subject_element_id="el-1",
        predicate="direnç",
        object_value="140 ohm",
        condition="100°C ortamında",
        evidence=(_ev(),),
    )
    issues = reconcile_knowledge((el,), (p1, p2))
    assert not any(i.kind == "contradictory_property" for i in issues)


def test_invalid_span_reference_rejected_and_tampered_source_rejected(tmp_path):
    reg = ProjectSourceRegistry(tmp_path / "store")
    src, _ = reg.register_bytes(
        project_key="PRJ-1",
        file_name="notes.txt",
        content=b"Sensor measures temperature.",
    )
    parsed = DocumentParserService().parse(src)
    assert parsed.status == "parsed"

    # Tampering file on disk must fail SHA-256 verification
    with open(src.storage_ref, "ab") as fh:
        fh.write(b" tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_source_integrity(src)

    # Path traversal rejected
    with pytest.raises(ValueError, match="path traversal"):
        reg.register_bytes(
            project_key="PRJ-1",
            file_name="../escape.txt",
            content=b"bad",
        )

    # An element with an invented span ID is rejected, and the rejection is recorded
    gov = GovernanceService()
    mock = MockLLMProvider(
        {
            "ExtractionOutput": {
                "elements": [
                    {
                        "element_id": "el-1",
                        "canonical_name": "Sensör",
                        "span_ids": ["non-existent-span"],
                    }
                ],
                "relations": [],
            }
        }
    )
    llm_reg = LLMProviderRegistry()
    llm_reg.register("mock", mock)
    agent = TechnicalExtractionAgent(LLMGateway(llm_reg, gov), "mock")
    result = agent.extract_full(
        project_key="PRJ-1",
        actor_id="expert-1",
        classification=DataClassification.RESTRICTED,
        spans=parsed.spans,
    )
    assert result.elements == ()
    assert [(c.name, c.outcome) for c in result.evidence_checks] == [("Sensör", "rejected")]


def test_pdf_parser_handles_blank_pdf_as_ocr_required(tmp_path):
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as fh:
        writer.write(fh)

    reg = ProjectSourceRegistry(tmp_path / "store")
    src, _ = reg.register_bytes(
        project_key="PRJ-PDF",
        file_name="blank.pdf",
        content=pdf_path.read_bytes(),
    )
    parsed = DocumentParserService().parse(src)
    assert parsed.status == "ocr_required"


def test_real_openai_and_anthropic_adapters_via_mock_http_transport():
    calls = {"openai": 0, "anthropic": 0}

    def openai_handler(request: httpx.Request) -> httpx.Response:
        calls["openai"] += 1
        if calls["openai"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": json.dumps({"suggestions": []})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        calls["anthropic"] += 1
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": json.dumps({"suggestions": []})}],
                "usage": {"input_tokens": 12, "output_tokens": 4},
            },
        )

    gov = GovernanceService()
    reg = LLMProviderRegistry()
    reg.register(
        "openai",
        OpenAILLMProvider(
            api_key="test-key",
            transport=httpx.MockTransport(openai_handler),
        ),
    )
    reg.register(
        "anthropic",
        AnthropicLLMProvider(
            api_key="test-key",
            transport=httpx.MockTransport(anthropic_handler),
        ),
    )
    gateway = LLMGateway(reg, gov, max_retries=2)

    from packages.validation.claim_validator import CriticOutput

    req = LLMRequest(
        prompt_version="1",
        system_prompt="Review",
        user_prompt="Public synthetic patent text",
        output_schema_name="CriticOutput",
    )

    # Restricted data MUST be blocked from OpenAI/Anthropic
    with pytest.raises(SecurityPolicyError):
        gateway.invoke_structured(
            provider_key="openai",
            request=req,
            response_model=CriticOutput,
            actor_id="expert-1",
            project_key="PRJ-1",
            classification=DataClassification.RESTRICTED,
        )

    # Public synthetic data succeeds with retry on 429 + usage tracking
    parsed_oai, resp_oai = gateway.invoke_structured(
        provider_key="openai",
        request=req,
        response_model=CriticOutput,
        actor_id="expert-1",
        project_key="PRJ-1",
        classification=DataClassification.PUBLIC,
    )
    assert parsed_oai.suggestions == ()
    assert resp_oai.usage.total_tokens == 15
    assert calls["openai"] == 2

    parsed_ant, resp_ant = gateway.invoke_structured(
        provider_key="anthropic",
        request=req,
        response_model=CriticOutput,
        actor_id="expert-1",
        project_key="PRJ-1",
        classification=DataClassification.PUBLIC,
    )
    assert parsed_ant.suggestions == ()
    assert resp_ant.usage.total_tokens == 16


def test_suitability_needs_expert_review_and_same_name_different_function():
    ev = DeterministicSuitabilityEvaluator()
    cand = CandidateDefinitionContext(
        representation_id=1,
        definition_id=10,
        source_file_name="P001.xlsx",
        element_name="Sensör",
        definition_text="Akustik titreşim ölçen algılayıcı.",
        retrieval_rank=1,
        retrieval_method=RetrievalMethod.HYBRID,
    )

    # Insufficient context -> needs_expert_review
    insufficient = ev.evaluate(TargetElementContext(element_name="Sensör"), cand)
    assert insufficient.verdict == "needs_expert_review"

    # Same name, few shared words -> the expert compares the function
    diff_fn = ev.evaluate(
        TargetElementContext(
            element_name="Sensör",
            technical_function="basınç regülasyonu sağlayan hidrolik valf",
        ),
        cand,
    )
    assert diff_fn.verdict == "needs_expert_review"
    assert diff_fn.conflicts


def test_multi_independent_claims_unapproved_gates_and_langgraph_recompute(tmp_path):
    el1 = UniversalElement(
        element_id="el-1",
        canonical_name="Sensör",
        technical_function="basınç ölçer",
        properties=(
            TypedProperty(
                property_id="tp-1",
                name="hassasiyet",
                value="0.1 bar",
                status=EpistemicStatus.VERIFIED,
                evidence=(_ev(),),
            ),
            TypedProperty(
                property_id="tp-neg",
                name="malzeme",
                value="plastik",
                status=EpistemicStatus.NEGATED,
                evidence=(_ev(),),
            ),
        ),
        status=EpistemicStatus.VERIFIED,
        expert_decision=ExpertDecisionStatus.APPROVED,
        evidence=(_ev(),),
    )
    el2 = UniversalElement(
        element_id="el-2",
        canonical_name="Gövde",
        technical_function="koruyucu yapı",
        status=EpistemicStatus.VERIFIED,
        expert_decision=ExpertDecisionStatus.APPROVED,
        evidence=(_ev(),),
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-M",
        version_number=2,
        title="Ölçüm Sistemi",
        elements=(el1, el2),
        approved_by="expert-1",
    )

    # ContextAwareQueryBuilder excludes NEGATED properties
    q = ContextAwareQueryBuilder().build_query(snapshot=snap, element=el1)
    assert "0.1 bar" in q.technical_description
    assert "plastik" not in q.technical_description

    # Unapproved strategy rejected
    unapproved_strat = ProtectionStrategy(
        project_key="PRJ-M",
        analysis_version=2,
        targets=(
            ProtectionTarget(
                target_id="t1",
                title="Sistem",
                is_independent_target=True,
                element_ids=("el-1",),
            ),
        ),
    )
    with pytest.raises(ValueError, match="unapproved"):
        ModularClaimAssembler().assemble(snapshot=snap, strategy=unapproved_strat)

    # Multi-independent + multi-dependent claim assembly
    strat = ProtectionStrategy(
        project_key="PRJ-M",
        analysis_version=2,
        targets=(
            ProtectionTarget(
                target_id="t-sys",
                title="Sistem",
                claim_category="system",
                is_independent_target=True,
                element_ids=("el-1",),
            ),
            ProtectionTarget(
                target_id="t-app",
                title="Aparat",
                claim_category="apparatus",
                is_independent_target=True,
                element_ids=("el-2",),
            ),
            ProtectionTarget(
                target_id="t-dep",
                title="Birleşik detay",
                depends_on_target_ids=("t-sys", "t-app"),
                element_ids=("el-1", "el-2"),
            ),
        ),
    ).approve(expert_id="expert-1")

    draft = ModularClaimAssembler().assemble(snapshot=snap, strategy=strat)
    assert len(draft.claims) == 3
    assert draft.claims[0].is_independent is True
    assert draft.claims[1].is_independent is True
    assert len(draft.dependency_paths(draft.claims[2].claim_id)) == 2

    val = DeterministicClaimValidator().validate(
        draft=draft,
        snapshot=snap,
        strategy=strat,
    )
    assert val.passed is True

    # Final DOCX export MUST reject unapproved draft
    with pytest.raises(ValueError, match="expert-approved"):
        export_claim_draft_docx(draft, tmp_path / "fail.docx")

    approved_draft = draft.approve(expert_id="expert-1")
    out = tmp_path / "approved.docx"
    export_claim_draft_docx(approved_draft, out)
    with zipfile.ZipFile(out, "r") as zf:
        assert "ONAYLI" in zf.read("word/document.xml").decode("utf-8")

    # LangGraph pauses at unapproved HITL gate and advances when authoritative approval exists
    wf = PatentDraftingWorkflow(WorkflowCheckpoint(project_key="PRJ-M"))
    cp = wf.run_until_interrupt()
    assert cp.current_stage == "expert_technical_review"
    assert cp.waiting_for_expert is True

    cp2 = wf.run_until_interrupt(
        analysis_approved_by="expert-1",
        terminology_approved_by="expert-1",
        strategy_approved_by="expert-1",
        draft_approved_by="expert-1",
        validation_passed=True,
        verified_approvals={
            "expert_technical_review": True,
            "terminology_review": True,
            "protection_strategy_review": True,
            "final_expert_review": True,
        },
    )
    assert cp2.current_stage == "completed"

    # DependencyTracker rejects unknown upstream and stale recompute version fencing
    tracker = DependencyTracker()
    tracker.register(node_key="el:1", node_type="element")
    tracker.register(node_key="q:1", node_type="query", upstream_keys=("el:1",))
    with pytest.raises(ValueError, match="Unknown upstream"):
        tracker.register(node_key="bad", node_type="claim", upstream_keys=("missing",))
    tracker.mark_updated("el:1")  # el:1 is now v2
    with pytest.raises(ValueError, match="Stale recompute rejected"):
        tracker.mark_recomputed("q:1", expected_upstream_versions={"el:1": 1})


def test_experiment_runner_live_benchmark_and_template():
    class _FakeRes:
        def __init__(self, ids):
            self.hits = [type("H", (), {"definition_id": i})() for i in ids]

    summary = run_retrieval_benchmark(
        method="hybrid",
        representation_type="B",
        query_fn=lambda q: _FakeRes([10, 20]),
        queries={"q1": "sensor"},
        gold_dataset=None,
        k=5,
    )
    assert summary.evaluation_mode == "operational_measured"
    assert summary.metrics["recall_at_k"] is None
    assert summary.metrics["coverage"] == 1.0

    suite = build_experiment_suite_template()
    assert len(suite) == 3
    assert suite[1].evaluation_mode == "blocked_external_input"
