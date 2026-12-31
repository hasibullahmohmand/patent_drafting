"""Independent audit regression tests verifying ALL 8 architectural corrections."""

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import create_app

from packages.agents.extraction import TechnicalExtractionAgent
from packages.documents.parsing import (
    SourceSpan,
    VisualAnalysisService,
    compute_bytes_sha256,
)
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ClaimDraft,
    ClaimItem,
    ClaimModule,
    ProtectionStrategy,
    ProtectionTarget,
    generate_strategy_alternatives,
)
from packages.drafting.prior_art import PriorArtAnalysisService
from packages.drafting.specification import (
    PatentSpecificationDraft,
    PatentSpecificationGenerator,
    SpecificationConsistencyValidator,
    SpecificationSection,
)
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    ProviderLocality,
    SecurityPolicyError,
)
from packages.graphs.workflow import build_patent_drafting_graph
from packages.knowledge.reconciliation import MissingInfoQuestionService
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
    LocalOpenAICompatibleLLMProvider,
    MockLLMProvider,
)

_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _base_snapshot() -> TechnicalKnowledgeSnapshot:
    ev = Evidence(
        source_reference=SourceReference(source_id="src-1", page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Sensör (10) ortam sıcaklığını ölçer.",
    )
    el = UniversalElement(
        element_id="el-sensor-10",
        canonical_name="Sensör",
        reference_numbers=("10",),
        technical_function="sıcaklığı ölçer",
        status=EpistemicStatus.VERIFIED,
        basis=KnowledgeBasis.CASE_SPECIFIC,
        expert_decision=ExpertDecisionStatus.APPROVED,
        freshness=FreshnessStatus.CURRENT,
        evidence=(ev,),
    )
    return TechnicalKnowledgeSnapshot(
        project_key="PRJ-CORR",
        version_number=1,
        title="Sıcaklık Ölçüm Sistemi",
        technical_field="Endüstriyel Ölçüm",
        technical_problem="Ortam sıcaklığının izlenmesi",
        technical_effect="Kararlı sıcaklık ölçümü",
        operating_principle="Sensör sıcaklığı ölçer.",
        elements=(el,),
        approved_by="expert-1",
    )


def test_1_real_image_reaches_provider_and_non_vision_or_text_rejected(tmp_path):
    """Finding 2.1: Real PNG bytes reach provider; text files & non-vision providers rejected."""
    mock = MockLLMProvider(
        {
            "VisualAnalysisOutput": {
                "figure_number": "1",
                "observations": [
                    {
                        "observation_id": "v1",
                        "figure_number": "1",
                        "reference_number": "10",
                        "label": "Sensör",
                        "certainty": "probable",
                    }
                ],
                "relations": [],
            }
        },
        supports_vision=True,
    )
    no_vision = MockLLMProvider({}, supports_vision=False)
    reg = LLMProviderRegistry()
    reg.register("vision", mock)
    reg.register("text_only", no_vision)
    gw = LLMGateway(reg, GovernanceService())

    img_file = tmp_path / "fig1.png"
    img_file.write_bytes(_MINIMAL_PNG)
    sha = compute_bytes_sha256(_MINIMAL_PNG)

    # 1. Real image bytes MUST be base64-encoded and attached to LLMRequest.images
    svc = VisualAnalysisService(gw, "vision")
    res = svc.analyze_drawing(
        project_key="PRJ-V",
        actor_id="exp-1",
        classification=DataClassification.RESTRICTED,
        source_id="src-img-1",
        source_sha256=sha,
        file_name="fig1.png",
        storage_ref=str(img_file),
    )
    assert res.source_sha256 == sha
    assert len(mock.calls) == 1
    assert len(mock.calls[0].images) == 1
    assert base64.b64decode(mock.calls[0].images[0].base64_data) == _MINIMAL_PNG

    # 2. Markdown/text file MUST be rejected
    with pytest.raises(ValueError, match="registered image file"):
        svc.analyze_drawing(
            project_key="PRJ-V",
            actor_id="exp-1",
            classification=DataClassification.RESTRICTED,
            source_id="src-md",
            source_sha256=sha,
            file_name="notes.md",
            storage_ref=str(img_file),
        )

    # 3. Non-vision provider MUST raise ModelError (NO silent fallback!)
    with pytest.raises(ModelError, match="does not support vision"):
        VisualAnalysisService(gw, "text_only").analyze_drawing(
            project_key="PRJ-V",
            actor_id="exp-1",
            classification=DataClassification.RESTRICTED,
            source_id="src-img-1",
            source_sha256=sha,
            file_name="fig1.png",
            storage_ref=str(img_file),
        )


def test_2_structured_extraction_transfers_operating_principle_steps_and_alternatives():
    """Finding 2.2: operating_principle, process_steps, alternatives preserved end-to-end."""
    span_text = "Sensör (10) sıcaklığı ölçer."
    span = SourceSpan(
        span_id="s1",
        source_id="src-1",
        text=span_text,
        excerpt_sha256=compute_bytes_sha256(span_text.encode("utf-8")),
    )
    mock = MockLLMProvider(
        {
            "ExtractionOutput": {
                "technical_problem": "Termal kayma",
                "technical_effect": "Kararlı ölçüm",
                "operating_principle": "Sürekli dijital örnekleme prensibi",
                "process_steps": ["Örnekleme", "Filtreleme", "İletim"],
                "alternatives": ["Optik sensör alternatifi"],
                "elements": [
                    {
                        "element_id": "el-10",
                        "canonical_name": "Sensör",
                        "reference_number": "10",
                        "technical_function": "sıcaklığı ölçer",
                        "span_ids": ["s1"],
                    }
                ],
                "relations": [],
            }
        }
    )
    reg = LLMProviderRegistry()
    reg.register("mock", mock)
    agent = TechnicalExtractionAgent(LLMGateway(reg, GovernanceService()), "mock")
    full = agent.extract_full(
        project_key="PRJ-K",
        actor_id="exp-1",
        classification=DataClassification.RESTRICTED,
        spans=(span,),
    )
    assert full.operating_principle == "Sürekli dijital örnekleme prensibi"
    assert full.process_steps == ("Örnekleme", "Filtreleme", "İletim")
    assert full.alternatives == ("Optik sensör alternatifi",)


def test_3_expert_qa_updates_reference_number_resolves_conflict_and_clears_approval():
    """Finding 2.3: Reference number Q&A updates reference_numbers & clears prior approval."""
    snap = _base_snapshot()
    qa = MissingInfoQuestionService()

    updated = qa.apply_expert_answer(
        snap,
        question_key="q:ref:rec-1",
        element_id="el-sensor-10",
        answer_text="Referans numarası 20 olmalı.",
        expert_id="expert-1",
    )
    assert updated.elements[0].reference_numbers == ("20",)
    assert updated.approved_by is None  # Prior approval cleared after technical mutation!


def test_4_prior_art_negation_synonyms_and_no_method_claim_without_process_steps():
    """Finding 2.4 & Strategy: Negation != similar; semantic synonyms matched; no fake method."""
    snap = _base_snapshot()
    svc = PriorArtAnalysisService()

    neg_span_1 = SourceSpan(
        span_id="p1",
        source_id="pa-1",
        text="Sensör sıcaklığı ölçmez.",
        excerpt_sha256="a" * 64,
    )
    r1 = svc.analyze(snapshot=snap, reference_doc_label="D1", prior_art_spans=(neg_span_1,))
    assert r1.comparison_matrix[0].comparison_status == "different"

    neg_span_2 = SourceSpan(
        span_id="p2",
        source_id="pa-2",
        text="Sensör sıcaklığı ölçer fakat bu özellik sistemde bulunmaz.",
        excerpt_sha256="b" * 64,
    )
    r2 = svc.analyze(snapshot=snap, reference_doc_label="D2", prior_art_spans=(neg_span_2,))
    assert r2.comparison_matrix[0].comparison_status == "different"

    syn_span = SourceSpan(
        span_id="p3",
        source_id="pa-3",
        text="Isı algılayıcısı ortamın termal değerini tespit eder.",
        excerpt_sha256="c" * 64,
    )
    r3 = svc.analyze(snapshot=snap, reference_doc_label="D3", prior_art_spans=(syn_span,))
    assert r3.comparison_matrix[0].comparison_status in ("similar", "uncertain")

    # Without process_steps, strategy alternatives MUST NOT fabricate a 'method' independent claim!
    alts_no_steps = generate_strategy_alternatives(snap)
    assert all(
        t.claim_category != "method" for a in alts_no_steps for t in a.targets
    )


def test_5_specification_validator_rejects_all_five_audit_attacks():
    """Finding 2.5: Spec validator rejects laser, 9999 °C, claims drift, negation, bad versions."""
    snap = _base_snapshot()
    strat = ProtectionStrategy(
        project_key="PRJ-CORR",
        analysis_version=1,
        targets=(ProtectionTarget(target_id="t1", title="Sensör", element_ids=("el-sensor-10",)),),
    ).approve(expert_id="expert-1")
    draft = ClaimDraft(
        project_key="PRJ-CORR",
        analysis_version=1,
        strategy_version=strat.version_number,
        claims=(
            ClaimItem(
                claim_id="c1",
                claim_number=1,
                is_independent=True,
                modules=(
                    ClaimModule(
                        module_id="m1",
                        text="Sensör (sıcaklığı ölçer)",
                        element_ids=("el-sensor-10",),
                    ),
                ),
                assembled_text=(
                    "1. Sıcaklık Ölçüm Sistemi, aşağıdakileri içermesi ile karakterize edilir: "
                    "Sensör (sıcaklığı ölçer)."
                ),
            ),
        ),
    ).approve(expert_id="expert-1")

    base_spec = PatentSpecificationGenerator().generate(snapshot=snap, claim_draft=draft)
    val = SpecificationConsistencyValidator()
    assert val.validate(
        spec=base_spec, claim_draft=draft, snapshot=snap, require_approved_claims=True
    ).passed is True

    def _tamper_section(section_key: str, new_content: str) -> PatentSpecificationDraft:
        secs = tuple(
            SpecificationSection.model_validate(
                {**s.model_dump(mode="python"), "content": new_content}
            )
            if s.section_key == section_key
            else s
            for s in base_spec.sections
        )
        return PatentSpecificationDraft.model_validate(
            {**base_spec.model_dump(mode="python"), "sections": secs}
        )

    # 1. Ungrounded laser module
    rep1 = val.validate(
        spec=_tamper_section(
            "detailed_description",
            "Sensör (10), sıcaklığı ölçer ve lazer modülü içerir.",
        ),
        claim_draft=draft,
        snapshot=snap,
    )
    assert rep1.passed is False
    assert any(i.rule_id == "SPEC_UNSUPPORTED_TECHNICAL_FEATURE" for i in rep1.issues)

    # 2. Ungrounded 9999 °C
    rep2 = val.validate(
        spec=_tamper_section("detailed_description", "Sensör (10), 9999 °C sıcaklığı ölçer."),
        claim_draft=draft,
        snapshot=snap,
    )
    assert rep2.passed is False
    assert any(i.rule_id == "SPEC_UNSUPPORTED_NUMERIC_VALUE_OR_UNIT" for i in rep2.issues)

    # 3. Tampered claims section
    rep3 = val.validate(
        spec=_tamper_section("claims", "1. Bambaşka bir istem metni."),
        claim_draft=draft,
        snapshot=snap,
    )
    assert rep3.passed is False
    assert any(i.rule_id == "SPEC_CLAIMS_SECTION_DRIFT" for i in rep3.issues)

    # 4. Function negation ("sıcaklığı ölçmez")
    rep4 = val.validate(
        spec=_tamper_section("detailed_description", "Sensör (10), sıcaklığı ölçmez."),
        claim_draft=draft,
        snapshot=snap,
    )
    assert rep4.passed is False
    assert any(i.rule_id == "SPEC_FUNCTION_NEGATION_CONFLICT" for i in rep4.issues)

    # 5. Wrong project / analysis_version / claim_draft_version
    bad_ver = PatentSpecificationDraft.model_validate(
        {
            **base_spec.model_dump(mode="python"),
            "project_key": "OTHER-PRJ",
            "analysis_version": 99,
            "claim_draft_version": 99,
        }
    )
    rep5 = val.validate(spec=bad_ver, claim_draft=draft, snapshot=snap)
    assert rep5.passed is False
    rule_ids = {i.rule_id for i in rep5.issues}
    assert "SPEC_PROJECT_MISMATCH" in rule_ids
    assert "SPEC_STALE_ANALYSIS_VERSION" in rule_ids
    assert "SPEC_STALE_CLAIM_VERSION" in rule_ids


def test_6_remote_openai_compatible_provider_is_blocked_for_restricted_data():
    """Finding 2.7: Remote GPU/Colab URL MUST be EXTERNAL_API and blocked for RESTRICTED data."""
    remote = LocalOpenAICompatibleLLMProvider(
        base_url="https://remote-colab-gpu.example.com/v1",
        api_key="dummy-key",
    )
    assert remote.spec.locality == ProviderLocality.EXTERNAL_API

    loopback = LocalOpenAICompatibleLLMProvider(base_url="http://127.0.0.1:11434/v1")
    assert loopback.spec.locality == ProviderLocality.LOCAL

    reg = LLMProviderRegistry()
    reg.register("remote_gpu", remote)
    gw = LLMGateway(reg, GovernanceService())
    with pytest.raises(SecurityPolicyError):
        gw.invoke_structured(
            provider_key="remote_gpu",
            request=LLMRequest(
                prompt_version="1",
                system_prompt="sys",
                user_prompt="restricted invention text",
                output_schema_name="ClaimDraft",
            ),
            response_model=ClaimDraft,
            actor_id="expert-1",
            project_key="PRJ-SEC",
            classification=DataClassification.RESTRICTED,
        )


def test_7_langgraph_duplicate_decision_guard_bounded_repair_and_pg_checkpoint(
    isolated_database_settings,
    tmp_path,
):
    """Finding 2.6: Duplicate decision rejected, bounded repair & PG checkpoint verified."""
    # Direct LangGraph duplicate decision & bounded repair tests
    g = build_patent_drafting_graph(
        stage_handlers={
            "validation_and_critic": lambda st: {**st, "needs_repair": True},
        }
    )
    st_after_repair = g.invoke(
        {
            "project_key": "PRJ-G",
            "current_stage": "validation_and_critic",
            "repair_attempts": 0,
            "max_repair_attempts": 2,
            "processed_decision_ids": ["dec-1"],
            "incoming_decision_id": "dec-2",
        },
        config={"configurable": {"thread_id": "PRJ-G"}},
    )
    assert st_after_repair["current_stage"] == "expert_technical_review"
    assert st_after_repair["repair_attempts"] == 1
    assert "dec-2" in st_after_repair["processed_decision_ids"]

    with pytest.raises(ValueError, match="Duplicate expert decision"):
        g.invoke(
            {
                "project_key": "PRJ-G",
                "current_stage": "expert_technical_review",
                "processed_decision_ids": ["dec-1"],
                "incoming_decision_id": "dec-1",
            },
            config={"configurable": {"thread_id": "PRJ-G-dup"}},
        )

    # Real PostgreSQL-backed API /workflow/advance
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    auth = AuthBoundary(mode="token", api_tokens={"tok-g": "expert-g"})
    headers = {"Authorization": "Bearer tok-g"}
    client = TestClient(
        create_app(
            settings=isolated_database_settings,
            auth=auth,
            storage_root=tmp_path / "projects",
        )
    )
    assert (
        client.post(
            "/projects",
            json={"project_key": "PRJ-LG", "title": "LangGraph Test"},
            headers=headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/projects/PRJ-LG/sources",
            files={"file": ("doc.md", b"Sensor (10) sicaklik olcer.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )
    adv = client.post(
        "/projects/PRJ-LG/workflow/advance?decision_id=dec-init",
        headers=headers,
    )
    assert adv.status_code == 200
    assert adv.json()["current_stage"] == "expert_technical_review"
    # Re-sending the exact same decision_id MUST be rejected (400)!
    dup = client.post(
        "/projects/PRJ-LG/workflow/advance?decision_id=dec-init",
        headers=headers,
    )
    assert dup.status_code == 400
