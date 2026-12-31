"""Acceptance tests for the 6 Core Architectural Invariants (Section 5 Checklist)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from patent_api.config import DatabaseSettings
from patent_api.main import PersistentWorkspaceService

from packages.agents.extraction import TechnicalExtractionAgent
from packages.documents.parsing import SourceSpan
from packages.domain.enums import EvidenceType, RelationType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ModularClaimAssembler,
    ProtectionStrategy,
    ProtectionTarget,
    generate_strategy_alternatives,
)
from packages.governance.security import DataClassification, GovernanceService
from packages.graphs.workflow import DependencyTracker
from packages.knowledge.reconciliation import MissingInfoQuestionService
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
)
from packages.models.llm_gateway import LLMGateway, LLMProviderRegistry, MockLLMProvider


def _ev(src: str = "src-rr-1", excerpt: str = "Araştırma raporu kanıtı") -> Evidence:
    return Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id=src, original_location=f"v1|{src}"),
        excerpt=excerpt,
    )


def test_invariant_1_grounded_technical_statements_have_evidence_and_status() -> None:
    """Invariant 1: problem, effect, principle, process_steps, alternatives carry own evidence."""
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    mock = MockLLMProvider()
    mock.register_response(
        "ExtractionOutput",
        {
            "technical_problem": "Yüksek irtifada yakıt sıcaklığı kararsızdır.",
            "technical_problem_span_ids": ["sp-1"],
            "technical_effect": "Yakıt sıcaklığı ±1 °C toleransta tutulur.",
            "technical_effect_span_ids": ["sp-1"],
            "operating_principle": "Sensör ölçer, kontrolcü oransal valfi sürer.",
            "operating_principle_span_ids": ["sp-1"],
            "process_step_items": [
                {"text": "Sıcaklık ölçülür", "span_ids": ["sp-1"]},
                {"text": "Valf açıklığı ayarlanır", "span_ids": ["sp-1"]},
            ],
            "alternative_items": [
                {"text": "Hidrolik tahrikli valf", "span_ids": ["sp-1"]},
            ],
            "elements": [
                {
                    "element_id": "el-sensor",
                    "canonical_name": "Sıcaklık Sensörü",
                    "category": "sensor",
                    "reference_number": "20",
                    "technical_function": "yakıt sıcaklığını ölçer",
                    "span_ids": ["sp-1"],
                }
            ],
            "relations": [],
        },
    )
    reg.register("mock", mock)
    ext = TechnicalExtractionAgent(LLMGateway(reg, gov), "mock")
    sp = SourceSpan(
        span_id="sp-1",
        source_id="src-rr-1",
        source_version=1,
        text="Sıcaklık sensörü (20) yakıt sıcaklığını ölçer.",
        excerpt_sha256=hashlib.sha256(b"sp1").hexdigest(),
        original_location="v1|sp-1",
    )
    res, env = ext.extract_with_envelope(
        project_key="PRJ-INV1",
        actor_id="expert",
        classification=DataClassification.PUBLIC,
        spans=(sp,),
    )
    assert env.status == "completed"
    kinds = {s.kind for s in res.grounded_statements}
    assert {
        "technical_problem",
        "technical_effect",
        "operating_principle",
        "process_step",
        "alternative_embodiment",
    }.issubset(kinds)
    for stmt in res.grounded_statements:
        assert stmt.evidence
        assert stmt.status == EpistemicStatus.EXTRACTED_UNVERIFIED
        assert stmt.expert_decision == ExpertDecisionStatus.PENDING


def test_invariant_2_category_profiles_drive_category_specific_questions() -> None:
    """Invariant 2: Category Profiles ask category-appropriate properties, not generic fields."""
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-INV2",
        version_number=1,
        title="Kontrol Sistemi",
        operating_principle="Kapalı çevrim kontrol",
        elements=(
            UniversalElement(
                element_id="el-sens",
                canonical_name="Sıcaklık Sensörü",
                category="sensor",
                technical_function="sıcaklık ölçer",
                properties=(
                    TypedProperty(
                        property_id="p1",
                        name="measured_quantity",
                        value="sıcaklık",
                        evidence=(_ev(),),
                    ),
                ),
                evidence=(_ev(),),
            ),
            UniversalElement(
                element_id="el-ctrl",
                canonical_name="Kontrol Ünitesi",
                category="controller",
                technical_function="valfi sürer",
                evidence=(_ev(),),
            ),
        ),
    )
    qs = MissingInfoQuestionService().generate_questions(snap, ())
    q_by_el = {q.element_id: q for q in qs if q.question_key.startswith("q:cat_profile:")}
    assert "el-sens" in q_by_el
    assert "operating_range" in q_by_el["el-sens"].question_text
    assert "measured_quantity" not in q_by_el["el-sens"].question_text  # Already provided!
    assert "el-ctrl" in q_by_el
    assert "decision_logic" in q_by_el["el-ctrl"].question_text
    assert "operating_range" not in q_by_el["el-ctrl"].question_text  # Sensor-only, not controller!


def test_invariant_3_and_4_strategy_uses_research_report_not_hub_degree_and_combines_features() -> (
    None
):
    """Invariants 3 & 4: Passive hub Gövde does NOT override Research Report feature combination."""
    def _v_el(eid: str, name: str, ref: str, fn: str) -> UniversalElement:
        return UniversalElement(
            element_id=eid,
            canonical_name=name,
            reference_numbers=(ref,),
            technical_function=fn,
            basis=KnowledgeBasis.CASE_SPECIFIC,
            status=EpistemicStatus.VERIFIED,
            expert_decision=ExpertDecisionStatus.APPROVED,
            freshness=FreshnessStatus.CURRENT,
            evidence=(_ev(),),
        )

    el_hub = _v_el("el-hub", "Gövde", "10", "tüm parçaları taşır")
    el_aux1 = _v_el("el-aux1", "Kapak", "11", "gövdeyi kapatır")
    el_aux2 = _v_el("el-aux2", "Braket", "12", "gövdeyi sabitler")
    el_ctrl = _v_el("el-ctrl", "Kontrol Mekanizması", "30", "basınç sapmasına göre komut üretir")
    el_valve = _v_el("el-valve", "Oransal Valf", "40", "komuta göre akışı kademesiz ayarlar")

    def _v_prop(
        pid: str, s: str, t: str, pred: str, rtype: RelationType
    ) -> QualifiedProposition:
        return QualifiedProposition(
            proposition_id=pid,
            subject_element_id=s,
            predicate=pred,
            object_value=t,
            target_element_id=t,
            relation_type=rtype,
            basis=KnowledgeBasis.CASE_SPECIFIC,
            status=EpistemicStatus.VERIFIED,
            expert_decision=ExpertDecisionStatus.APPROVED,
            freshness=FreshnessStatus.CURRENT,
            evidence=(_ev(),),
        )

    # Gövde has 4 structural connections; Kontrol + Valf have 1 functional connection
    props = (
        _v_prop("p-s1", "el-hub", "el-aux1", "bağlıdır", RelationType.STRUCTURAL),
        _v_prop("p-s2", "el-hub", "el-aux2", "bağlıdır", RelationType.STRUCTURAL),
        _v_prop("p-s3", "el-hub", "el-ctrl", "barındırır", RelationType.STRUCTURAL),
        _v_prop("p-s4", "el-hub", "el-valve", "barındırır", RelationType.STRUCTURAL),
        _v_prop(
            "p-f1",
            "el-ctrl",
            "el-valve",
            "tahrik sinyali ile kontrol eder",
            RelationType.FUNCTIONAL,
        ),
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-INV3",
        version_number=1,
        title="Akış Kontrol Sistemi",
        elements=(el_hub, el_aux1, el_aux2, el_ctrl, el_valve),
        propositions=props,
        approved_by="expert-1",
    )
    rr_conclusions = {
        "independent_claim_features": [
            "Kontrol Mekanizması (30) ile Oransal Valf (40) işlevsel kombinasyonu"
        ],
        "dependent_claim_features": ["Gövde (10) ve Kapak (11) montajı"],
    }
    alts = generate_strategy_alternatives(
        snapshot=snap, research_report_conclusions=rr_conclusions
    )
    broad_ind = alts[0].targets[0]
    assert set(broad_ind.element_ids) == {"el-ctrl", "el-valve"}
    assert "el-hub" not in broad_ind.element_ids
    assert "p-f1" in broad_ind.proposition_ids

    # Assemble claim from this technical combination -> carries BOTH elements & functional relation
    strat = ProtectionStrategy(
        project_key="PRJ-INV3",
        analysis_version=1,
        targets=(
            ProtectionTarget(
                target_id="t-ind",
                title="Kontrol + Valf Kombinasyonu",
                claim_category="system",
                is_independent_target=True,
                element_ids=("el-ctrl", "el-valve"),
                proposition_ids=("p-f1",),
            ),
        ),
    ).approve(expert_id="expert-1")
    draft = ModularClaimAssembler().assemble(snapshot=snap, strategy=strat)
    assert "tahrik sinyali ile kontrol eder" in draft.claims[0].assembled_text
    assert draft.claims[0].modules[0].proposition_ids == ("p-f1",)


def test_invariant_5_semantic_agents_switch_between_deterministic_and_llm_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Invariant 5: Semantic agents use LLM gateway when PATENT_SEMANTIC_AGENTS_MODE=llm."""
    dummy_db = DatabaseSettings(
        host="127.0.0.1", port=5432, database="dummy", user="u", password="p"
    )
    monkeypatch.delenv("PATENT_SEMANTIC_AGENTS_MODE", raising=False)
    svc_det = PersistentWorkspaceService(
        dummy_db, storage_root=tmp_path / "s1", llm_provider_key="mock"
    )
    assert svc_det._semantic_agents_mode == "deterministic"
    assert svc_det._invention_agent._gateway is None

    monkeypatch.setenv("PATENT_SEMANTIC_AGENTS_MODE", "llm")
    svc_llm = PersistentWorkspaceService(
        dummy_db, storage_root=tmp_path / "s2", llm_provider_key="mock"
    )
    assert svc_llm._semantic_agents_mode == "llm"
    assert svc_llm._invention_agent._gateway is svc_llm._llm_gateway
    assert svc_llm._definition_agent._gateway is svc_llm._llm_gateway
    assert svc_llm._claim_gen_agent._gateway is svc_llm._llm_gateway
    assert svc_llm._spec_agent._gateway is svc_llm._llm_gateway


def test_invariant_6_fine_grained_selective_recompute_preserves_unrelated_artifacts() -> None:
    """Invariant 6: Updating Sensor property invalidates ONLY Sensor downstream chain."""
    tracker = DependencyTracker()
    # Element A (Sensor) chain: property -> relation -> query -> term -> claim_module -> spec
    tracker.register(node_key="prop:el-sensor:range", node_type="property")
    tracker.register(
        node_key="rel:sensor-ctrl",
        node_type="proposition",
        upstream_keys=("prop:el-sensor:range",),
    )
    tracker.register(
        node_key="query:el-sensor",
        node_type="query",
        upstream_keys=("prop:el-sensor:range",),
    )
    tracker.register(
        node_key="term:el-sensor",
        node_type="terminology",
        upstream_keys=("query:el-sensor",),
    )
    tracker.register(
        node_key="claim_module:mod-sensor",
        node_type="claim_module",
        upstream_keys=("term:el-sensor", "rel:sensor-ctrl"),
    )
    tracker.register(
        node_key="spec_section:detailed_description",
        node_type="spec_section",
        upstream_keys=("claim_module:mod-sensor",),
    )

    # Unrelated Element B (Housing) chain
    tracker.register(node_key="prop:el-housing:mat", node_type="property")
    tracker.register(
        node_key="query:el-housing",
        node_type="query",
        upstream_keys=("prop:el-housing:mat",),
    )
    tracker.register(
        node_key="term:el-housing",
        node_type="terminology",
        upstream_keys=("query:el-housing",),
    )
    tracker.register(
        node_key="claim_module:mod-housing",
        node_type="claim_module",
        upstream_keys=("term:el-housing",),
    )

    affected = set(tracker.mark_updated("prop:el-sensor:range"))
    assert affected == {
        "rel:sensor-ctrl",
        "query:el-sensor",
        "term:el-sensor",
        "claim_module:mod-sensor",
        "spec_section:detailed_description",
    }
    # Unrelated Housing chain MUST remain untouched & fresh!
    for untouched in (
        "prop:el-housing:mat",
        "query:el-housing",
        "term:el-housing",
        "claim_module:mod-housing",
    ):
        assert tracker.get(untouched).stale is False
