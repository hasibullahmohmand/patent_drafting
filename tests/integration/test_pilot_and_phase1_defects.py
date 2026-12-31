"""Regression tests for Phase 1 verified defects (Real Document Pilot readiness)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import (
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
)
from patent_api.repositories.project_repository import PostgresProjectRepository

from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import ClaimDraft, ClaimItem, ClaimModule, ProtectionTarget
from packages.drafting.specification import (
    PatentSpecificationDraft,
    PatentSpecificationGenerator,
    SpecificationConsistencyValidator,
    SpecificationSection,
)
from packages.knowledge.reconciliation import verify_snapshot_evidence_integrity
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
)


def _make_snapshot_with_evidence(
    *,
    ev: Evidence,
    element_id: str = "el-sensor",
    extra_element: UniversalElement | None = None,
) -> TechnicalKnowledgeSnapshot:
    el = UniversalElement(
        element_id=element_id,
        canonical_name="Sıcaklık Sensörü",
        category="sensor",
        reference_numbers=("10",),
        status=EpistemicStatus.VERIFIED,
        basis=KnowledgeBasis.CASE_SPECIFIC,
        expert_decision=ExpertDecisionStatus.APPROVED,
        freshness=FreshnessStatus.CURRENT,
        evidence=(ev,),
        properties=(
            TypedProperty(
                property_id="prop-1",
                property_type="functional",
                name="primary_function",
                value="sıcaklığı ölçer",
                status=EpistemicStatus.VERIFIED,
                evidence=(ev,),
            ),
        ),
    )
    elements = (el, extra_element) if extra_element is not None else (el,)
    return TechnicalKnowledgeSnapshot(
        project_key="PRJ-PHASE1",
        title="Phase 1 Test",
        version_number=1,
        approved_by="expert-1",
        elements=elements,
        propositions=(),
    )


# ---------------------------------------------------------------------------
# 1. verify_snapshot_evidence_integrity unit regressions
# ---------------------------------------------------------------------------


def test_evidence_integrity_rejects_short_sha256_prefix_and_wrong_page() -> None:
    text = "Sensör (10) çalışma sıcaklığını ölçer."
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    persisted_sources = {"src-1": {"source_key": "src-1", "sha256": sha}}
    spans_by_source = {
        "src-1": [
            {
                "span_id": "src-1:p1:s0",
                "source_version": 1,
                "page_number": 1,
                "text": text,
                "excerpt_sha256": sha,
            }
        ]
    }

    # 1-char sha256 prefix must be rejected
    ev_short = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(
            source_id="src-1",
            page_number=1,
            original_location=f"v1|src-1:p1:s0|sha256:{sha[:1]}",
        ),
        excerpt=text,
    )
    with pytest.raises(ValueError, match="too short"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_short),
            persisted_sources=persisted_sources,
            persisted_spans_by_source=spans_by_source,
            persisted_expert_statements=[],
        )

    # Wrong page number must be rejected
    ev_wrong_page = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(
            source_id="src-1",
            page_number=99,
            original_location=f"v1|src-1:p1:s0|sha256:{sha[:16]}",
        ),
        excerpt=text,
    )
    with pytest.raises(ValueError, match="strict source/page/span/hash/excerpt"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_wrong_page),
            persisted_sources=persisted_sources,
            persisted_spans_by_source=spans_by_source,
            persisted_expert_statements=[],
        )

    # Valid >=16-char prefix and matching page passes
    ev_ok = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(
            source_id="src-1",
            page_number=1,
            original_location=f"v1|src-1:p1:s0|sha256:{sha[:16]}",
        ),
        excerpt=text,
    )
    verify_snapshot_evidence_integrity(
        snapshot=_make_snapshot_with_evidence(ev=ev_ok),
        persisted_sources=persisted_sources,
        persisted_spans_by_source=spans_by_source,
        persisted_expert_statements=[],
    )


def test_evidence_integrity_rejects_mismatched_user_statement_and_cross_element_reuse() -> None:
    persisted_stmts = [
        {
            "statement_key": "stmt-100",
            "expert_id": "expert-real",
            "statement_text": "Sensör 200 C sıcaklığa dayanır.",
            "related_element_id": "el-sensor",
        }
    ]

    # Wrong expert_id must be rejected
    ev_wrong_expert = Evidence(
        evidence_type=EvidenceType.USER_STATEMENT,
        source_reference=SourceReference(
            source_id="expert-statement:expert-impostor",
            original_location="expert_statement",
        ),
        excerpt="Sensör 200 C sıcaklığa dayanır.",
    )
    with pytest.raises(ValueError, match="USER_STATEMENT"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_wrong_expert, element_id="el-sensor"),
            persisted_sources={},
            persisted_spans_by_source={},
            persisted_expert_statements=persisted_stmts,
        )

    # Cross-element reuse (statement belongs to el-sensor, attached to el-other) must be rejected
    ev_cross_el = Evidence(
        evidence_type=EvidenceType.USER_STATEMENT,
        source_reference=SourceReference(
            source_id="expert-statement:expert-real",
            original_location="expert_statement",
        ),
        excerpt="Sensör 200 C sıcaklığa dayanır.",
    )
    with pytest.raises(ValueError, match="USER_STATEMENT"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_cross_el, element_id="el-other"),
            persisted_sources={},
            persisted_spans_by_source={},
            persisted_expert_statements=persisted_stmts,
        )


def test_evidence_integrity_visual_observation_strict_matching() -> None:
    vis_sha = "a" * 64
    persisted_visuals = [
        {
            "source_id": 42,
            "source_key": "img-fig1",
            "source_version": 2,
            "source_sha256": vis_sha,
            "figure_number": "1",
        }
    ]

    # Wrong source_version rejected
    ev_bad_ver = Evidence(
        evidence_type=EvidenceType.VISUAL_OBSERVATION,
        source_reference=SourceReference(
            source_id="img-fig1",
            figure_number="1",
            original_location=f"v1|fig1|sha256:{vis_sha[:16]}",
        ),
        excerpt="Şekil 1 gözlemi",
    )
    with pytest.raises(ValueError, match="VISUAL_OBSERVATION"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_bad_ver),
            persisted_sources={},
            persisted_spans_by_source={},
            persisted_expert_statements=[],
            persisted_visual_analyses=persisted_visuals,
        )

    # Wrong sha256 rejected
    ev_bad_sha = Evidence(
        evidence_type=EvidenceType.VISUAL_OBSERVATION,
        source_reference=SourceReference(
            source_id="img-fig1",
            figure_number="1",
            original_location="v2|fig1|sha256:" + ("b" * 16),
        ),
        excerpt="Şekil 1 gözlemi",
    )
    with pytest.raises(ValueError, match="VISUAL_OBSERVATION"):
        verify_snapshot_evidence_integrity(
            snapshot=_make_snapshot_with_evidence(ev=ev_bad_sha),
            persisted_sources={},
            persisted_spans_by_source={},
            persisted_expert_statements=[],
            persisted_visual_analyses=persisted_visuals,
        )

    # Exact match passes
    ev_good = Evidence(
        evidence_type=EvidenceType.VISUAL_OBSERVATION,
        source_reference=SourceReference(
            source_id="img-fig1",
            figure_number="1",
            original_location=f"v2|fig1|sha256:{vis_sha[:16]}",
        ),
        excerpt="Şekil 1 gözlemi",
    )
    verify_snapshot_evidence_integrity(
        snapshot=_make_snapshot_with_evidence(ev=ev_good),
        persisted_sources={},
        persisted_spans_by_source={},
        persisted_expert_statements=[],
        persisted_visual_analyses=persisted_visuals,
    )


# ---------------------------------------------------------------------------
# 2. SpecificationConsistencyValidator reference_numerals regressions
# ---------------------------------------------------------------------------


def test_spec_validator_rejects_colonless_and_partially_valid_reference_numerals() -> None:
    ev = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="s1", original_location="s1:p1"),
        excerpt="Sıcaklık sensörü (10) sıcaklığı ölçer.",
    )
    snap = _make_snapshot_with_evidence(ev=ev)
    claim_text = "Bir sistem olup, bir sıcaklık sensörü (10) içermektedir."
    claim_draft = ClaimDraft(
        project_key="PRJ-PHASE1",
        analysis_version=1,
        strategy_version=1,
        version_number=1,
        status="approved",
        approved_by="expert-1",
        claims=(
            ClaimItem(
                claim_id="cl-1",
                claim_number=1,
                is_independent=True,
                category="system",
                assembled_text=claim_text,
                modules=(
                    ClaimModule(
                        module_id="m1",
                        text=claim_text,
                        element_ids=("el-sensor",),
                    ),
                ),
            ),
        ),
    )

    base_spec = PatentSpecificationGenerator().generate(
        snapshot=snap,
        claim_draft=claim_draft,
        terminology_map={"el-sensor": "Sıcaklık Sensörü"},
    )

    def _build_spec(ref_content: str) -> PatentSpecificationDraft:
        updated_sections = tuple(
            SpecificationSection(
                section_key=s.section_key,
                title=s.title,
                content=ref_content if s.section_key == "reference_numerals" else s.content,
                element_ids=s.element_ids,
                proposition_ids=s.proposition_ids,
                evidence_source_ids=s.evidence_source_ids,
            )
            for s in base_spec.sections
        )
        return PatentSpecificationDraft(
            project_key=base_spec.project_key,
            analysis_version=base_spec.analysis_version,
            claim_draft_version=base_spec.claim_draft_version,
            version_number=base_spec.version_number,
            sections=updated_sections,
        )

    validator = SpecificationConsistencyValidator()

    # Case A: Line without ':' containing ungrounded claim
    res_no_colon = validator.validate(
        spec=_build_spec("10: Sıcaklık Sensörü\nKanıtsız lazer modülü satırı"),
        claim_draft=claim_draft,
        snapshot=snap,
        approved_terms={"el-sensor": "Sıcaklık Sensörü"},
    )
    assert not res_no_colon.passed
    assert any(i.rule_id == "SPEC_INVALID_REFERENCE_NUMERAL" for i in res_no_colon.issues)

    # Case B: Partially valid label "10: Sıcaklık Sensörü ve lazer modülü"
    res_partial = validator.validate(
        spec=_build_spec("10: Sıcaklık Sensörü ve lazer modülü"),
        claim_draft=claim_draft,
        snapshot=snap,
        approved_terms={"el-sensor": "Sıcaklık Sensörü"},
    )
    assert not res_partial.passed
    assert any(
        i.rule_id == "SPEC_UNSUPPORTED_TECHNICAL_FEATURE" and i.section_key == "reference_numerals"
        for i in res_partial.issues
    )

    # Case C: Clean grounded reference numerals pass
    res_clean = validator.validate(
        spec=_build_spec("10: Sıcaklık Sensörü"),
        claim_draft=claim_draft,
        snapshot=snap,
        approved_terms={"el-sensor": "Sıcaklık Sensörü"},
    )
    assert res_clean.passed


# ---------------------------------------------------------------------------
# 3, 4, 5. PostgreSQL integration tests for fencing, Q&A stale A/B/C, LangGraph
# ---------------------------------------------------------------------------


def test_phase1_fencing_qa_abc_stale_and_langgraph_current_version(
    isolated_database_settings,
    tmp_path: Path,
) -> None:
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    svc = PersistentWorkspaceService(
        settings=isolated_database_settings,
        storage_root=tmp_path / "projects",
    )
    key = "PRJ-P1-INT"
    actor = "expert-phase1"

    svc.create_project(
        CreateProjectRequest(
            project_key=key,
            title="Phase 1 Integrity Test",
            technical_field="havacılık",
        ),
        actor_id=actor,
    )
    doc = (
        "Buluş, bir yakıt pompası (10) ve bir sıcaklık sensörü (20) içermektedir.\n"
        "Sıcaklık sensörü (20) yakıt sıcaklığını ölçer ve kontrol ünitesine iletir."
    )
    svc.upload_and_parse_source(
        project_key=key,
        file_name="disclosure.txt",
        content=doc.encode("utf-8"),
        actor_id=actor,
    )
    an1 = svc.run_extraction(project_key=key, actor_id=actor)
    snap1 = TechnicalKnowledgeSnapshot.model_validate(an1["snapshot"], strict=False)
    svc.approve_analysis(project_key=key, snapshot=snap1, actor_id=actor)
    el_id = snap1.elements[0].element_id

    # Seed A/B/C dependency nodes as if retrieval ran on v1
    with connect_database(isolated_database_settings, autocommit=False) as conn:
        repo = PostgresProjectRepository(conn)
        proj = repo.get_project_by_key(key)
        assert proj is not None
        latest_an1 = repo.get_latest_analysis_version(project_id=proj["id"])
        assert latest_an1 is not None
        for rep_letter in ("A", "B", "C"):
            repo.save_dependency_node(
                project_id=proj["id"],
                node_type="query",
                node_key=f"query:{rep_letter}:{el_id}",
                version_number=1,
                stale=False,
                upstream_keys=[f"element:{el_id}"],
            )
        repo.save_retrieval_run(
            project_id=proj["id"],
            analysis_version_id=latest_an1["id"],
            element_id=el_id,
            representation_type="B",
            method="bm25",
            corpus_fingerprint="a" * 64,
            query_payload={"query": "sıcaklık sensörü"},
            results=[],
        )
        conn.commit()

    # Test 3a: Transactional fencing_guard blocks prior_art_analysis
    def _reject_fence(_conn) -> None:
        raise RuntimeError("Fencing token rejected: lease lost")

    with pytest.raises(RuntimeError, match="Fencing token rejected"):
        svc.run_prior_art_analysis(
            project_key=key,
            reference_doc_label="EP-TEST-1",
            reference_text="Bilinen yakıt pompası (10) yakıt basıncını düzenler.",
            actor_id=actor,
            fencing_guard=_reject_fence,
        )

    # Test 3b: Transactional fencing_guard blocks claim_assembly
    target = ProtectionTarget(
        target_id="t1",
        title="Temel Koruma",
        claim_category="system",
        is_independent_target=True,
        element_ids=(el_id,),
    )
    # Claims are assembled only from approved terminology.
    with pytest.raises(ValueError, match="Approve the terminology"):
        svc.approve_strategy_and_assemble(project_key=key, targets=(target,), actor_id=actor)
    svc.review_terminology(
        project_key=key,
        payload=TerminologyReviewRequest(
            element_id=el_id,
            canonical_term=svc.get_analysis(project_key=key, actor_id=actor)["analysis"][
                "snapshot"
            ]["elements"][0]["canonical_name"],
            definition_text="Yakıtı ileten pompa.",
            decision="approved",
        ),
        actor_id=actor,
    )
    with pytest.raises(RuntimeError, match="Fencing token rejected"):
        svc.approve_strategy_and_assemble(
            project_key=key,
            targets=(target,),
            actor_id=actor,
            fencing_guard=_reject_fence,
        )

    # Test 3c: Transactional fencing_guard blocks specification_generation
    with pytest.raises(RuntimeError, match="Fencing token rejected"):
        svc.generate_specification(
            project_key=key,
            actor_id=actor,
            fencing_guard=_reject_fence,
        )

    # Test 4a: Generate questions on v1, then re-extract v2 -> answering v1 question must fail
    q_resp = svc.list_or_generate_questions(project_key=key, actor_id=actor)
    questions_v1 = q_resp.get("questions") or []
    an2 = svc.run_extraction(project_key=key, actor_id=actor)
    assert an2["analysis_version"] > an1["analysis_version"]

    if questions_v1:
        with pytest.raises(ValueError, match="older analysis version"):
            svc.answer_question(
                project_key=key,
                question_key=questions_v1[0]["question_key"],
                answer_text="Güncel olmayan versiyon cevabı",
                actor_id=actor,
            )

    # Test 4b: Verify query:A:{el_id}, query:B:{el_id}, query:C:{el_id} were marked stale
    with connect_database(isolated_database_settings) as conn:
        repo = PostgresProjectRepository(conn)
        proj = repo.get_project_by_key(key)
        assert proj is not None
        deps = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=proj["id"])}
        for rep_letter in ("A", "B", "C"):
            assert deps[f"query:{rep_letter}:{el_id}"]["stale"] is True

    # Test 5: LangGraph must NOT treat v1 retrieval as completing retrieval for v2 analysis
    snap2 = TechnicalKnowledgeSnapshot.model_validate(an2["snapshot"], strict=False)
    svc.approve_analysis(project_key=key, snapshot=snap2, actor_id=actor)
    wf_state = svc.advance_workflow_via_langgraph(project_key=key, actor_id=actor)
    stage_statuses = wf_state.get("stage_statuses") or {}
    assert stage_statuses.get("corporate_retrieval") != "completed"
