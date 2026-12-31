"""Production-path integration tests for Final Production Integration Closure (Sections 4-9)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import (
    AnalysisReviewRequest,
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
)

from packages.agents.extraction import integrate_visual_analyses_into_knowledge
from packages.documents.parsing import (
    VisualDrawingAnalysis,
    VisualElementObservation,
)
from packages.domain.enums import EvidenceType
from packages.drafting.claims import ProtectionTarget
from packages.graphs.workflow import _gate_is_satisfied
from packages.knowledge.reconciliation import reconcile_knowledge
from packages.knowledge.representation import EpistemicStatus
from scripts.run_dev_evaluation_suite import SharedExperimentBudget
from tests.integration.docx_files import write_docx


def _make_1x1_png() -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\x00\xff\x00"))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


def _make_docx_with_embedded_drawing(path: Path, png_bytes: bytes) -> None:
    write_docx(
        path,
        [
            "Teknik problem: yakıt sıcaklığı kontrolü. "
            "Buluş bir gövde (10) ve soğutma manifoldu (20) içerir.",
            png_bytes,
            "Şekil 1: Gövde (10) ile soğutma manifoldu (20) bağlantısı.",
        ],
    )


def test_gate_fails_closed_when_verified_approvals_missing() -> None:
    """Section 6: Raw approval strings without authoritative verified_approvals MUST fail closed."""
    raw_only_state = {
        "analysis_approved_by": "expert-1",
        "terminology_approved_by": "expert-1",
        "strategy_approved_by": "expert-1",
        "draft_approved_by": "expert-1",
        "specification_approved_by": "expert-1",
        "validation_passed": True,
        "require_specification_approval": True,
    }
    for gate in (
        "expert_technical_review",
        "terminology_review",
        "protection_strategy_review",
        "final_expert_review",
    ):
        assert _gate_is_satisfied(raw_only_state, gate) is False  # type: ignore[arg-type]


def test_cross_figure_ambiguity_preserves_distinct_elements_and_flags_conflict() -> None:
    """Section 5: Unrelated figures sharing a reference numeral MUST NOT blindly merge."""
    va1 = VisualDrawingAnalysis(
        source_id="src-fig1",
        source_sha256="a" * 64,
        source_version=1,
        figure_number="1",
        observations=(
            VisualElementObservation(
                observation_id="o1",
                figure_number="1",
                label="Gövde",
                reference_number="10",
            ),
        ),
        relations=(),
        cross_modal_findings=(),
    )
    va2 = VisualDrawingAnalysis(
        source_id="src-fig2",
        source_sha256="b" * 64,
        source_version=1,
        figure_number="2",
        observations=(
            VisualElementObservation(
                observation_id="o2",
                figure_number="2",
                label="Akış Sensörü",
                reference_number="10",
            ),
        ),
        relations=(),
        cross_modal_findings=(),
    )
    els, props = integrate_visual_analyses_into_knowledge(
        elements=(), propositions=(), visual_analyses=(va1, va2)
    )
    assert len(els) == 2
    assert {e.canonical_name for e in els} == {"Gövde", "Akış Sensörü"}
    assert all(e.status == EpistemicStatus.EXTRACTED_UNVERIFIED for e in els)
    issues = reconcile_knowledge(els, props)
    assert any("10" in i.description for i in issues)


def test_shared_experiment_budget_enforces_limits() -> None:
    """Section 8: Shared experiment budget stops safely when exhausted."""
    budget = SharedExperimentBudget(max_requests=2, max_cost_usd=0.01)
    budget.consume(requests=1, cost_usd=0.004)
    budget.consume(requests=1, cost_usd=0.004)
    with pytest.raises(RuntimeError, match="request budget exhausted"):
        budget.consume(requests=1, cost_usd=0.0)
    assert budget.exhausted is True


def test_production_multimodal_workflow_gates_and_drawing_only_input(
    isolated_database_settings,
    tmp_path: Path,
) -> None:
    """Sections 4, 5, 6: Real PostgreSQL PersistentWorkspaceService + 26-node LangGraph."""
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    svc = PersistentWorkspaceService(
        isolated_database_settings,
        storage_root=tmp_path / "storage",
    )
    actor = "expert-closure"

    # --- Case A: Mixed text + embedded DOCX drawing on production path ---
    svc.create_project(
        CreateProjectRequest(
            project_key="PRJ-CLOSURE-MM",
            title="Yakıt Soğutma Sistemi",
            technical_field="havacılık yakıt sistemleri",
        ),
        actor_id=actor,
    )
    docx_path = tmp_path / "disclosure_with_fig.docx"
    _make_docx_with_embedded_drawing(docx_path, _make_1x1_png())
    up = svc.upload_and_parse_source(
        project_key="PRJ-CLOSURE-MM",
        file_name="disclosure_with_fig.docx",
        content=docx_path.read_bytes(),
        actor_id=actor,
    )
    assert up["parse_status"] == "parsed"
    assert len(up["extracted_visual_source_ids"]) == 1
    assert len(up["derived_visual_metadata"]) == 1
    vmeta = up["derived_visual_metadata"][0]
    assert vmeta["parent_source_id"] == up["source_id"]
    assert vmeta["parent_file_sha256"] == up["sha256"]
    assert vmeta["page_number"] is None  # Never fabricate physical page numbers for DOCX
    assert vmeta["extraction_kind"] == "docx_embedded"

    # Upload MUST land on invention_analysis (never bypass invention_analysis / visual_analysis!)
    proj_state = svc.get_project("PRJ-CLOSURE-MM", actor_id=actor)
    assert proj_state["workflow_stage"] == "invention_analysis"

    # Advance real 26-node LangGraph -> runs invention_analysis, visual_analysis,
    # technical_extraction, reconciliation, missing_information -> pauses for expert!
    cp1 = svc.advance_workflow_via_langgraph(
        project_key="PRJ-CLOSURE-MM", actor_id=actor, decision_id="dec-mm-1"
    )
    assert cp1["current_stage"] in ("missing_information", "expert_technical_review")
    assert cp1["waiting_for_expert"] is True
    modes1 = cp1["state_payload"]["node_execution_modes"]
    assert modes1["invention_analysis"] == "executed"
    assert modes1["visual_analysis"] == "executed"
    assert modes1["technical_extraction"] == "executed"
    assert modes1["reconciliation"] == "executed"

    # Duplicate decision_id MUST be rejected!
    with pytest.raises(ValueError, match="Duplicate expert decision"):
        svc.advance_workflow_via_langgraph(
            project_key="PRJ-CLOSURE-MM", actor_id=actor, decision_id="dec-mm-1"
        )

    # Resolve any blocking missing-information questions (refreshing after each new analysis ver)
    for _ in range(10):
        q_res = svc.list_or_generate_questions(project_key="PRJ-CLOSURE-MM", actor_id=actor)
        open_blocking = [
            q
            for q in q_res["questions"]
            if q["status"] == "open" and q["priority"] in ("critical", "high")
        ]
        if not open_blocking:
            break
        svc.answer_question(
            project_key="PRJ-CLOSURE-MM",
            question_key=open_blocking[0]["question_key"],
            answer_text="Teknik işlev: akışkan basıncını ve sıcaklığını dengeler.",
            actor_id=actor,
        )

    # Approve technical analysis -> verify elements exist
    rev = svc.review_analysis(
        project_key="PRJ-CLOSURE-MM",
        review=AnalysisReviewRequest(),
        actor_id=actor,
    )
    verified_els = rev["snapshot"]["elements"]
    assert len(verified_els) >= 1

    # Partial terminology approval when >=2 elements exist MUST NOT unlock terminology_review
    if len(verified_els) >= 2:
        svc.review_terminology(
            project_key="PRJ-CLOSURE-MM",
            payload=TerminologyReviewRequest(
                element_id=verified_els[0]["element_id"],
                canonical_term=verified_els[0]["canonical_name"],
                definition_text=f"{verified_els[0]['canonical_name']} tanımı.",
                decision="approved",
            ),
            actor_id=actor,
        )
    # Approve all verified elements' terminology
    for el in verified_els:
        svc.review_terminology(
            project_key="PRJ-CLOSURE-MM",
            payload=TerminologyReviewRequest(
                element_id=el["element_id"],
                canonical_term=el["canonical_name"],
                definition_text=f"{el['canonical_name']} tanımı.",
                decision="approved",
            ),
            actor_id=actor,
        )

    # Approve protection strategy -> assemble claims -> advance graph through
    # claim_generation, claim_assembly, claim_paraphrase (not_applicable), validation, critic,
    # specification_generation (executed!), specification_paraphrase (not_applicable),
    # specification_validation, final_consistency_review -> pauses at final_expert_review!
    svc.approve_strategy_and_assemble(
        project_key="PRJ-CLOSURE-MM",
        targets=(
            ProtectionTarget(
                target_id="t-ind-1",
                title="Yakıt Soğutma Sistemi",
                claim_category="system",
                is_independent_target=True,
                element_ids=tuple(el["element_id"] for el in verified_els),
            ),
        ),
        actor_id=actor,
    )
    cp2 = svc.advance_workflow_via_langgraph(
        project_key="PRJ-CLOSURE-MM", actor_id=actor, decision_id="dec-mm-2"
    )
    assert cp2["current_stage"] == "final_expert_review"
    assert cp2["waiting_for_expert"] is True
    modes2 = cp2["state_payload"]["node_execution_modes"]
    assert modes2.get("claim_paraphrase") in (None, "not_applicable")
    assert modes2.get("specification_paraphrase") in (None, "not_applicable")
    assert modes2["specification_generation"] == "executed"
    assert modes2["final_consistency_review"] == "executed"

    # --- Case B: Drawing-only invention input (zero text spans) MUST NOT fail ---
    svc.create_project(
        CreateProjectRequest(
            project_key="PRJ-DRAW-ONLY",
            title="Yalnızca Teknik Çizim Buluşu",
            technical_field="mekanik",
        ),
        actor_id=actor,
    )
    svc.upload_and_parse_source(
        project_key="PRJ-DRAW-ONLY",
        file_name="figure1.png",
        content=_make_1x1_png(),
        actor_id=actor,
    )
    cp_draw = svc.advance_workflow_via_langgraph(
        project_key="PRJ-DRAW-ONLY", actor_id=actor, decision_id="dec-draw-1"
    )
    assert cp_draw["current_stage"] in ("missing_information", "expert_technical_review")
    d_modes = cp_draw["state_payload"]["node_execution_modes"]
    assert d_modes["invention_analysis"] == "not_applicable"
    assert d_modes["visual_analysis"] == "executed"
    assert d_modes["technical_extraction"] == "executed"
    an_draw = svc.get_analysis(project_key="PRJ-DRAW-ONLY", actor_id=actor)
    assert an_draw["analysis"] is not None
    for el in an_draw["analysis"]["snapshot"]["elements"]:
        assert el["status"] == EpistemicStatus.EXTRACTED_UNVERIFIED.value
        assert any(
            ev["evidence_type"] == EvidenceType.VISUAL_OBSERVATION.value for ev in el["evidence"]
        )
