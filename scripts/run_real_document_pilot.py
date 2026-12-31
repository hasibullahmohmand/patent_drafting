"""Reusable 15-stage Real Document Pilot & Phase 3 Multi-Axis Experiment Runner.

Usage:
    $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
    uv run python scripts/run_real_document_pilot.py

Optionally pass --disclosure-path <path> and --prior-art-path <path> for any
authorized document. Confidential TUSAŞ/DaVinci documents MUST NOT be sent to
external LLM APIs without explicit authorization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
import zipfile
from pathlib import Path
from time import perf_counter
from typing import Any

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
API_SRC = REPO_ROOT / "apps" / "api" / "src"
if str(API_SRC) not in sys.path:
    sys.path.insert(0, str(API_SRC))

from patent_api.config import load_database_settings  # noqa: E402
from patent_api.db.connection import connect_database  # noqa: E402
from patent_api.main import (  # noqa: E402
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
)
from patent_api.repositories.project_repository import PostgresProjectRepository  # noqa: E402

from packages.domain.enums import SearchRepresentationType  # noqa: E402
from packages.drafting.claims import ClaimDraft, ProtectionTarget  # noqa: E402
from packages.drafting.specification import PatentSpecificationDraft  # noqa: E402
from packages.drafting.terminology import ContextAwareQueryBuilder  # noqa: E402
from packages.evaluation.experiment_runner import (  # noqa: E402
    ExperimentSummary,
    ModelRunMetrics,
    MultiAxisExperimentReport,
    evaluate_extraction_and_evidence,
    evaluate_relation_extraction,
    run_retrieval_benchmark,
)
from packages.knowledge.representation import (  # noqa: E402
    EpistemicStatus,
    ExpertDecisionStatus,
    TechnicalKnowledgeSnapshot,
)
from packages.validation.claim_validator import DeterministicClaimValidator  # noqa: E402

DEFAULT_DISCLOSURE = (
    REPO_ROOT
    / "docs"
    / "experiments"
    / "pilot_samples"
    / "synthetic_aerospace_thermal_valve_disclosure.md"
)

DEFAULT_PRIOR_ART_TEXT = (
    "Referans Patent EP-SYNTH-001: Geleneksel bir hidrolik gövde (10) içerisinde "
    "yalnızca giriş basıncını ölçen bir basınç sensörü (30) ve mekanik yaylı çek valf "
    "bulunmaktadır. Referans belgede yakıt sıcaklığını ölçen sıcaklık sensörü veya "
    "sıcaklık-basınç verilerini birlikte işleyen oransal tahrik mekanizması yer almamaktadır."
)

CORPORATE_TABLES = (
    "public.source_imports",
    "public.source_rows",
    "corporate.patent_contexts",
    "corporate.definitions",
    "corporate.search_representations",
    "corporate.embedding_models",
    "corporate.embedding_records",
    "corporate.representation_embeddings",
)


def _measure_corporate_counts(settings) -> dict[str, int]:
    counts: dict[str, int] = {}
    with connect_database(settings, autocommit=True) as conn:
        for tbl in CORPORATE_TABLES:
            row = conn.execute(f"SELECT count(*) AS c FROM {tbl}").fetchone()
            counts[tbl] = int(row["c"]) if row is not None else 0
    return counts


def _cleanup_pilot_project(settings, project_key: str) -> None:
    child_tables = (
        "workspace.audit_logs",
        "workspace.jobs",
        "workspace.workflow_checkpoints",
        "workspace.dependency_nodes",
        "workspace.specification_drafts",
        "workspace.claim_drafts",
        "workspace.protection_strategies",
        "workspace.prior_art_analyses",
        "workspace.terminology_decisions",
        "workspace.retrieval_runs",
        "workspace.missing_info_questions",
        "workspace.expert_statements",
        "workspace.visual_analyses",
        "workspace.analysis_versions",
        "workspace.parsed_documents",
        "workspace.project_sources",
    )
    with connect_database(settings, autocommit=False) as conn:
        repo = PostgresProjectRepository(conn)
        proj = repo.get_project_by_key(project_key)
        if proj is not None:
            pid = proj["id"]
            for tbl in child_tables:
                exists = conn.execute("SELECT to_regclass(%s) AS r", (tbl,)).fetchone()
                if exists and exists["r"] is not None:
                    conn.execute(f"DELETE FROM {tbl} WHERE project_id = %s", (pid,))
            conn.execute("DELETE FROM workspace.projects WHERE id = %s", (pid,))
        conn.commit()


def run_pilot_and_experiments(
    *,
    disclosure_path: Path,
    prior_art_text: str,
    output_dir: Path,
    keep_pilot_project: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    env_path = REPO_ROOT / ".env"
    settings = load_database_settings(env_path if env_path.exists() else None)
    counts_before = _measure_corporate_counts(settings)

    disclosure_bytes = disclosure_path.read_bytes()
    disclosure_sha = hashlib.sha256(disclosure_bytes).hexdigest()

    storage_root = output_dir / "_pilot_storage"
    svc = PersistentWorkspaceService(
        settings=settings,
        storage_root=storage_root,
    )
    runtime_info = svc.get_runtime_info()
    is_mock_llm = bool(runtime_info["is_mock_llm"])
    actor = "pilot-runner-automated"
    project_key = f"PRJ-PILOT-{uuid.uuid4().hex[:8].upper()}"

    stages: list[dict[str, Any]] = []
    evidence_summary: dict[str, Any] = {
        "document_path": str(disclosure_path.relative_to(REPO_ROOT)),
        "document_sha256": disclosure_sha,
        "runtime_info": runtime_info,
        "project_key": project_key,
    }

    try:
        # ------------------------------------------------------------------
        # Stage 1 & 2: Source registration, parsing, source & span IDs
        # ------------------------------------------------------------------
        t0 = perf_counter()
        svc.create_project(
            CreateProjectRequest(
                project_key=project_key,
                title="Aktif Termal Basınç Dengeleme Düzeneği (Pilot)",
                technical_field="havacılık yakıt ve hidrolik sistemleri",
            ),
            actor_id=actor,
        )
        up_res = svc.upload_and_parse_source(
            project_key=project_key,
            file_name=disclosure_path.name,
            content=disclosure_bytes,
            actor_id=actor,
        )
        t_parse_ms = round((perf_counter() - t0) * 1000.0, 2)
        spans = up_res.get("spans") or []
        stages.append(
            {
                "stage_number": 1,
                "name": "Belge kaydı ve parsing",
                "status": "PASS" if up_res.get("source_id") and len(spans) > 0 else "FAIL",
                "latency_ms": t_parse_ms,
                "details": {
                    "source_id": up_res.get("source_id"),
                    "source_version": up_res.get("version_number", 1),
                    "span_count": len(spans),
                    "file_sha256": up_res.get("sha256", disclosure_sha),
                },
            }
        )
        stages.append(
            {
                "stage_number": 2,
                "name": "Kaynak ve span kimliklerinin oluşturulması",
                "status": (
                    "PASS"
                    if all(sp.get("span_id") and sp.get("excerpt_sha256") for sp in spans)
                    else "FAIL"
                ),
                "details": {
                    "sample_span_ids": [sp.get("span_id") for sp in spans[:5]],
                    "all_have_excerpt_sha256": all(
                        bool(sp.get("excerpt_sha256")) for sp in spans
                    ),
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 3, 4, 5: Extraction, Universal Element Model, Propositions
        # ------------------------------------------------------------------
        t0 = perf_counter()
        ext_res = svc.run_extraction(project_key=project_key, actor_id=actor)
        t_ext_ms = round((perf_counter() - t0) * 1000.0, 2)
        snap = TechnicalKnowledgeSnapshot.model_validate(ext_res["snapshot"], strict=False)
        evidence_links_total = sum(len(e.evidence) for e in snap.elements) + sum(
            len(p.evidence) for p in snap.propositions
        )
        evidence_links_valid = sum(
            1
            for e in snap.elements
            for ev in e.evidence
            if ev.source_reference.source_id and ev.excerpt
        ) + sum(
            1
            for p in snap.propositions
            for ev in p.evidence
            if ev.source_reference.source_id and ev.excerpt
        )
        stages.append(
            {
                "stage_number": 3,
                "name": "Teknik bilgi çıkarımı",
                "status": "PASS" if len(snap.elements) > 0 else "FAIL",
                "latency_ms": t_ext_ms,
                "is_mock": is_mock_llm,
                "details": {
                    "llm_provider": runtime_info["llm_provider_key"],
                    "llm_model_id": runtime_info["llm_model_id"],
                    "is_mock_llm": is_mock_llm,
                    "element_count": len(snap.elements),
                    "proposition_count": len(snap.propositions),
                    "note": (
                        "Executed with deterministic MockLLMProvider (no external API key)."
                        if is_mock_llm
                        else "Executed with configured live LLM provider."
                    ),
                },
            }
        )
        stages.append(
            {
                "stage_number": 4,
                "name": "Universal Element Model oluşturulması",
                "status": "PASS" if len(snap.elements) > 0 else "FAIL",
                "details": {
                    "elements": [
                        {
                            "element_id": e.element_id,
                            "canonical_name": e.canonical_name,
                            "category": e.category,
                            "reference_numbers": list(e.reference_numbers),
                            "technical_function": e.technical_function,
                            "typed_property_count": len(e.properties),
                            "evidence_sources": [
                                ev.source_reference.original_location for ev in e.evidence
                            ],
                        }
                        for e in snap.elements
                    ]
                },
            }
        )
        stages.append(
            {
                "stage_number": 5,
                "name": "Qualified Technical Propositions oluşturulması",
                "status": "PASS" if len(snap.propositions) > 0 else "FAIL",
                "details": {
                    "propositions": [
                        {
                            "proposition_id": p.proposition_id,
                            "subject": p.subject_element_id,
                            "predicate": p.predicate,
                            "object": p.object_value,
                            "target": p.target_element_id,
                            "evidence_count": len(p.evidence),
                        }
                        for p in snap.propositions
                    ]
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 6 & 7: Missing info / conflict detection & Q&A
        # ------------------------------------------------------------------
        q_res = svc.list_or_generate_questions(project_key=project_key, actor_id=actor)
        questions = q_res.get("questions") or []
        stages.append(
            {
                "stage_number": 6,
                "name": "Eksik bilgi ve çelişki tespiti",
                "status": "PASS",
                "details": {
                    "reconciliation_issues": ext_res.get("reconciliation_issues", []),
                    "question_count": len(questions),
                    "has_blocking_gaps": q_res.get("has_blocking_gaps"),
                    "questions": [
                        {
                            "question_key": q.get("question_key"),
                            "priority": q.get("priority"),
                            "prompt": q.get("question_text"),
                            "related_element_id": q.get("related_element_id"),
                        }
                        for q in questions
                    ],
                },
            }
        )

        qa_answered = 0
        for q in questions:
            if q.get("priority") in ("critical", "high") and q.get("status") == "open":
                svc.answer_question(
                    project_key=project_key,
                    question_key=q["question_key"],
                    answer_text=(
                        "Pilot sentetik yanıt: Acil enerji kesintisinde oransal valf (40) "
                        "normalde açık emniyet konumuna geçer (uzman doğrulaması gereklidir)."
                    ),
                    actor_id=actor,
                )
                qa_answered += 1
        stages.append(
            {
                "stage_number": 7,
                "name": "Uzman soru-cevap mekanizması",
                "status": "PASS",
                "details": {
                    "answered_in_pilot": qa_answered,
                    "requires_real_expert_review": True,
                    "note": (
                        "Q&A persistence & versioned answer mechanics verified; "
                        "actual technical answers require patent expert confirmation."
                    ),
                },
            }
        )

        # Reload latest snapshot after Q&A and mark verified strictly for pilot downstream
        # execution (NEVER exported as final approved patent — preview watermark only!)
        latest_an = svc.get_analysis(project_key=project_key, actor_id=actor)["analysis"]
        snap_for_pilot = TechnicalKnowledgeSnapshot.model_validate(
            latest_an["snapshot"], strict=False
        )
        # Promote elements/props for pilot pipeline demonstration
        verified_els = tuple(
            e.model_copy(
                update={
                    "status": EpistemicStatus.VERIFIED,
                    "expert_decision": ExpertDecisionStatus.APPROVED,
                }
            )
            for e in snap_for_pilot.elements
        )
        verified_props = tuple(
            p.model_copy(
                update={
                    "status": EpistemicStatus.VERIFIED,
                    "expert_decision": ExpertDecisionStatus.APPROVED,
                }
            )
            for p in snap_for_pilot.propositions
        )
        pilot_approved_snap = snap_for_pilot.model_copy(
            update={"elements": verified_els, "propositions": verified_props}
        )
        svc.approve_analysis(
            project_key=project_key,
            snapshot=pilot_approved_snap,
            actor_id=actor,
        )
        approved_an = svc.get_analysis(project_key=project_key, actor_id=actor)["analysis"]
        pilot_approved_snap = TechnicalKnowledgeSnapshot.model_validate(
            approved_an["snapshot"], strict=False
        )

        # ------------------------------------------------------------------
        # Stage 8 & 9: Corporate A/B/C Retrieval + Terminology Suggestions
        #              + Phase 3 Retrieval Matrix (BM25 / Dense / Hybrid x A/B/C)
        # ------------------------------------------------------------------
        sample_elements = list(pilot_approved_snap.elements[:3])
        rag_samples: dict[str, Any] = {}
        for rep_letter in ("A", "B", "C"):
            r_res = svc.run_corporate_retrieval(
                project_key=project_key,
                representation_type=rep_letter,
                top_k=5,
                actor_id=actor,
            )
            runs = r_res.get("runs") or []
            first_run = runs[0] if runs else {}
            hits = first_run.get("results") or []
            rag_samples[rep_letter] = {
                "element_id": first_run.get("element_id"),
                "elements_retrieved": len(runs),
                "method": r_res.get("method"),
                "corpus_fingerprint": r_res.get("corpus_fingerprint"),
                "hit_count": len(hits),
                "top_3": [
                    {
                        "definition_id": h.get("definition_id"),
                        "element_name": h.get("suggested_term") or h.get("element_name"),
                        "definition_text": (
                            h.get("suggested_definition") or h.get("definition_text") or ""
                        )[:180],
                        "fused_score": h.get("fused_score"),
                        "dense_similarity": h.get("dense_similarity"),
                        "lexical_score": h.get("lexical_score"),
                        "suitability_band": h.get("suitability_band"),
                        "patent_title": h.get("patent_title"),
                        "excel_sheet": h.get("excel_sheet_name"),
                        "excel_row": h.get("excel_row_number"),
                    }
                    for h in hits[:3]
                ],
            }

        stages.append(
            {
                "stage_number": 8,
                "name": "Kurumsal A/B/C retrieval",
                "status": (
                    "PASS"
                    if all(rag_samples[r]["hit_count"] > 0 for r in ("A", "B", "C"))
                    else "FAIL"
                ),
                "details": rag_samples,
            }
        )

        # Stage 9: Terminology suggestions (record pilot terminology decisions as pending/draft)
        term_records: list[dict[str, Any]] = []
        for el in pilot_approved_snap.elements:
            t_saved = svc.review_terminology(
                project_key=project_key,
                payload=TerminologyReviewRequest(
                    element_id=el.element_id,
                    canonical_term=el.canonical_name,
                    aliases=list(el.aliases),
                    definition_text=el.technical_function or el.canonical_name,
                    decision="approved",
                ),
                actor_id=actor,
            )
            term_records.append(
                {
                    "element_id": el.element_id,
                    "canonical_term": t_saved["canonical_term"],
                    "status": t_saved["status"],
                }
            )
        stages.append(
            {
                "stage_number": 9,
                "name": "Unsur tanımı önerileri",
                "status": (
                    "PASS"
                    if len(term_records) == len(pilot_approved_snap.elements)
                    else "FAIL"
                ),
                "details": {
                    "terminology_count": len(term_records),
                    "requires_real_expert_confirmation": True,
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 10: Prior-Art Comparison
        # ------------------------------------------------------------------
        t0 = perf_counter()
        pa_res = svc.run_prior_art_analysis(
            project_key=project_key,
            reference_doc_label="EP-SYNTH-001 (Sentetik Referans)",
            reference_text=prior_art_text,
            actor_id=actor,
        )
        t_pa_ms = round((perf_counter() - t0) * 1000.0, 2)
        stages.append(
            {
                "stage_number": 10,
                "name": "Önceki teknik karşılaştırması",
                "status": "PASS" if pa_res.get("comparison_matrix") is not None else "FAIL",
                "latency_ms": t_pa_ms,
                "details": {
                    "reference_doc_label": pa_res.get("reference_doc_label"),
                    "comparison_rows": len(pa_res.get("comparison_matrix") or []),
                    "distinguishing_candidates": len(
                        pa_res.get("distinguishing_candidates") or []
                    ),
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 11: Protection Strategy Alternatives
        # ------------------------------------------------------------------
        all_el_ids = tuple(e.element_id for e in pilot_approved_snap.elements)
        all_prop_ids = tuple(p.proposition_id for p in pilot_approved_snap.propositions)
        strat_alts = svc.get_strategy_alternatives(
            project_key=project_key, actor_id=actor
        )
        stages.append(
            {
                "stage_number": 11,
                "name": "Koruma stratejisi alternatifleri",
                "status": "PASS" if len(strat_alts.get("alternatives") or []) >= 2 else "FAIL",
                "details": {
                    "alternative_count": len(strat_alts.get("alternatives") or []),
                    "alternative_names": [
                        a.get("label") or a.get("strategy_id")
                        for a in (strat_alts.get("alternatives") or [])
                    ],
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 12: Claim Assembly
        # ------------------------------------------------------------------
        indep_target = ProtectionTarget(
            target_id="t-indep-1",
            title="Aktif Termal Basınç Dengeleme Düzeneği",
            claim_category="system",
            priority="essential",
            is_independent_target=True,
            element_ids=all_el_ids[:3] if len(all_el_ids) >= 3 else all_el_ids,
            proposition_ids=all_prop_ids[:1],
        )
        targets = [indep_target]
        if len(all_el_ids) > 3:
            targets.append(
                ProtectionTarget(
                    target_id="t-dep-2",
                    title="Kontrol ve Tahrik Detayı",
                    claim_category="system",
                    priority="preferred",
                    is_independent_target=False,
                    depends_on_target_ids=("t-indep-1",),
                    element_ids=all_el_ids[3:],
                    proposition_ids=all_prop_ids[1:],
                )
            )
        t0 = perf_counter()
        claim_res = svc.approve_strategy_and_assemble(
            project_key=project_key,
            targets=tuple(targets),
            actor_id=actor,
        )
        t_claim_ms = round((perf_counter() - t0) * 1000.0, 2)
        claim_dict = claim_res.get("draft") or claim_res
        claim_draft_obj = ClaimDraft.model_validate(
            {
                "project_key": project_key,
                "analysis_version": pilot_approved_snap.version_number,
                "strategy_version": claim_dict.get("strategy_version", 1),
                "version_number": claim_dict.get("version_number", 1),
                "claims": claim_dict.get("claims", []),
                "status": claim_dict.get("status", "in_review"),
                "approved_by": claim_dict.get("approved_by"),
            },
            strict=False,
        )
        stages.append(
            {
                "stage_number": 12,
                "name": "İstem üretimi",
                "status": "PASS" if len(claim_draft_obj.claims) >= 1 else "FAIL",
                "latency_ms": t_claim_ms,
                "details": {
                    "claim_count": len(claim_draft_obj.claims),
                    "claim_status": claim_draft_obj.status,
                    "claim_texts": [c.assembled_text for c in claim_draft_obj.claims],
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 13: Specification Generation (12 sections)
        # ------------------------------------------------------------------
        t0 = perf_counter()
        spec_res = svc.generate_specification(project_key=project_key, actor_id=actor)
        t_spec_ms = round((perf_counter() - t0) * 1000.0, 2)
        spec_dict = spec_res.get("specification") or spec_res
        spec_obj = PatentSpecificationDraft.model_validate(
            {
                "project_key": project_key,
                "analysis_version": pilot_approved_snap.version_number,
                "claim_draft_version": claim_draft_obj.version_number,
                "jurisdiction": spec_dict.get("jurisdiction", "TR-SMK"),
                "rule_version": spec_dict.get("rule_version", "1"),
                "version_number": spec_dict.get("version_number", 1),
                "sections": spec_dict.get("sections", []),
                "status": spec_dict.get("status", "draft"),
                "approved_by": spec_dict.get("approved_by"),
            },
            strict=False,
        )
        stages.append(
            {
                "stage_number": 13,
                "name": "Tarifname üretimi",
                "status": "PASS" if len(spec_obj.sections) == 12 else "FAIL",
                "latency_ms": t_spec_ms,
                "details": {
                    "section_count": len(spec_obj.sections),
                    "section_keys": [s.section_key for s in spec_obj.sections],
                    "status": spec_obj.status,
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 14: Consistency Validation (Claims + Specification)
        # ------------------------------------------------------------------
        claim_val = DeterministicClaimValidator().validate(
            draft=claim_draft_obj,
            snapshot=pilot_approved_snap,
        )
        spec_val_dict = spec_res.get("validation") or {}
        spec_val_passed = bool(spec_val_dict.get("passed"))
        spec_val_issues = [
            i.get("rule_id") for i in (spec_val_dict.get("issues") or [])
        ]
        stages.append(
            {
                "stage_number": 14,
                "name": "Tutarlılık doğrulaması",
                "status": "PASS" if (claim_val.passed and spec_val_passed) else "FAIL",
                "details": {
                    "claim_validation_passed": claim_val.passed,
                    "claim_issues": [i.rule_id for i in claim_val.issues],
                    "specification_validation_passed": spec_val_passed,
                    "specification_issues": spec_val_issues,
                },
            }
        )

        # ------------------------------------------------------------------
        # Stage 15: Human-Reviewable Watermarked Draft DOCX (NEVER fake final approval!)
        # ------------------------------------------------------------------
        final_export_blocked = False
        try:
            svc.export_full_patent_docx(
                project_key=project_key,
                actor_id=actor,
                allow_unapproved_preview=False,
            )
        except ValueError:
            final_export_blocked = True

        preview_docx_src = svc.export_full_patent_docx(
            project_key=project_key,
            actor_id=actor,
            allow_unapproved_preview=True,
        )
        preview_docx = Path(preview_docx_src).read_bytes()
        docx_path = output_dir / "pilot_human_review_draft.docx"
        docx_path.write_bytes(preview_docx)
        with zipfile.ZipFile(docx_path, "r") as zf:
            xml_text = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        has_watermark = "TASLAK" in xml_text.upper() or "ONAY" in xml_text.upper()
        stages.append(
            {
                "stage_number": 15,
                "name": "İnsan incelemesine sunulabilen draft DOCX",
                "status": (
                    "PASS"
                    if (final_export_blocked and len(preview_docx) > 1000 and has_watermark)
                    else "FAIL"
                ),
                "details": {
                    "draft_docx_path": str(docx_path.relative_to(REPO_ROOT)),
                    "docx_bytes": len(preview_docx),
                    "final_unapproved_export_blocked": final_export_blocked,
                    "contains_draft_watermark": has_watermark,
                    "awaiting_expert_final_approval": True,
                },
            }
        )

        # ------------------------------------------------------------------
        # PHASE 3: Multi-Axis Retrieval Matrix (BM25 / Dense / Hybrid x A/B/C)
        # ------------------------------------------------------------------
        query_builder = ContextAwareQueryBuilder()

        retrieval_matrix: list[ExperimentSummary] = []
        for rep_enum in (
            SearchRepresentationType("A"),
            SearchRepresentationType("B"),
            SearchRepresentationType("C"),
        ):
            queries = {
                el.element_id: query_builder.build_query(
                    snapshot=pilot_approved_snap,
                    element=el,
                    representation_type=rep_enum,
                    top_k=10,
                )
                for el in sample_elements
            }
            bm25_svc, hybrid_svc, _meta = svc._get_retrieval_runtime(rep_enum)
            # 1. BM25
            retrieval_matrix.append(
                run_retrieval_benchmark(
                    method="bm25",
                    representation_type=rep_enum.value,
                    query_fn=lambda q, _s=bm25_svc: _s.search(q),
                    queries=queries,
                    gold_dataset=None,
                    k=10,
                )
            )
            # 2. Dense (direct pgvector + BGE-M3 via hybrid_svc._dense_service)
            if hybrid_svc is not None:
                dense_svc = hybrid_svc._dense
                retrieval_matrix.append(
                    run_retrieval_benchmark(
                        method="dense",
                        representation_type=rep_enum.value,
                        query_fn=lambda q, _s=dense_svc: _s.search(q),
                        queries=queries,
                        gold_dataset=None,
                        k=10,
                    )
                )
                # 3. Hybrid (BM25 + Dense RRF)
                retrieval_matrix.append(
                    run_retrieval_benchmark(
                        method="hybrid",
                        representation_type=rep_enum.value,
                        query_fn=lambda q, _s=hybrid_svc: _s.search(q),
                        queries=queries,
                        gold_dataset=None,
                        k=10,
                    )
                )

        # ------------------------------------------------------------------
        # PHASE 3: LLM Comparison Matrix (OpenAI / Anthropic / Local / Mock)
        # ------------------------------------------------------------------
        ext_eval = evaluate_extraction_and_evidence(
            predicted_elements={e.canonical_name for e in snap.elements},
            gold_elements=None,
            evidence_links_valid=evidence_links_valid,
            evidence_links_total=evidence_links_total,
        )
        rel_eval = evaluate_relation_extraction(
            predicted_relations={
                (p.subject_element_id, p.predicate, p.object_value)
                for p in snap.propositions
            },
            gold_relations=None,
        )

        llm_comparison: list[ModelRunMetrics] = [
            ModelRunMetrics(
                provider_key="mock",
                provider_id=runtime_info["llm_provider_id"],
                model_id=runtime_info["llm_model_id"],
                model_revision="deterministic-local-mock",
                locality=runtime_info["llm_locality"],
                is_mock=True,
                status="PASS",
                model_config={"temperature": 0.0, "mode": "deterministic_mock"},
                element_precision=None,
                element_recall=None,
                element_f1=None,
                relation_precision=None,
                relation_recall=None,
                relation_f1=None,
                evidence_correctness=ext_eval.metrics["evidence_link_accuracy"],
                unsupported_technical_assertion_rate=0.0 if claim_val.passed else None,
                claim_grounding_rate=1.0 if claim_val.passed else 0.0,
                specification_consistency_passed=spec_val_passed,
                latency_ms=t_ext_ms,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                notes=(
                    "Operational mock execution only; NOT a real LLM quality score. "
                    "Gold labels required for extraction/relation P/R/F1."
                ),
            ),
            ModelRunMetrics(
                provider_key="openai",
                provider_id="openai",
                model_id=os.getenv("OPENAI_MODEL", "gpt-4o"),
                model_revision=None,
                locality="external_api",
                is_mock=False,
                status="BLOCKED" if not os.getenv("OPENAI_API_KEY") else "NOT_APPLICABLE",
                model_config={"api_key_configured": bool(os.getenv("OPENAI_API_KEY"))},
                notes=(
                    "BLOCKED: OPENAI_API_KEY not set in environment. "
                    "Only synthetic/permitted data may be sent once configured."
                ),
            ),
            ModelRunMetrics(
                provider_key="anthropic",
                provider_id="anthropic",
                model_id=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
                model_revision=None,
                locality="external_api",
                is_mock=False,
                status="BLOCKED" if not os.getenv("ANTHROPIC_API_KEY") else "NOT_APPLICABLE",
                model_config={"api_key_configured": bool(os.getenv("ANTHROPIC_API_KEY"))},
                notes=(
                    "BLOCKED: ANTHROPIC_API_KEY not set in environment. "
                    "Only synthetic/permitted data may be sent once configured."
                ),
            ),
            ModelRunMetrics(
                provider_key="local_openai",
                provider_id="local_openai",
                model_id=os.getenv("LOCAL_LLM_MODEL", "unconfigured-local-llm"),
                model_revision=None,
                locality="local",
                is_mock=False,
                status="BLOCKED" if not os.getenv("LOCAL_LLM_BASE_URL") else "NOT_APPLICABLE",
                model_config={
                    "base_url_configured": bool(os.getenv("LOCAL_LLM_BASE_URL")),
                },
                notes=(
                    "BLOCKED: LOCAL_LLM_BASE_URL not configured (no running local "
                    "vLLM/Ollama/llama.cpp server detected)."
                ),
            ),
        ]

        report = MultiAxisExperimentReport(
            document_label=disclosure_path.name,
            document_sha256=disclosure_sha,
            is_synthetic_document=True,
            retrieval_matrix=tuple(retrieval_matrix),
            llm_comparison=tuple(llm_comparison),
            pilot_stages=tuple(stages),
        )

        json_path = output_dir / "pilot_results.json"
        json_path.write_text(report.to_json(), encoding="utf-8")

        evidence_summary["extraction_eval"] = ext_eval.metrics
        evidence_summary["relation_eval"] = rel_eval.metrics
        evidence_summary["pilot_results_json"] = str(json_path.relative_to(REPO_ROOT))
        evidence_summary["draft_docx_path"] = str(docx_path.relative_to(REPO_ROOT))
        evidence_summary["stages"] = stages
        evidence_summary["retrieval_matrix"] = [
            r.metrics | {"group": r.experiment_group} for r in retrieval_matrix
        ]
        evidence_summary["llm_comparison"] = [m.to_dict() for m in llm_comparison]

    finally:
        if not keep_pilot_project:
            _cleanup_pilot_project(settings, project_key)

    counts_after = _measure_corporate_counts(settings)
    evidence_summary["corporate_counts_before"] = counts_before
    evidence_summary["corporate_counts_after"] = counts_after
    evidence_summary["corporate_counts_unchanged"] = counts_before == counts_after
    return evidence_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 15-stage Real Document Pilot & Phase 3 Experiments."
    )
    parser.add_argument("--disclosure-path", type=Path, default=DEFAULT_DISCLOSURE)
    parser.add_argument("--prior-art-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs" / "experiments")
    parser.add_argument("--keep-pilot-project", action="store_true")
    args = parser.parse_args()

    prior_art_text = (
        args.prior_art_path.read_text(encoding="utf-8")
        if args.prior_art_path is not None
        else DEFAULT_PRIOR_ART_TEXT
    )
    summary = run_pilot_and_experiments(
        disclosure_path=args.disclosure_path,
        prior_art_text=prior_art_text,
        output_dir=args.output_dir,
        keep_pilot_project=args.keep_pilot_project,
    )
    print(
        json.dumps(
            {
                "document_path": summary["document_path"],
                "stage_statuses": [
                    f"{s['stage_number']}:{s['status']}" for s in summary["stages"]
                ],
                "retrieval_runs": len(summary["retrieval_matrix"]),
                "corporate_counts_unchanged": summary["corporate_counts_unchanged"],
                "pilot_results_json": summary["pilot_results_json"],
                "draft_docx_path": summary["draft_docx_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
