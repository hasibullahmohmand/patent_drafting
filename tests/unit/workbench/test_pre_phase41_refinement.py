"""Comprehensive regression tests for Pre-Phase 4.1 per-Unsur retrieval refinement."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import MagicMock

from apps.developer_workbench.services.anti_leakage import SourceIdentityResolution
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.retrieval_service import (
    ELEMENT_ITEM_CACHE_STAGE,
    ElementRetrievalParams,
    WorkbenchRetrievalService,
    _format_rerank_element_text,
)
from apps.developer_workbench.services.session_store import (
    load_saved_session,
    load_session_retrieval_records,
    load_session_selections,
    save_session,
    save_target_retrieval_record,
    save_target_selections,
    validate_selections_anti_leakage,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.domain.retrieval import (
    KNOWLEDGE_AGGREGATION_INPUT_SCHEMA_VERSION,
    RETRIEVAL_SCHEMA_VERSION,
    SelectedHistoricalDefinitionRecord,
    TargetUnsurRef,
    assemble_knowledge_aggregation_input,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
)
from packages.rag.search.bm25 import (
    BM25Document,
    BM25SearchService,
    CONTEXTUAL_BM25_STRATEGY_VERSION,
)
from packages.rag.search.semantic import ElementSearchResult


def _p0485_resolution() -> SourceIdentityResolution:
    return SourceIdentityResolution(
        source_patent_code="P0485",
        source_title="Kelepçe tutucu düzenek",
        source_file_name=None,
        is_completed_case=True,
        excluded_db_patent_ids=(201,),
        total_corpus_patents=352,
        eligible_patents_count=351,
        validation_status="VERIFIED",
    )


def _synthetic_p0485_bm25() -> BM25SearchService:
    """Synthetic Turkish lexical corpus for offline contextual BM25 verification."""
    elem_docs = [
        BM25Document(
            "ELEM_9001",
            9001,
            201,
            "kelepçe tutucu düzenek",
            {
                "element_id": 9001,
                "patent_id": 201,
                "element_name": "kelepçe tutucu düzenek",
                "patent_code": "P0485",
                "title": "SOURCE PATENT",
                "all_elements": ["kelepçe tutucu düzenek", "üst kelepçe tutucu"],
                "definitions": [{"definition_id": 90001, "definition": "source leaked def"}],
                "definition_count": 1,
            },
        ),
        BM25Document(
            "ELEM_101",
            101,
            10,
            "kelepçe tutucu düzenek",
            {
                "element_id": 101,
                "patent_id": 10,
                "element_name": "kelepçe tutucu düzenek",
                "patent_code": "P0010",
                "title": "Borulu sabitleme sistemi",
                "all_elements": ["kelepçe", "hidrolik boru", "eyleyici"],
                "definitions": [{"definition_id": 1001, "definition": "Düzenek tanımı."}],
                "definition_count": 1,
            },
        ),
        BM25Document(
            "ELEM_102",
            102,
            20,
            "üst kelepçe tutucu",
            {
                "element_id": 102,
                "patent_id": 20,
                "element_name": "üst kelepçe tutucu",
                "patent_code": "P0020",
                "title": "Üst bağlantı mekanizması",
                "all_elements": ["üst kelepçe", "somun plakası", "eyleyici"],
                "definitions": [{"definition_id": 1002, "definition": "Üst kelepçe tanımı."}],
                "definition_count": 1,
            },
        ),
        BM25Document(
            "ELEM_103",
            103,
            30,
            "alt kelepçe tutucu",
            {
                "element_id": 103,
                "patent_id": 30,
                "element_name": "alt kelepçe tutucu",
                "patent_code": "P0030",
                "title": "Alt bağlantı mekanizması",
                "all_elements": ["alt kelepçe", "somun plakası", "hidrolik boru"],
                "definitions": [{"definition_id": 1003, "definition": "Alt kelepçe tanımı."}],
                "definition_count": 1,
            },
        ),
        BM25Document(
            "ELEM_104",
            104,
            40,
            "hidrolik boru",
            {
                "element_id": 104,
                "patent_id": 40,
                "element_name": "hidrolik boru",
                "patent_code": "P0040",
                "title": "Hidrolik devre",
                "all_elements": ["hidrolik boru", "eyleyici", "somun plakası", "tırnak"],
                "definitions": [{"definition_id": 1004, "definition": "Hidrolik boru tanımı."}],
                "definition_count": 1,
            },
        ),
    ]
    return BM25SearchService.from_records(patent_docs=[], element_docs=elem_docs)


def _sample_analysis() -> InventionAnalysisResult:
    return InventionAnalysisResult(
        invention_summary="Birden fazla hidrolik boruyu tutan kelepçe düzeneği.",
        technical_problem="Titreşim altında boru sabitleme zorluğu.",
        technical_solution="Üst ve alt kelepçe tutucu ve arayüz parçası kombinasyonu.",
        bbf_group_headings_detected=["C. Buluşun Açıklaması"],
    )


def _sample_doc() -> SourceDocument:
    return SourceDocument(
        document_id="P0485-BBF",
        document_type="bbf",
        title="BBF",
        text="Kelepçe tutucu düzenek üst kelepçe tutucu ve alt kelepçe tutucu içerir.",
    )


def _make_approved_element(eid: str, name: str, parent: str | None = None) -> dict:
    return ExtractedElement(
        element_id=eid,
        canonical_name=name,
        element_type="component",
        parent_element_id=parent,
        technical_role=f"{name} görevi",
        evidence=[
            SourceEvidence(
                document_id="P0485-BBF",
                document_type="bbf",
                source_location="C",
                quote="Kelepçe tutucu düzenek üst kelepçe tutucu ve alt kelepçe tutucu içerir.",
            )
        ],
    ).model_dump()


class TestPrePhase41Refinement(unittest.TestCase):
    def test_1_and_2_stable_ids_scope_isolation_and_duplicate_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            bm25 = _synthetic_p0485_bm25()
            svc = WorkbenchRetrievalService(
                cache=cache,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): bm25},
                corpus_snapshot_hash="verified12345678",
            )
            sess_a = WorkbenchSession(session_id="sess-inv-a", source_patent_code="P0485")
            sess_a.approved_elements = [
                _make_approved_element("E01", "Bağlantı elemanı"),
                _make_approved_element("E02", "Bağlantı elemanı"),
            ]
            refs_a = sess_a.approved_element_refs()
            self.assertEqual([r.target_element_id for r in refs_a], ["E01", "E02"])
            self.assertEqual(refs_a[0].invention_scope_id, "sess-inv-a")

            sess_b = WorkbenchSession(session_id="sess-inv-b", source_patent_code="P0257")
            sess_b.approved_elements = [_make_approved_element("E01", "Flanş")]
            self.assertNotEqual(
                refs_a[0].invention_scope_id,
                sess_b.approved_element_refs()[0].invention_scope_id,
            )

            out = svc.run_element_retrieval(
                refs_a,
                all_invention_elements=[r.target_element_name for r in refs_a],
                params=ElementRetrievalParams(retrieval_strategy="bm25"),
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess_a.session_id,
            )
            # Duplicate canonical names MUST NOT collapse into one record!
            self.assertEqual(list(out["per_element_by_id"].keys()), ["E01", "E02"])
            self.assertEqual(out["per_element_by_id"]["E01"]["target_element_name"], "Bağlantı elemanı")
            self.assertEqual(out["per_element_by_id"]["E02"]["target_element_name"], "Bağlantı elemanı")

    def test_3_and_4_incremental_merge_single_multi_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            bm25 = _synthetic_p0485_bm25()
            svc = WorkbenchRetrievalService(
                cache=cache,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): bm25},
                corpus_snapshot_hash="verified12345678",
            )
            sess = WorkbenchSession(session_id="sess-p0485", source_patent_code="P0485")
            sess.approved_elements = [
                _make_approved_element("E01", "Kelepçe tutucu düzenek"),
                _make_approved_element("E02", "Üst kelepçe tutucu", "E01"),
                _make_approved_element("E03", "Alt kelepçe tutucu", "E01"),
                _make_approved_element("E04", "Hidrolik boru", "E01"),
                _make_approved_element("E05", "Eyleyici", "E01"),
                _make_approved_element("E06", "Somun plakası", "E01"),
            ]
            refs = sess.approved_element_refs()
            res_id = _p0485_resolution()

            out1 = svc.run_element_retrieval(
                refs[:3],
                all_invention_elements=sess.approved_element_names(),
                params=ElementRetrievalParams(retrieval_strategy="bm25"),
                resolution=res_id,
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess.session_id,
            )
            sess.merge_element_retrieval_results(out1["per_element_by_id"])
            self.assertEqual(sorted(sess.element_retrieval_results_by_id.keys()), ["E01", "E02", "E03"])

            out2 = svc.run_element_retrieval(
                refs[3:],
                all_invention_elements=sess.approved_element_names(),
                params=ElementRetrievalParams(retrieval_strategy="bm25"),
                resolution=res_id,
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess.session_id,
            )
            sess.merge_element_retrieval_results(out2["per_element_by_id"])
            self.assertEqual(
                sorted(sess.element_retrieval_results_by_id.keys()),
                ["E01", "E02", "E03", "E04", "E05", "E06"],
            )

            # Single-target call keeps all 6 in session!
            out_single = svc.run_element_retrieval(
                [refs[0]],
                all_invention_elements=sess.approved_element_names(),
                params=ElementRetrievalParams(retrieval_strategy="bm25"),
                resolution=res_id,
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess.session_id,
            )
            self.assertTrue(out_single["per_element_by_id"]["E01"]["cache_hit"])
            sess.merge_element_retrieval_results(out_single["per_element_by_id"])
            self.assertEqual(len(sess.element_retrieval_results_by_id), 6)

    def test_5_6_7_per_unsur_cache_invalidation_and_unverified_corpus_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            bm25 = _synthetic_p0485_bm25()
            svc_unverified = WorkbenchRetrievalService(
                cache=cache,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): bm25},
                corpus_snapshot_hash="unknown",
            )
            self.assertFalse(svc_unverified.corpus_snapshot_verified)
            ref_e1 = TargetUnsurRef(
                invention_scope_id="s1",
                target_element_id="E01",
                target_element_name="Kelepçe tutucu düzenek",
            )
            params_name_only = ElementRetrievalParams(
                retrieval_strategy="bm25",
                query_formulation="element_name_only",
                lexical_query_strategy="target_only",
                scope_mode="entire_corpus",
            )
            svc_unverified.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "A"],
                params=params_name_only,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            second_unverified = svc_unverified.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "A"],
                params=params_name_only,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            # Unverified corpus hash MUST NOT silently report a verified cache HIT.
            self.assertFalse(second_unverified["per_element_by_id"]["E01"]["cache_hit"])

            # With verified corpus hash:
            svc = WorkbenchRetrievalService(
                cache=cache,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): bm25},
                corpus_snapshot_hash="abcd1234efgh5678",
            )
            svc.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "A"],
                params=params_name_only,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            # Changing unrelated approved element does NOT invalidate target_only/name_only!
            hit_name_only = svc.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "TOTALLY_CHANGED"],
                params=params_name_only,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            self.assertTrue(hit_name_only["per_element_by_id"]["E01"]["cache_hit"])

            # Contextual BM25 MUST invalidate when shared approved list changes!
            params_ctx = ElementRetrievalParams(
                retrieval_strategy="bm25",
                query_formulation="element_name_only",
                lexical_query_strategy="weighted_target_context",
                scope_mode="entire_corpus",
            )
            svc.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "A"],
                params=params_ctx,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            miss_ctx = svc.run_element_retrieval(
                [ref_e1],
                all_invention_elements=["Kelepçe tutucu düzenek", "Hidrolik boru"],
                params=params_ctx,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
            )
            self.assertFalse(miss_ctx["per_element_by_id"]["E01"]["cache_hit"])

            # Filtered patent scope invalidates ONLY filtered targets, NOT entire_corpus!
            sess = WorkbenchSession(session_id="s-scope", leakage_resolution=_p0485_resolution().to_dict())
            sess.approved_elements = [_make_approved_element("E01", "Kelepçe tutucu düzenek")]
            sess.selected_patent_ids = [10, 20]
            out_global = svc.run_element_retrieval(
                sess.approved_element_refs(),
                all_invention_elements=sess.approved_element_names(),
                params=params_name_only,
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess.session_id,
            )
            sess.merge_element_retrieval_results(out_global["per_element_by_id"])
            sess.selected_patent_ids = [30]
            self.assertFalse(sess.compute_per_element_dependency_status()["E01"]["is_stale"])

            params_manual = ElementRetrievalParams(
                retrieval_strategy="bm25",
                scope_mode="manual_patents",
            )
            out_filtered = svc.run_element_retrieval(
                sess.approved_element_refs(),
                all_invention_elements=sess.approved_element_names(),
                params=params_manual,
                resolution=_p0485_resolution(),
                stage7_selected_ids=[10, 20],
                recorder=ExecutionTraceRecorder(),
                invention_scope_id=sess.session_id,
            )
            sess.merge_element_retrieval_results(out_filtered["per_element_by_id"])
            sess.selected_patent_ids = [30]
            dep = sess.compute_per_element_dependency_status()["E01"]
            self.assertTrue(dep["is_stale"])
            self.assertTrue(any("manual_patents" in r for r in dep["stale_reasons"]))

    def test_8_and_9_contextual_bm25_distinguishes_p0485_targets_and_preserves_baseline(self) -> None:
        bm25 = _synthetic_p0485_bm25()
        all_elems = [
            "Kelepçe tutucu düzenek",
            "Üst kelepçe tutucu",
            "Alt kelepçe tutucu",
            "Hidrolik boru",
            "Eyleyici",
            "Somun plakası",
        ]
        # Baseline target_only matches exact BM25Index.search behavior!
        base_hits = bm25.search_elements("Üst kelepçe tutucu", lexical_strategy="target_only", exclude_patent_ids=[201])
        direct_hits = bm25.element_index.search("Üst kelepçe tutucu", exclude_patent_ids=[201])
        self.assertEqual([h.entity_id for h in base_hits], [h.entity_id for h in direct_hits])
        self.assertEqual([round(h.bm25_score, 8) for h in base_hits], [round(h.bm25_score, 8) for h in direct_hits])

        # Contextual weighted_target_context gives DISTINCT top-1 for E01, E02, E03!
        h_e1 = bm25.search_elements("Kelepçe tutucu düzenek", lexical_strategy="weighted_target_context", patent_elements=all_elems, exclude_patent_ids=[201])
        h_e2 = bm25.search_elements("Üst kelepçe tutucu", lexical_strategy="weighted_target_context", patent_elements=all_elems, exclude_patent_ids=[201])
        h_e3 = bm25.search_elements("Alt kelepçe tutucu", lexical_strategy="weighted_target_context", patent_elements=all_elems, exclude_patent_ids=[201])

        self.assertEqual(h_e1[0].entity_id, 101)
        self.assertEqual(h_e2[0].entity_id, 102)
        self.assertEqual(h_e3[0].entity_id, 103)
        self.assertEqual(h_e1[0].metadata["bm25_strategy_version"], CONTEXTUAL_BM25_STRATEGY_VERSION)
        # require_target_match=True excludes pure-context ELEM_104 ("hidrolik boru")!
        self.assertNotIn(104, [h.entity_id for h in h_e2])
        # Source patent 201 is strictly excluded!
        for hits in (h_e1, h_e2, h_e3):
            self.assertNotIn(201, [h.patent_id for h in hits])

    def test_10_metadata_completeness_and_reranker_missing_warning(self) -> None:
        text_full, missing_full = _format_rerank_element_text(
            {
                "historical_element_name": "mekanik kelepçe",
                "historical_patent_title": "Montaj sistemi",
                "definitions": [{"definition": "Kelepçe tanımı."}],
                "historical_patent_all_elements": ["boru", "kelepçe"],
            },
            "full_context",
        )
        self.assertEqual(missing_full, [])
        self.assertIn("Montaj sistemi", text_full)
        self.assertIn("boru, kelepçe", text_full)

        _, missing_partial = _format_rerank_element_text(
            {"historical_element_name": "mekanik kelepçe", "definitions": []},
            "full_context",
        )
        self.assertIn("definitions", missing_partial)
        self.assertIn("historical_patent_title", missing_partial)
        self.assertIn("historical_patent_all_elements", missing_partial)

        # Semantic candidate preserves all_elements
        sr = ElementSearchResult(1, 101, "kelepçe", "1", 10, "P0010", "f.xlsx", "t", 1001, (), "txt", 0.1, 0.9, all_elements=("boru", "kelepçe"))
        self.assertEqual(sr.all_elements, ("boru", "kelepçe"))

    def test_11_and_12_selection_persistence_and_session_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess = WorkbenchSession(session_id="sess-persist", source_patent_code="P0485")
            sess.approved_elements = [
                _make_approved_element("E01", "Kelepçe tutucu düzenek"),
                _make_approved_element("E02", "Üst kelepçe tutucu", "E01"),
            ]
            sel = SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E01",
                target_element_name="Kelepçe tutucu düzenek",
                historical_definition_id=1001,
                historical_element_id=101,
                historical_element_name="kelepçe tutucu düzenek",
                historical_patent_id=10,
                historical_patent_code="P0010",
                historical_patent_title="Borulu sabitleme sistemi",
                definition_text="Düzenek tanımı.",
                historical_patent_all_elements=["kelepçe", "hidrolik boru"],
                retrieval_run_id="eret-abc",
                config_fingerprint="fp123",
                retrieval_rank=1,
                retrieval_provenance="both",
                scores={"rrf_score": 0.03},
                selection_method="manual",
            ).model_dump()
            # Same definition also allowed on E02 without collision!
            sel2 = {**sel, "target_element_id": "E02", "target_element_name": "Üst kelepçe tutucu", "selection_method": "explicit_top_n"}
            sess.set_target_selections("E01", [sel])
            sess.set_target_selections("E02", [sel2])

            save_target_selections(sess.session_id, sess.selected_historical_definitions_by_id, state_dir=tmp)
            recovered = load_session_selections(sess.session_id, state_dir=tmp)
            self.assertEqual(recovered["E01"][0]["selection_method"], "manual")
            self.assertEqual(recovered["E02"][0]["selection_method"], "explicit_top_n")
            self.assertEqual(recovered["E01"][0]["historical_definition_id"], 1001)
            self.assertEqual(recovered["E02"][0]["historical_definition_id"], 1001)

            sp = save_session(sess, label="p0485_v2", sessions_dir=tmp)
            reloaded = load_saved_session(sp)
            self.assertEqual(reloaded.selected_historical_definitions_by_id["E01"][0]["historical_element_id"], 101)

    def test_13_legacy_v1_migration_unambiguous_and_ambiguous_quarantine(self) -> None:
        v1_data = {
            "session_id": "sess-legacy",
            "schema_version": "workbench_session_v1",
            "approved_elements": [
                _make_approved_element("E01", "Flanş"),
                _make_approved_element("E02", "Cıvata"),
                _make_approved_element("E03", "Cıvata"),
            ],
            "element_retrieval_result": {
                "per_element": {
                    "Flanş": {"final_ranking": [{"element_id": 10}]},
                    "Cıvata": {"final_ranking": [{"element_id": 20}]},
                }
            },
            "selected_historical_definitions": {
                "Flanş": [{"definition_id": 500, "element_id": 10, "element_name": "flanş", "patent_id": 5, "patent_code": "P0005", "definition": "d"}],
                "Cıvata": [{"definition_id": 600, "element_id": 20, "element_name": "cıvata", "patent_id": 6, "patent_code": "P0006", "definition": "d2"}],
            },
        }
        migrated = WorkbenchSession.from_dict(v1_data)
        self.assertIn("E01", migrated.element_retrieval_results_by_id)
        self.assertTrue(migrated.element_retrieval_results_by_id["E01"]["is_stale"])
        self.assertIn("E01", migrated.selected_historical_definitions_by_id)
        self.assertEqual(migrated.selected_historical_definitions_by_id["E01"][0]["historical_definition_id"], 500)
        # Ambiguous "Cıvata" MUST be quarantined, NOT attached to E02 or E03!
        self.assertNotIn("E02", migrated.selected_historical_definitions_by_id)
        self.assertNotIn("E03", migrated.selected_historical_definitions_by_id)
        self.assertIn("Cıvata", migrated.legacy_unmigrated_element_results)
        self.assertIn("Cıvata", migrated.legacy_unmigrated_selections)

    def test_14_anti_leakage_quarantines_leaking_cache_and_selections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            bm25 = _synthetic_p0485_bm25()
            svc = WorkbenchRetrievalService(
                cache=cache,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): bm25},
                corpus_snapshot_hash="verified12345678",
            )
            ref = TargetUnsurRef(invention_scope_id="s1", target_element_id="E01", target_element_name="Kelepçe tutucu düzenek")
            params = ElementRetrievalParams(retrieval_strategy="bm25")
            payload = svc._build_element_item_cache_payload(
                ref,
                all_invention_elements=["Kelepçe tutucu düzenek"],
                params=params,
                scope_patent_ids=None,
                excl_ids=[201],
            )
            # Poison cache with excluded patent 201!
            cache.save_stage(
                ELEMENT_ITEM_CACHE_STAGE,
                payload,
                {
                    "schema_version": RETRIEVAL_SCHEMA_VERSION,
                    "retrieval_run_id": "poisoned",
                    "invention_scope_id": "s1",
                    "target_element_id": "E01",
                    "target_element_name": "Kelepçe tutucu düzenek",
                    "semantic_query_formulation": "disabled",
                    "lexical_query_strategy": "target_only",
                    "candidate_representation": "disabled",
                    "lexical_representation": "name_only",
                    "config_fingerprint": params.config_fingerprint(),
                    "scope_mode": "entire_corpus",
                    "scope_label": "global",
                    "final_ranking": [{"historical_patent_id": 201, "patent_id": 201}],
                },
            )
            rec = ExecutionTraceRecorder()
            out = svc.run_element_retrieval(
                [ref],
                all_invention_elements=["Kelepçe tutucu düzenek"],
                params=params,
                resolution=_p0485_resolution(),
                recorder=rec,
            )
            e1 = out["per_element_by_id"]["E01"]
            self.assertFalse(e1["cache_hit"])  # Leaking cache was rejected & recomputed!
            self.assertNotIn(201, [r["historical_patent_id"] for r in e1["final_ranking"]])

            with self.assertRaises(ValueError):
                validate_selections_anti_leakage(
                    {"E01": [{"historical_patent_id": 201, "historical_definition_id": 90001}]},
                    [201],
                )

    def test_15_partial_failure_persists_successes_and_resumes_only_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            mock_sem = MagicMock()
            def _embed_side_effect(name, **kwargs):
                if name == "Üst kelepçe tutucu":
                    raise RuntimeError("transient network failure")
                return (f"Unsur İsmi: {name}", [0.1, 0.2], 0.01)

            mock_sem.embed_element_query.side_effect = _embed_side_effect
            mock_sem.retrieve_similar_elements.return_value = MagicMock(
                db_retrieval_latency_seconds=0.01,
                results=[
                    ElementSearchResult(1, 101, "kelepçe", "1", 10, "P0010", "f.xlsx", "t", 1001, (), "txt", 0.1, 0.9, all_elements=("kelepçe",))
                ],
            )
            svc = WorkbenchRetrievalService(
                cache=cache,
                semantic_service=mock_sem,
                corpus_snapshot_hash="verified12345678",
            )
            refs = [
                TargetUnsurRef(invention_scope_id="sess-r", target_element_id="E01", target_element_name="Kelepçe tutucu düzenek"),
                TargetUnsurRef(invention_scope_id="sess-r", target_element_id="E02", target_element_name="Üst kelepçe tutucu"),
                TargetUnsurRef(invention_scope_id="sess-r", target_element_id="E03", target_element_name="Alt kelepçe tutucu"),
            ]
            out = svc.run_element_retrieval(
                refs,
                all_invention_elements=[r.target_element_name for r in refs],
                params=ElementRetrievalParams(retrieval_strategy="semantic"),
                resolution=_p0485_resolution(),
                recorder=ExecutionTraceRecorder(),
                invention_scope_id="sess-r",
                on_target_complete=lambda tid, rec: save_target_retrieval_record("sess-r", tid, rec, state_dir=tmp),
            )
            self.assertEqual(out["summary_counts"]["completed"], 2)
            self.assertEqual(out["summary_counts"]["failed"], 1)
            self.assertEqual(out["per_element_by_id"]["E02"]["status"], "failed")

            # Disk persistence recovered E01 & E03 intact!
            recovered = load_session_retrieval_records("sess-r", state_dir=tmp)
            self.assertEqual(recovered["E01"]["status"], "completed")
            self.assertEqual(recovered["E02"]["status"], "failed")
            self.assertEqual(recovered["E03"]["status"], "completed")

    def test_16_and_17_ka_input_assembly_and_rejections(self) -> None:
        analysis = _sample_analysis()
        doc = _sample_doc()
        approved = [
            _make_approved_element("E01", "Kelepçe tutucu düzenek"),
            _make_approved_element("E02", "Üst kelepçe tutucu", "E01"),
        ]
        sel_e1 = SelectedHistoricalDefinitionRecord(
            invention_scope_id="s-ka",
            target_element_id="E01",
            target_element_name="Kelepçe tutucu düzenek",
            historical_definition_id=1001,
            historical_element_id=101,
            historical_element_name="kelepçe",
            historical_patent_id=10,
            historical_patent_code="P0010",
            definition_text="Düzenek tanımı.",
            retrieval_run_id="run-1",
            selection_method="manual",
        )
        # Valid packet for E01
        pkt_e1 = assemble_knowledge_aggregation_input(
            invention_scope_id="s-ka",
            target_element_id="E01",
            invention_analysis=analysis,
            source_documents=[doc],
            all_approved_elements=approved,
            selected_historical_definitions=[sel_e1],
            excluded_patent_ids=[201],
        )
        self.assertEqual(pkt_e1.schema_version, KNOWLEDGE_AGGREGATION_INPUT_SCHEMA_VERSION)
        self.assertTrue(pkt_e1.has_selected_historical_definitions)

        # Explicit empty-selection handling for E02 (never fabricates!)
        pkt_e2 = assemble_knowledge_aggregation_input(
            invention_scope_id="s-ka",
            target_element_id="E02",
            invention_analysis=analysis,
            source_documents=[doc],
            all_approved_elements=approved,
            selected_historical_definitions=[],
            excluded_patent_ids=[201],
        )
        self.assertFalse(pkt_e2.has_selected_historical_definitions)
        self.assertTrue(any("No historical Tanım definitions selected" in w for w in pkt_e2.readiness_warnings))

        # Reject mismatched target_element_id
        with self.assertRaises(ValueError):
            assemble_knowledge_aggregation_input(
                invention_scope_id="s-ka",
                target_element_id="E02",
                invention_analysis=analysis,
                source_documents=[doc],
                all_approved_elements=approved,
                selected_historical_definitions=[sel_e1],
                excluded_patent_ids=[201],
            )

        # Reject leaked historical_patent_id
        with self.assertRaises(ValueError):
            assemble_knowledge_aggregation_input(
                invention_scope_id="s-ka",
                target_element_id="E01",
                invention_analysis=analysis,
                source_documents=[doc],
                all_approved_elements=approved,
                selected_historical_definitions=[sel_e1.model_copy(update={"historical_patent_id": 201})],
                excluded_patent_ids=[201],
            )

        # Reject forbidden evaluation-only source document
        with self.assertRaises(ValueError):
            assemble_knowledge_aggregation_input(
                invention_scope_id="s-ka",
                target_element_id="E01",
                invention_analysis=analysis,
                source_documents=[SourceDocument(document_id="EX", document_type="expert_reference", text="secret")],
                all_approved_elements=approved,
                excluded_patent_ids=[201],
            )

        # Reject stale retrieval run mismatch
        with self.assertRaises(ValueError):
            assemble_knowledge_aggregation_input(
                invention_scope_id="s-ka",
                target_element_id="E01",
                invention_analysis=analysis,
                source_documents=[doc],
                all_approved_elements=approved,
                selected_historical_definitions=[sel_e1],
                target_retrieval_record={
                    "retrieval_run_id": "run-2-newer",
                    "invention_scope_id": "s-ka",
                    "target_element_id": "E01",
                    "target_element_name": "Kelepçe tutucu düzenek",
                    "semantic_query_formulation": "disabled",
                    "lexical_query_strategy": "target_only",
                    "candidate_representation": "disabled",
                    "lexical_representation": "name_only",
                    "config_fingerprint": "fp",
                    "scope_mode": "entire_corpus",
                    "scope_label": "global",
                },
                excluded_patent_ids=[201],
            )


if __name__ == "__main__":
    unittest.main()
