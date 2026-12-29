"""Tests for retrieval scopes, pre-Top-K exclusions, missing qrels & blinded review."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from apps.developer_workbench.services.anti_leakage import SourceIdentityResolution
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.evaluation_service import (
    evaluate_query_if_compatible,
    prepare_blinded_review_items,
    save_developer_review_annotation,
)
from apps.developer_workbench.services.retrieval_service import (
    ElementRetrievalParams,
    PatentRetrievalParams,
    WorkbenchRetrievalService,
    resolve_element_scope_patent_ids,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from packages.rag.search.bm25 import BM25Document, BM25SearchService
from packages.rag.search.semantic import ElementSearchResult, PatentSearchResult


class TestRetrievalAndProvenance(unittest.TestCase):
    def _make_bm25(self) -> BM25SearchService:
        pat_docs = [
            BM25Document("PAT_96", 96, 96, "flanş pompa hazne", {"patent_id": 96, "patent_code": "P0257", "title": "source"}),
            BM25Document("PAT_10", 10, 10, "flanş pompa valf", {"patent_id": 10, "patent_code": "P0010", "title": "other 1"}),
            BM25Document("PAT_20", 20, 20, "braket cıvata flanş", {"patent_id": 20, "patent_code": "P0020", "title": "other 2"}),
        ]
        elem_docs = [
            BM25Document("ELEM_960", 960, 96, "flanş", {"element_id": 960, "patent_id": 96, "element_name": "flanş", "patent_code": "P0257", "definitions": [{"definition_id": 1, "definition": "source def"}]}),
            BM25Document("ELEM_100", 100, 10, "flanş", {"element_id": 100, "patent_id": 10, "element_name": "flanş", "patent_code": "P0010", "definitions": [{"definition_id": 2, "definition": "d2"}, {"definition_id": 3, "definition": "d3"}], "definition_count": 2}),
            BM25Document("ELEM_200", 200, 20, "flanş burç", {"element_id": 200, "patent_id": 20, "element_name": "flanş burç", "patent_code": "P0020", "definitions": [{"definition_id": 4, "definition": "d4"}], "definition_count": 1}),
        ]
        return BM25SearchService.from_records(patent_docs=pat_docs, element_docs=elem_docs)

    def test_patent_hybrid_excludes_source_and_preserves_intermediate_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            mock_sem = MagicMock()
            mock_sem.embed_patent_query.return_value = ("Unsurlar: flanş, pompa", [0.1, 0.2], 0.01)
            mock_sem.retrieve_similar_patents.return_value = MagicMock(
                db_retrieval_latency_seconds=0.02,
                results=[
                    PatentSearchResult(1, 10, "P0010", "p10.xlsx", "other 1", ("flanş", "pompa"), "col_g", "Unsurlar: flanş, pompa", 0.1, 0.9, 10, 28),
                ],
            )
            svc = WorkbenchRetrievalService(
                cache=cache,
                semantic_service=mock_sem,
                bm25_service_cache={("all_elements", "name_only", 1.5, 0.75): self._make_bm25()},
                corpus_snapshot_hash="snap1",
            )
            res_id = SourceIdentityResolution(
                source_patent_code="P0257",
                source_title="source",
                source_file_name=None,
                is_completed_case=True,
                excluded_db_patent_ids=(96,),
                total_corpus_patents=3,
                eligible_patents_count=2,
                validation_status="VERIFIED",
            )
            rec = ExecutionTraceRecorder()
            out = svc.run_patent_retrieval(
                ["flanş", "pompa"],
                title="source",
                params=PatentRetrievalParams(retrieval_strategy="hybrid_rrf", enable_reranker=False),
                resolution=res_id,
                recorder=rec,
            )
            self.assertEqual([r["patent_id"] for r in out["bm25_ranking"]], [10, 20])
            self.assertNotIn(96, [r["patent_id"] for r in out["final_ranking"]])
            self.assertEqual(out["reranked_ranking"], [])  # Never fabricated!
            self.assertTrue(any(e.retrieval_details and e.retrieval_details.get("sql_template") for e in rec.events))

            # Second run reuses query vector even when candidate_representation changes!
            out2 = svc.run_patent_retrieval(
                ["flanş", "pompa"],
                title="source",
                params=PatentRetrievalParams(candidate_representation="title_all_elements", retrieval_strategy="semantic"),
                resolution=res_id,
                recorder=rec,
            )
            self.assertTrue(out2["query_vector_cache_hit"])
            self.assertEqual(mock_sem.embed_patent_query.call_count, 1)

    def test_element_scopes_and_pre_topk_exclusion(self) -> None:
        stage6 = [{"patent_id": 10}, {"patent_id": 20}, {"patent_id": 30}]
        ids_top1, _ = resolve_element_scope_patent_ids(ElementRetrievalParams(scope_mode="top_n_patents", top_n_patents=1), stage6_ranking=stage6)
        self.assertEqual(ids_top1, [10])
        ids_manual, _ = resolve_element_scope_patent_ids(ElementRetrievalParams(scope_mode="manual_patents"), stage7_selected_ids=[20, 30])
        self.assertEqual(ids_manual, [20, 30])
        ids_all, _ = resolve_element_scope_patent_ids(ElementRetrievalParams(scope_mode="entire_corpus"))
        self.assertIsNone(ids_all)

        # Verify distinct element_id count (not inflated by multiple definitions)
        bm25 = self._make_bm25()
        hits = bm25.search_elements("flanş", exclude_patent_ids=[96], top_k=10)
        self.assertEqual([h.entity_id for h in hits], [100, 200])
        self.assertEqual(hits[0].metadata["definition_count"], 2)

    def test_missing_qrels_unavailable_and_scoped_recall_split(self) -> None:
        miss = evaluate_query_if_compatible(
            query_id="MANUAL_Q1",
            ranked_candidate_ids=["ELEM_1"],
            qrels_by_query={"EQ001": {"ELEM_1": 3}},
        )
        self.assertEqual(miss["metrics_status"], "UNAVAILABLE")

        scoped = evaluate_query_if_compatible(
            query_id="EQ001",
            ranked_candidate_ids=["ELEM_10"],
            qrels_by_query={"EQ001": {"ELEM_10": 3, "ELEM_20": 2}},
            scope_patent_ids=[10],
            candidate_patent_id_map={"ELEM_10": 10, "ELEM_20": 20},
            ks=(5,),
        )
        self.assertEqual(scoped["metrics_status"], "AVAILABLE")
        self.assertEqual(scoped["end_to_end_pooled"]["metrics"]["5"]["R@5"], 0.5)
        self.assertEqual(scoped["within_scope"]["metrics"]["5"]["R@5"], 1.0)

    def test_blinded_review_strips_method_ranks_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "review.csv"
            with p.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["query_id", "query_text", "candidate_id", "candidate_name", "candidate_technical_context", "proposed_relevance_grade", "human_review_status"])
                w.writeheader()
                w.writerow({
                    "query_id": "EQ001",
                    "query_text": "Flanş",
                    "candidate_id": "ELEM_1",
                    "candidate_name": "Flanş",
                    "candidate_technical_context": "ctx",
                    "proposed_relevance_grade": "3",
                    "human_review_status": "pending",
                })
            items = prepare_blinded_review_items(p)
            self.assertEqual(len(items), 1)
            self.assertNotIn("proposed_relevance_grade", items[0])
            self.assertNotIn("rank", items[0])

            ann = save_developer_review_annotation(
                dataset_name="test_ds",
                query_id="EQ001",
                candidate_id="ELEM_1",
                grade=2,
                reviewer_role="developer",
                reviews_dir=tmp,
            )
            self.assertEqual(ann["human_review_status"], "developer_provisional")


if __name__ == "__main__":
    unittest.main()
