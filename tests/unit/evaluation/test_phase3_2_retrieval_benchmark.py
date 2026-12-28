"""Unit tests for Phase 3.2 retrieval benchmark, metrics, pooling, caching, and review IO.

All tests are strictly mocked / offline — no live PostgreSQL or HTTP requests.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from packages.evaluation.metrics import (
    condensed_precision_at_k,
    evaluate_ranking_set,
    hit_rate_at_k,
    judgment_coverage_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_latencies,
    validate_qrel_record,
)
from packages.evaluation.retrieval_benchmark import (
    HUMAN_REVIEW_CSV_COLUMNS,
    QueryEmbeddingCache,
    _embed_queries_with_cache,
    _propose_element_relevance,
    _propose_patent_relevance,
    build_candidate_pools_from_rankings,
    build_element_query_dataset,
    build_patent_query_dataset,
    compute_embedding_cache_key,
    evaluate_benchmark,
    export_human_review_csv,
    extract_report_references_from_docx,
    import_human_review_csv,
    normalize_patent_publication_id,
    run_retrieval_experiments,
    select_stratified_corpus_patents,
)
from packages.rag.database.repositories import search_similar_elements_knn
from packages.rag.search.semantic import search_similar_elements


def _unit_vec(dims: int, seed: float = 1.0) -> list[float]:
    raw = [seed if i == 0 else (0.2 if i == 1 else 0.0) for i in range(dims)]
    n = math.sqrt(sum(v * v for v in raw))
    return [v / n for v in raw]


class _FakeCursor:
    def __init__(self, rows: list[tuple] | None = None) -> None:
        self.executed: list[tuple[str, tuple]] = []
        self._rows = rows or []
        self._call = 0

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.executed.append((sql, params))
        self._call += 1

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None


class TestRetrievalMetrics(unittest.TestCase):
    def test_core_metrics_with_graded_and_unjudged(self) -> None:
        ranked = ["A", "U1", "B", "C", "U2"]
        qrels = {"A": 3, "B": 2, "C": 1, "D": 2, "E": 0}
        # Conservative P@5: A, B relevant out of 5 = 0.4
        self.assertAlmostEqual(precision_at_k(ranked, qrels, 5), 0.4)
        # Condensed P@5: judged in top-5 are A, B, C -> 2/3
        self.assertAlmostEqual(condensed_precision_at_k(ranked, qrels, 5) or 0.0, 2.0 / 3.0)
        # Pooled Recall@5: {A, B} out of {A, B, D} = 2/3
        self.assertAlmostEqual(recall_at_k(ranked, qrels, 5) or 0.0, 2.0 / 3.0)
        self.assertEqual(hit_rate_at_k(ranked, qrels, 5), 1.0)
        self.assertEqual(mrr_at_k(ranked, qrels, 5), 1.0)
        self.assertAlmostEqual(judgment_coverage_at_k(ranked, qrels, 5), 3.0 / 5.0)

        # Manual nDCG@5: gains [7, 0, 3, 1, 0], ideal [7, 3, 3, 1, 0]
        dcg = (7.0 / math.log2(2)) + (3.0 / math.log2(4)) + (1.0 / math.log2(5))
        idcg = (7.0 / math.log2(2)) + (3.0 / math.log2(3)) + (3.0 / math.log2(4)) + (1.0 / math.log2(5))
        self.assertAlmostEqual(ndcg_at_k(ranked, qrels, 5) or 0.0, dcg / idcg, places=6)

    def test_zero_denominator_returns_none(self) -> None:
        ranked = ["A", "B", "C"]
        only_grade0 = {"A": 0, "B": 0}
        self.assertIsNone(recall_at_k(ranked, only_grade0, 5))
        self.assertIsNone(hit_rate_at_k(ranked, only_grade0, 5))
        self.assertIsNone(mrr_at_k(ranked, only_grade0, 5))
        self.assertIsNone(ndcg_at_k(ranked, only_grade0, 5))
        # Unjudged only -> condensed precision is None
        self.assertIsNone(condensed_precision_at_k(ranked, {}, 5))
        # Conservative P@5 still returns 0.0
        self.assertEqual(precision_at_k(ranked, {}, 5), 0.0)
        self.assertEqual(judgment_coverage_at_k(ranked, {}, 5), 0.0)

    def test_unjudged_distinct_from_grade_zero(self) -> None:
        ranked = ["A", "B"]
        qrels_none = {"A": None, "B": 0}
        self.assertAlmostEqual(judgment_coverage_at_k(ranked, qrels_none, 2), 0.5)
        self.assertAlmostEqual(condensed_precision_at_k(ranked, qrels_none, 2) or 0.0, 0.0)

    def test_evaluate_ranking_set_stratifies_and_skips_zero_rel(self) -> None:
        rankings = {"Q1": ["A", "B"], "Q2": ["X", "Y"]}
        qrels = {"Q1": {"A": 3, "B": 0}, "Q2": {"X": 0, "Y": 0}}
        meta = {
            "Q1": {"query_category": "exact", "contextually_ambiguous": False},
            "Q2": {"query_category": "ambig", "contextually_ambiguous": True},
        }
        res = evaluate_ranking_set(rankings, qrels, ks=(5,), recall_coverage_ks=(10,), query_metadata=meta)
        self.assertEqual(res["recall_type"], "pooled_recall")
        self.assertEqual(res["overall"]["queries_with_relevant"], 1)
        self.assertEqual(res["overall"]["queries_without_relevant"], 1)
        self.assertAlmostEqual(res["overall"]["metrics"]["5"]["R@5"], 1.0)
        self.assertEqual(res["overall"]["metrics"]["5"]["R@5_n"], 1)
        self.assertIn("exact", res["breakdowns"]["by_category"])
        self.assertIn("ambiguous", res["breakdowns"]["ambiguous_vs_non_ambiguous"])

    def test_latency_summary_cold_warm_and_p95(self) -> None:
        recs = [
            {"remote_embedding_seconds": 1.0, "db_retrieval_seconds": 0.1, "end_to_end_seconds": 1.1, "cache_hit": False, "error": None, "is_timeout": False},
            {"remote_embedding_seconds": 3.0, "db_retrieval_seconds": 0.2, "end_to_end_seconds": 3.2, "cache_hit": False, "error": None, "is_timeout": False},
            {"remote_embedding_seconds": 0.0, "db_retrieval_seconds": 0.1, "end_to_end_seconds": 0.1, "cache_hit": True, "error": None, "is_timeout": False},
            {"remote_embedding_seconds": None, "db_retrieval_seconds": None, "end_to_end_seconds": None, "cache_hit": False, "error": "EmbeddingTimeoutError", "is_timeout": True},
        ]
        s = summarize_latencies(recs)
        self.assertEqual(s["total_requests"], 4)
        self.assertEqual(s["error_count"], 1)
        self.assertEqual(s["timeout_count"], 1)
        self.assertEqual(s["cold_count"], 3)
        self.assertEqual(s["warm_count"], 1)
        self.assertIsNotNone(s["remote_embedding_seconds"]["p95"])
        self.assertAlmostEqual(s["warm_remote_embedding_seconds"]["median"], 0.0)


class TestQrelValidationAndReviewIO(unittest.TestCase):
    def test_validate_qrel_rejects_invalid_combinations(self) -> None:
        # Invalid grade
        with self.assertRaises(ValueError):
            validate_qrel_record({
                "query_id": "Q1", "candidate_id": "PAT_1",
                "relevance_grade": 4, "judgment_source": "human_review", "human_review_status": "confirmed"
            })
        # Confirmed without human source
        with self.assertRaises(ValueError):
            validate_qrel_record({
                "query_id": "Q1", "candidate_id": "PAT_1",
                "relevance_grade": 2, "judgment_source": "provisional_lexical_context_proposal",
                "human_review_status": "confirmed"
            })
        # Unjudged with numeric grade
        with self.assertRaises(ValueError):
            validate_qrel_record({
                "query_id": "Q1", "candidate_id": "PAT_1",
                "relevance_grade": 0, "judgment_source": "unjudged",
                "human_review_status": "unjudged"
            })
        # Valid unjudged & valid confirmed
        validate_qrel_record({
            "query_id": "Q1", "candidate_id": "PAT_1",
            "relevance_grade": None, "judgment_source": "unjudged",
            "human_review_status": "unjudged"
        })
        validate_qrel_record({
            "query_id": "Q1", "candidate_id": "PAT_1",
            "relevance_grade": 3, "judgment_source": "human_review",
            "human_review_status": "confirmed"
        })

    def test_human_review_csv_export_import_roundtrip_and_offline_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "review.csv"
            qrels_path = root / "patent_level" / "qrels.json"
            qrels_path.parent.mkdir(parents=True)
            qrels_path.write_text(
                json.dumps({
                    "judgments": [
                        {
                            "query_id": "PQ001", "candidate_id": "PAT_2",
                            "relevance_grade": 1, "judgment_source": "provisional_lexical_context_proposal",
                            "evidence": "model_top20", "justification": "provisional",
                            "confidence": "low", "human_review_status": "pending"
                        }
                    ]
                }),
                encoding="utf-8",
            )
            export_human_review_csv(
                csv_path,
                [{
                    "query_id": "PQ001", "query_text": "Unsurlar: Gövde, Flanş",
                    "candidate_id": "PAT_2", "candidate_name": "P0002 — Sistem",
                    "candidate_technical_context": "gövde, flanş",
                    "proposed_relevance_grade": "1",
                    "evidence_source": "provisional_lexical_context_proposal",
                    "relevance_justification": "provisional", "confidence": "low",
                    "human_review_status": "confirmed",
                    "human_relevance_grade": "3", "human_notes": "Türkçe doğrulandı",
                }],
            )
            raw_bytes = csv_path.read_bytes()
            self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))  # UTF-8-SIG BOM
            with csv_path.open("r", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), HUMAN_REVIEW_CSV_COLUMNS)

            imp = import_human_review_csv(csv_path, qrels_path)
            self.assertEqual(imp["confirmed_rows"], 1)
            qdoc = json.loads(qrels_path.read_text(encoding="utf-8"))
            self.assertEqual(qdoc["judgments"][0]["relevance_grade"], 3)
            self.assertEqual(qdoc["judgments"][0]["judgment_source"], "human_review")
            self.assertEqual(qdoc["judgments"][0]["human_review_status"], "confirmed")

            # Verify offline evaluate runs cleanly with zero HTTP/DB calls
            (root / "patent_level" / "queries.json").write_text(json.dumps({
                "controlled_queries": [{"query_id": "PQ001", "technical_domain": "other", "query_type": "controlled_expert"}],
                "end_to_end_ai_queries": [],
            }), encoding="utf-8")
            (root / "element_level").mkdir(parents=True)
            (root / "element_level" / "queries.json").write_text(json.dumps({
                "queries": [{"query_id": "EQ001", "query_category": "exact_element_name", "contextually_ambiguous": False}]
            }), encoding="utf-8")
            (root / "element_level" / "qrels.json").write_text(json.dumps({"judgments": []}), encoding="utf-8")
            for short in ("qwen3", "patentsberta", "embeddinggemma"):
                pdir = root / "patent_level" / "rankings"
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{short}.json").write_text(json.dumps({
                    "latency_summary": {"end_to_end_seconds": {"median": 0.5}},
                    "queries": [{"query_id": "PQ001", "results": [{"candidate_id": "PAT_2"}]}],
                }), encoding="utf-8")
                edir = root / "element_level" / "rankings"
                edir.mkdir(parents=True, exist_ok=True)
                (edir / f"{short}.json").write_text(json.dumps({
                    "latency_summary": {"end_to_end_seconds": {"median": 0.2}},
                    "queries": [{"query_id": "EQ001", "results": [{"candidate_id": "ELEM_10"}]}],
                }), encoding="utf-8")

            comp = evaluate_benchmark(output_dir=root)
            self.assertAlmostEqual(
                comp["patent"]["controlled"]["human_confirmed"]["qwen3"]["overall"]["metrics"]["5"]["R@5"], 1.0
            )
            self.assertIsNone(
                comp["element"]["human_confirmed"]["qwen3"]["overall"]["metrics"]["5"]["R@5"]
            )


class TestDatasetSamplingExclusionAndPooling(unittest.TestCase):
    def _mock_corpus(self) -> list[dict]:
        domains = ["fluid_thermal_propulsion", "structural_mounting_clamping", "avionics_control_sensors"]
        buckets = ["small", "medium", "complex"]
        patents = []
        for i in range(1, 31):
            code = f"P{i:04d}"
            patents.append({
                "patent_id": i,
                "patent_code": code,
                "file_name": f"{code}_test.xlsx",
                "title": f"Test {i}",
                "all_elements": [f"unsur_{i}_{j}" for j in range(6 + (i % 10))],
                "all_elements_source": "original_column_g",
                "element_row_count": 6 + (i % 10),
                "definition_row_count": 10,
                "technical_domain": domains[i % len(domains)],
                "complexity_bucket": buckets[i % len(buckets)],
            })
        return patents

    def test_deterministic_stratified_sampling(self) -> None:
        corpus = self._mock_corpus()
        s1 = select_stratified_corpus_patents(corpus, exclude_codes=["P0001"], target_count=10, seed=42)
        s2 = select_stratified_corpus_patents(corpus, exclude_codes=["P0001"], target_count=10, seed=42)
        self.assertEqual([p["patent_id"] for p in s1], [p["patent_id"] for p in s2])
        self.assertNotIn(1, [p["patent_id"] for p in s1])
        self.assertEqual(len({p["technical_domain"] for p in s1}), 3)

    def test_source_patent_exclusion_includes_sibling_rows(self) -> None:
        corpus = self._mock_corpus()
        corpus[0]["patent_code"] = "P0209"
        ids_by_code = {"P0209": [1, 80]}
        with tempfile.TemporaryDirectory() as tmp:
            ds = build_patent_query_dataset(
                corpus,
                ids_by_code,
                eval_root=Path(tmp),
                phase2_6_root=Path(tmp),
                sampled_corpus_count=5,
                seed=7,
            )
        p0209 = next(q for q in ds["controlled_queries"] if q["source_patent_code"] == "P0209")
        self.assertEqual(p0209["exclude_patent_ids"], [1, 80])
        self.assertEqual(p0209["unsur_provenance"], "expert_defined")

    def test_element_knn_sql_includes_exclusion_and_deduplication(self) -> None:
        cur = _FakeCursor(rows=[])
        search_similar_elements_knn(
            cur,
            model_id=7,
            representation_id=1,
            query_vector=[1.0, 0.0],
            top_k=10,
            exclude_patent_ids=[80, 96],
            exclude_element_ids=[555],
            deduplicate_by_element=True,
        )
        sql, params = cur.executed[0]
        self.assertIn("DISTINCT ON (pe.id)", sql)
        self.assertIn("NOT (p.id = ANY(%s))", sql)
        self.assertIn("NOT (pe.id = ANY(%s))", sql)
        self.assertIn([80, 96], params)
        self.assertIn([555], params)

    def test_candidate_pooling_dedupes_blinds_and_adds_controls(self) -> None:
        p_queries = [{
            "query_id": "PQ001", "source_patent_code": "P0209",
            "exclude_patent_ids": [80], "technical_domain": "munitions_payload_airframe",
            "normalized_unsur_list": ["mühimmat", "pabuç"], "serialized_query": "Unsurlar: mühimmat, pabuç",
        }]
        e_queries = [{
            "query_id": "EQ001", "query_text": "Flanş", "anchor_element_name_norm": "flanş",
            "exclude_patent_ids": [96], "exclude_element_ids": [10], "contextually_ambiguous": False,
        }]
        p_rankings = {
            "qwen3": {"PQ001": [{"candidate_id": "PAT_2", "patent_code": "P0002", "title": "A", "all_elements": ["mühimmat"], "cosine_similarity": 0.99, "rank": 1}]},
            "patentsberta": {"PQ001": [{"candidate_id": "PAT_2", "patent_code": "P0002", "title": "A", "all_elements": ["mühimmat"], "cosine_similarity": 0.88, "rank": 1},
                                       {"candidate_id": "PAT_3", "patent_code": "P0003", "title": "B", "all_elements": ["yay"], "cosine_similarity": 0.77, "rank": 2}]},
            "embeddinggemma": {"PQ001": [{"candidate_id": "PAT_3", "patent_code": "P0003", "title": "B", "all_elements": ["yay"], "cosine_similarity": 0.66, "rank": 1}]},
        }
        e_rankings = {
            "qwen3": {"EQ001": [{"candidate_id": "ELEM_20", "element_name": "flanş", "patent_code": "P0002", "title": "A", "definition_preview": "def"}]},
            "patentsberta": {"EQ001": [{"candidate_id": "ELEM_20", "element_name": "flanş", "patent_code": "P0002", "title": "A", "definition_preview": "def"}]},
            "embeddinggemma": {"EQ001": [{"candidate_id": "ELEM_21", "element_name": "bağlantı flanşı", "patent_code": "P0003", "title": "B", "definition_preview": "def"}]},
        }
        patent_lookup = {
            2: {"patent_id": 2, "patent_code": "P0002", "title": "A", "all_elements": ["mühimmat"]},
            3: {"patent_id": 3, "patent_code": "P0003", "title": "B", "all_elements": ["yay"]},
            4: {"patent_id": 4, "patent_code": "P0004", "title": "Ref", "all_elements": ["pabuç"]},
            5: {"patent_id": 5, "patent_code": "P0005", "title": "Ctrl", "all_elements": ["sensör"]},
        }
        elem_lookup = {
            20: {"element_id": 20, "element_name": "flanş", "patent_id": 2, "patent_code": "P0002", "title": "A", "definition_preview": "d"},
            21: {"element_id": 21, "element_name": "bağlantı flanşı", "patent_id": 3, "patent_code": "P0003", "title": "B", "definition_preview": "d"},
            99: {"element_id": 99, "element_name": "ekran", "patent_id": 5, "patent_code": "P0005", "title": "Ctrl", "definition_preview": "d"},
        }
        pooled = build_candidate_pools_from_rankings(
            patent_queries=p_queries,
            element_queries=e_queries,
            patent_rankings_by_model=p_rankings,
            element_rankings_by_model=e_rankings,
            report_refs_by_source_code={"P0209": [4]},
            corpus_patent_lookup=patent_lookup,
            corpus_element_lookup=elem_lookup,
            control_count=1,
            seed=123,
        )
        p_cands = pooled["patent"]["pool"]["queries"][0]["candidates"]
        cids = [c["candidate_id"] for c in p_cands]
        # PAT_2, PAT_3 (deduped), PAT_4 (verified report ref), PAT_5 (control)
        self.assertEqual(set(cids), {"PAT_2", "PAT_3", "PAT_4", "PAT_5"})
        for c in p_cands:
            self.assertNotIn("cosine_similarity", c)
            self.assertNotIn("rank", c)
            self.assertNotIn("model", c)
        # Provisional qrels must be pending, never confirmed
        for qr in pooled["patent"]["qrels"]:
            self.assertEqual(qr["human_review_status"], "pending")


class TestCacheIsolationAndReportMapping(unittest.TestCase):
    def test_cache_key_isolation_and_hit_avoids_remote_call(self) -> None:
        k1 = compute_embedding_cache_key(
            model_key="qwen3-embedding-0.6b-hf-fp16", model_id="Qwen/Qwen3-Embedding-0.6B",
            quantization="fp16", dimensions=1024, normalize=True,
            scope="patent", representation_name="all_elements", instruction="I1", serialized_query="Unsurlar: Gövde",
        )
        k2 = compute_embedding_cache_key(
            model_key="qwen3-embedding-0.6b-hf-fp16", model_id="Qwen/Qwen3-Embedding-0.6B",
            quantization="fp16", dimensions=1024, normalize=True,
            scope="patent", representation_name="all_elements", instruction="I2", serialized_query="Unsurlar: Gövde",
        )
        k3 = compute_embedding_cache_key(
            model_key="patentsberta-fp16", model_id="AI-Growth-Lab/PatentSBERTa",
            quantization="fp16", dimensions=768, normalize=True,
            scope="patent", representation_name="all_elements", instruction=None, serialized_query="Unsurlar: Gövde",
        )
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)

        with tempfile.TemporaryDirectory() as tmp:
            cache = QueryEmbeddingCache(Path(tmp) / "cache.json")
            fake_svc = mock.MagicMock()
            fake_svc.provider.embed_queries.return_value = [_unit_vec(1024, 1.0)]
            queries = [{"query_id": "PQ001", "serialized_query": "Unsurlar: Gövde"}]

            v1, m1 = _embed_queries_with_cache(
                fake_svc, cache, queries=queries,
                model_key="qwen3-embedding-0.6b-hf-fp16", scope="patent",
                representation_name="all_elements", instruction="I1", batch_size=4,
            )
            self.assertFalse(m1["PQ001"]["cache_hit"])
            self.assertEqual(fake_svc.provider.embed_queries.call_count, 1)

            # Second call hits cache -> zero extra HTTP call
            v2, m2 = _embed_queries_with_cache(
                fake_svc, cache, queries=queries,
                model_key="qwen3-embedding-0.6b-hf-fp16", scope="patent",
                representation_name="all_elements", instruction="I1", batch_size=4,
            )
            self.assertTrue(m2["PQ001"]["cache_hit"])
            self.assertEqual(fake_svc.provider.embed_queries.call_count, 1)
            self.assertEqual(v1["PQ001"], v2["PQ001"])

    def test_run_retrieval_requires_explicit_authorization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                run_retrieval_experiments(output_dir=tmp, authorized_remote=False)

    def test_report_reference_mapping_distinguishes_external_and_in_corpus(self) -> None:
        self.assertEqual(normalize_patent_publication_id("US 10800540 -"), "US10800540")
        with mock.patch(
            "packages.evaluation.retrieval_benchmark.extract_docx_paragraphs",
            return_value=[
                "Tekniğin bilinen durumunda US10800540 ve EP3636547B1 dokümanları incelenmiştir.",
                "İç korpus eşleşmesi için P0485 ve belirsiz P0503 yenilik açısından karşılaştırıldı.",
            ],
        ):
            refs = extract_report_references_from_docx(
                Path("dummy_rapor.docx"),
                source_patent_id="P0209",
                corpus_ids_by_code={"P0485": [201], "P0503": [208, 209]},
            )
        by_id = {r["external_patent_identifier"]: r for r in refs}
        self.assertEqual(by_id["US10800540"]["mapping_status"], "external_not_in_corpus")
        self.assertEqual(by_id["EP3636547B1"]["mapping_status"], "external_not_in_corpus")
        self.assertFalse(by_id["US10800540"]["auto_labeled_relevant"])
        self.assertEqual(by_id["US10800540"]["citation_reason"], "background_or_prior_art_overview")

    def test_contextual_relevance_assessor_downgrades_generic_and_ambiguous_mismatch(self) -> None:
        # Patent sharing only generic terms across different domains -> grade 0
        pq = {
            "technical_domain": "fluid_thermal_propulsion",
            "normalized_unsur_list": ["gövde", "bağlayıcı", "pompa", "hazne"],
        }
        cand_generic_only = {
            "title": "aviyonik ekran sistemi",
            "all_elements": ["gövde", "bağlayıcı", "ekran"],
            "definition_context": "uçağın ekran birimi",
        }
        grade, src, just, _, meta = _propose_patent_relevance(pq, cand_generic_only)
        self.assertEqual(grade, 0)
        self.assertEqual(src, "ai_assisted_contextual_assessment")
        self.assertTrue(meta["shared_generic_only"])
        self.assertIn("generic", just.lower())

        # Ambiguous element exact-name match in divergent domain -> downgraded to grade 1
        eq_ambig = {
            "query_text": "Kanal",
            "anchor_element_name_norm": "kanal",
            "contextually_ambiguous": True,
            "technical_context": "Patent P0257 (akışkan tahliye sistemi) | yağ akış kanalı",
        }
        cand_divergent = {
            "element_name": "kanal",
            "title": "aviyonik ekran mimarisi",
            "definition_preview": "veri haberleşme hattı",
        }
        e_grade, e_src, _, _, e_flags = _propose_element_relevance(eq_ambig, cand_divergent)
        self.assertEqual(e_grade, 1)
        self.assertEqual(e_src, "ai_assisted_contextual_assessment")
        self.assertEqual(e_flags["contextual_compatibility"], "divergent")

        # Technical synonym cluster match -> grade >= 2
        eq_syn = {
            "query_text": "Algılayıcı",
            "anchor_element_name_norm": "sensör",
            "contextually_ambiguous": False,
            "technical_context": "Patent P0257 (akışkan tahliye sistemi) | sıcaklık ölçümü",
        }
        cand_syn = {
            "element_name": "sensör ünitesi",
            "title": "termal kontrol sistemi",
            "definition_preview": "sıcaklık algılama elemanı",
        }
        s_grade, _, _, _, s_flags = _propose_element_relevance(eq_syn, cand_syn)
        self.assertGreaterEqual(s_grade, 2)
        self.assertTrue(s_flags["functional_correspondence"])


if __name__ == "__main__":
    unittest.main()
