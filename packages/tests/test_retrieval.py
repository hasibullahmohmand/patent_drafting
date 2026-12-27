"""Retrieval, leakage, metrics and weak-benchmark tests on a synthetic corpus."""

import math

import pytest

from evaluation.benchmarks.weak_retrieval import build_weak_benchmark
from evaluation.retrieval_metrics import evaluate_run, hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from rag.retrieval.corpus import CorpusEntry, family_key
from rag.retrieval.lexical import BM25Retriever, ExactNameRetriever, reciprocal_rank_fusion
from rag.retrieval.queries import LeakageFilter, RetrievalQuery, build_query_text, missing_context
from rag.retrieval.specificity import specificity_flags
from rag.retrieval.text import tokenize


def entry(n, name, text, project):
    return CorpusEntry(
        definition_id=f"def_{n:03d}", element_id=f"el_{project}_{name}", document_id=f"doc_{project}",
        parent_project_code=project, family_key=family_key(project), element_name=name,
        element_name_normalized=name.lower(), definition_text=text, definition_text_normalized=text,
        patent_title="örnek", cooccurring_elements=("gövde", "conta"),
    )


@pytest.fixture
def corpus():
    return [
        entry(0, "conta", "Gövde (10) ile kapak arasında sızdırmazlık sağlayan bir conta (12)", "P9001"),
        entry(1, "conta", "Sıvı kaçağını önleyen elastik conta", "P9002"),
        entry(2, "pompa", "Yağı hazneden çeken bir pompa", "P9002"),
        entry(3, "conta", "Sıvı kaçağını önleyen elastik conta", "P9003A2_1"),
        entry(4, "flanş", "Boru uçlarını birleştiren flanş", "P9003A2_2"),
        entry(5, "sızdırmazlık elemanı", "Sıvı kaçağını önleyen elastik eleman", "P9004"),
    ]


def test_tokenizer_f5_and_turkish_casing():
    assert tokenize("Sızdırmazlığı SAĞLAYAN İç Conta ve") == ["sızdı", "iç", "conta"]
    assert tokenize("IŞIK", stem="none") == ["ışık"]


def test_exact_bm25_and_rrf(corpus):
    r1 = ExactNameRetriever(corpus)
    assert [i for i, _ in r1.search("CONTA", 10)] == [0, 1, 3]
    bm25 = BM25Retriever(corpus)
    top = bm25.search("sıvı kaçağı elastik", 3)
    assert {i for i, _ in top[:3]} == {1, 3, 5}
    fused = reciprocal_rank_fusion([[(1, 9.0), (2, 1.0)], [(2, 5.0), (1, 4.0)]], 10)
    assert math.isclose(fused[0][1], 1 / 61 + 1 / 62)


def test_leakage_filter_family_and_duplicates(corpus):
    q = RetrievalQuery("q1", "t", family_key("P9003A2_9"), "conta", held_out_texts=frozenset({"Sıvı kaçağını önleyen elastik conta"}))
    allowed = LeakageFilter(corpus).allowed_fn(q)
    assert [i for i in range(len(corpus)) if allowed(i)] == [0, 2, 5]
    audit = LeakageFilter(corpus).audit(q)
    assert audit == {"excluded_same_family": 2, "excluded_cross_partition_exact_duplicates": 1}


def test_query_variants():
    q = RetrievalQuery("q", "t", None, "conta", "Bir vana", "sızdırmazlık", ("gövde", "kapak"))
    assert build_query_text(q, "A") == "conta"
    assert build_query_text(q, "B") == "conta | Bir vana"
    assert build_query_text(q, "D") == "conta | sızdırmazlık | Bir vana"
    assert build_query_text(q, "E").endswith("İlgili unsurlar: gövde, kapak")
    assert missing_context(RetrievalQuery("q", "t", None, "conta"), "E") == ["invention_title", "technical_explanation", "related_elements"]


def test_metrics_known_values():
    ranked, qrels = ["a", "b", "c"], {"b": 2, "c": 1, "z": 2}
    assert hit_at_k(ranked, qrels, 1) == 0 and hit_at_k(ranked, qrels, 2) == 1
    assert precision_at_k(ranked, qrels, 2) == 0.5 and recall_at_k(ranked, qrels, 3) == 0.5
    assert reciprocal_rank(ranked, qrels, 10) == 0.5
    dcg = 3 / math.log2(3) + 1 / math.log2(4)
    idcg = 3 + 3 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(ranked, qrels, 3), dcg / idcg)
    assert evaluate_run({"q": ranked, "empty": ["x"]}, {"q": qrels})["summary"]["evaluated_queries"] == 1


def test_weak_benchmark_is_deterministic_and_cross_family(corpus):
    q1, r1, s1 = build_weak_benchmark(corpus, n_queries=10, seed=7)
    q2, r2, _ = build_weak_benchmark(corpus, n_queries=10, seed=7)
    assert [q.query_id for q in q1] == [q.query_id for q in q2] and r1 == r2
    assert s1["label_type"] == "automatic_weak_labels_not_ground_truth"
    for q in q1:
        fam = q.family_key
        for did in r1[q.query_id]:
            e = next(c for c in corpus if c.definition_id == did)
            assert e.family_key != fam and e.definition_text_normalized not in q.held_out_texts


def test_specificity_flags():
    flags = specificity_flags("Gövde (10) üzerinde yer alan 5 mm kalınlığında alüminyum conta (12)", own_reference="12")
    assert set(flags["specificity_markers"]) == {"refers_to_other_elements", "dimension_or_quantity", "placement_or_connection", "material"}
    assert specificity_flags("Sıvı kaçağını önleyen elastik conta")["potentially_reusable_general"]


def test_pilot_query_roundtrip_and_overwrite_guard(tmp_path):
    import json

    import pytest

    from evaluation.experiments.retrieval_experiment import (
        RetrievalConfig, load_queries, query_to_record, run_retrieval_experiment)
    from rag.retrieval.queries import RetrievalQuery

    q = RetrievalQuery("pilot_x", "pilot_case_elements.v1", "P9001", "Gövde", "Başlık", "Açıklama",
                       ("Kapak", "Conta"), frozenset({"tanım bir", "tanım iki"}), {"case_id": "synthetic:P9001"})
    path = tmp_path / "pilot_queries.jsonl"
    path.write_text(json.dumps(query_to_record(q), ensure_ascii=True) + "\n", encoding="utf-8")
    assert load_queries(path) == [q]

    out = tmp_path / "run"
    out.mkdir()
    (out / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_retrieval_experiment(RetrievalConfig(kb_dir=tmp_path, output_dir=out))
