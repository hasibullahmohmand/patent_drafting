"""Controlled Scientific Benchmark: BM25 vs BGE-M3 vs Qwen3-Embedding-0.6B (Section 5.1)."""

from __future__ import annotations

import json
import math
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from patent_api.config import load_database_settings
from patent_api.db.connection import connect_database
from patent_api.embedding_cli import create_embedding_provider
from patent_api.repositories.corporate_repository import PostgresCorporateKnowledgeRepository
from patent_api.repositories.dense_retrieval_repository import PostgresDenseRetrievalRepository
from patent_api.repositories.embedding_unit_of_work import PostgresEmbeddingUnitOfWorkFactory
from patent_api.repositories.source_unit_of_work import PostgresSourceUnitOfWorkFactory

from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.models.gateway import ModelGateway
from packages.models.registry import ModelRegistry
from packages.rag.bm25 import BM25IndexBuilder, LexicalRetrievalService
from packages.rag.dense_retrieval import DenseRetrievalService
from packages.rag.hybrid_retrieval import HybridConfig, HybridRetrievalService

REPO_ROOT = Path(__file__).resolve().parents[1]

# Versioned synthetic/provisional technical patent query set (zero corporate text copied!)
BENCHMARK_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "qid": "Q01",
        "category": "paraphrase_tr",
        "element_name": "Termal Algılayıcı",
        "text": "Akış hattındaki yakıt sıcaklığını ölçen termal algılayıcı",
        "expected_keywords": ("sıcaklık", "sensör", "termal", "algılayıcı"),
    },
    {
        "qid": "Q02",
        "category": "paraphrase_tr",
        "element_name": "Akış Kontrol Valfi",
        "text": "Akışkan debisini basınç farkına göre ayarlayan oransal vana",
        "expected_keywords": ("valf", "vana", "akış", "basınç"),
    },
    {
        "qid": "Q03",
        "category": "structural_tr",
        "element_name": "Taşıyıcı Gövde",
        "text": "Alt bileşenleri koruyan ve dış yükleri taşıyan ana yapısal mahfaza",
        "expected_keywords": ("gövde", "mahfaza", "yapı", "kasa"),
    },
    {
        "qid": "Q04",
        "category": "control_tr",
        "element_name": "Elektronik Kontrol Birimi",
        "text": "Sensör sinyallerini işleyerek tahrik komutu üreten kontrolör",
        "expected_keywords": ("kontrol", "ünite", "işlemci", "birim"),
    },
    {
        "qid": "Q05",
        "category": "fastener_tr",
        "element_name": "Bağlantı Elemanı",
        "text": "İki mekanik parçayı sökülebilir şekilde sabitleyen kilitleme pimi",
        "expected_keywords": ("pim", "bağlantı", "sabitle", "kilit", "civata"),
    },
    {
        "qid": "Q06",
        "category": "sealing_tr",
        "element_name": "Sızdırmazlık Elemanı",
        "text": "Yüksek basınçlı kanalda akışkan kaçağını önleyen elastomer conta",
        "expected_keywords": ("conta", "sızdırmazlık", "keçe", "o-ring"),
    },
    {
        "qid": "Q07",
        "category": "multilingual_en",
        "element_name": "Hydraulic Actuator",
        "text": "Hydraulic linear actuator converting fluid pressure into mechanical motion",
        "expected_keywords": ("aktüatör", "eyleyici", "hidrolik", "piston", "tahrik"),
    },
    {
        "qid": "Q08",
        "category": "multilingual_en",
        "element_name": "Heat Exchanger",
        "text": "Thermal heat exchanger transferring heat between two separate fluid streams",
        "expected_keywords": ("ısı", "eşanjör", "soğutma", "soğutucu", "değiştirici"),
    },
    {
        "qid": "Q09",
        "category": "power_tr",
        "element_name": "Elektrik Motoru",
        "text": "Elektrik enerjisini dönme hareketine çeviren fırçasız tahrik motoru",
        "expected_keywords": ("motor", "tahrik", "elektrik", "dönme"),
    },
    {
        "qid": "Q10",
        "category": "aero_tr",
        "element_name": "Kanat Yüzeyi",
        "text": "Hava aracında kaldırma kuvveti ve aerodinamik kontrol sağlayan kanatçık",
        "expected_keywords": ("kanat", "aerodinamik", "yüzey", "kontrol"),
    },
    {
        "qid": "Q11",
        "category": "hard_negative_no_match",
        "element_name": "Biyolojik Enzim",
        "text": "DNA polimeraz zincir reaksiyonu katalizörü ve ribozom sentezi",
        "expected_keywords": (),
    },
    {
        "qid": "Q12",
        "category": "hard_negative_no_match",
        "element_name": "Mutfak Fırını",
        "text": "Ekmek hamuru mayalama ve pasta pişirme tepsisi",
        "expected_keywords": (),
    },
)


def _is_provisional_hit(element_name: str, definition: str, keywords: tuple[str, ...]) -> bool:
    if not keywords:
        return False
    blob = f"{element_name} {definition}".lower()
    return any(k in blob for k in keywords)


def _compute_metrics(ranks: list[int | None], k: int) -> dict[str, float]:
    n = len(ranks)
    if n == 0:
        return {f"recall_at_{k}": 0.0, f"mrr_at_{k}": 0.0, f"ndcg_at_{k}": 0.0}
    rec = sum(1 for r in ranks if r is not None and r <= k) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None and r <= k) / n
    ndcg = sum((1.0 / math.log2(r + 1)) for r in ranks if r is not None and r <= k) / n
    return {
        f"recall_at_{k}": round(rec, 4),
        f"mrr_at_{k}": round(mrr, 4),
        f"ndcg_at_{k}": round(ndcg, 4),
    }


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    settings = load_database_settings(REPO_ROOT / ".env")
    source_uow = PostgresSourceUnitOfWorkFactory(settings)
    emb_uow = PostgresEmbeddingUnitOfWorkFactory(settings)

    @contextmanager
    def _exec_factory():
        with connect_database(settings, autocommit=False) as c:
            yield PostgresDenseRetrievalRepository(c)

    # 1. Verify exact post-Qwen DB integrity & BGE baseline preservation
    with connect_database(settings, autocommit=False) as conn:
        cur = conn.cursor()
        bge_md5 = cur.execute(
            "SELECT md5(string_agg(concat(id, input_sha256), chr(44) ORDER BY id)) AS h "
            "FROM corporate.embedding_records WHERE embedding_model_id = 1"
        ).fetchone()["h"]
        bge_bind_md5 = cur.execute(
            "SELECT md5(string_agg(concat(search_representation_id, embedding_record_id), "
            "chr(44) ORDER BY search_representation_id)) AS h "
            "FROM corporate.representation_embeddings WHERE embedding_model_id = 1"
        ).fetchone()["h"]
        model_rows = [
            dict(r)
            for r in cur.execute(
                "SELECT id, model_id, model_revision, config_fingerprint, artifact_fingerprint, "
                "dimension FROM corporate.embedding_models ORDER BY id"
            ).fetchall()
        ]
        counts_by_model = [
            dict(r)
            for r in cur.execute(
                "SELECT m.id, m.model_id, "
                "(SELECT count(*) FROM corporate.embedding_records er "
                " WHERE er.embedding_model_id = m.id) AS vector_count, "
                "(SELECT count(*) FROM corporate.representation_embeddings re "
                " WHERE re.embedding_model_id = m.id) AS binding_count "
                "FROM corporate.embedding_models m ORDER BY m.id"
            ).fetchall()
        ]
        # Load definition texts for provisional keyword relevance evaluation (kept local only)
        def_lookup = {
            int(r["id"]): (str(r["element_name"]), str(r["definition"]))
            for r in cur.execute(
                "SELECT id, element_name, definition FROM corporate.definitions"
            ).fetchall()
        }

    # 2. Load both models sequentially & measure load time + VRAM
    model_results: dict[str, Any] = {}
    per_query_top1: dict[str, dict[str, int]] = {}

    bm25_services: dict[str, LexicalRetrievalService] = {}
    with connect_database(settings, autocommit=False) as conn:
        corp_repo = PostgresCorporateKnowledgeRepository(conn)
        for rep_enum in (
            SearchRepresentationType.DEFINITION_ONLY,
            SearchRepresentationType.NAME_DEFINITION,
            SearchRepresentationType.CONTEXTUAL,
        ):
            idx = BM25IndexBuilder().build(corp_repo, 1, rep_enum)
            bm25_services[rep_enum.value] = LexicalRetrievalService(idx)

    # Evaluate BM25 baseline across A, B, C
    bm25_metrics: dict[str, Any] = {}
    for rep_val, lex_svc in bm25_services.items():
        ranks: list[int | None] = []
        lat_ms: list[float] = []
        for qd in BENCHMARK_QUERIES:
            q = SearchQuery(
                element_name=qd["element_name"],
                technical_description=qd["text"],
                representation_type=SearchRepresentationType(rep_val),
                top_k=10,
            )
            t0 = time.perf_counter()
            res = lex_svc.search(q)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if qd["expected_keywords"]:
                first_rel = None
                for h in res.hits:
                    en, df = def_lookup.get(h.definition_id, ("", ""))
                    if _is_provisional_hit(en, df, qd["expected_keywords"]):
                        first_rel = h.rank
                        break
                ranks.append(first_rel)
        bm25_metrics[rep_val] = {
            **_compute_metrics(ranks, 1),
            **_compute_metrics(ranks, 5),
            **_compute_metrics(ranks, 10),
            "p50_ms": round(statistics.median(lat_ms), 2),
            "p95_ms": round(sorted(lat_ms)[int(0.95 * (len(lat_ms) - 1))], 2),
        }

    for alias in ("bge-m3", "qwen3-embedding-0.6b"):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t_load = time.perf_counter()
        prov = create_embedding_provider(model=alias, device="cuda", precision="float16")
        load_sec = round(time.perf_counter() - t_load, 2)
        reg = ModelRegistry()
        mkey = reg.register(prov)
        gw = ModelGateway(reg)
        # Warm-up 1 query
        gw.embed(mkey, ("sıcaklık sensörü",), purpose="query")

        rep_out: dict[str, Any] = {}
        for rep_enum in (
            SearchRepresentationType.DEFINITION_ONLY,
            SearchRepresentationType.NAME_DEFINITION,
            SearchRepresentationType.CONTEXTUAL,
        ):
            rep_val = rep_enum.value
            snap = DenseRetrievalService.build_snapshot(
                source_uow_factory=source_uow,
                embedding_uow_factory=emb_uow,
                search_executor_factory=_exec_factory,
                gateway=gw,
                model_key=mkey,
                source_import_id=1,
                representation_type=rep_enum,
            )
            dense_svc = DenseRetrievalService(
                snapshot=snap,
                gateway=gw,
                model_key=mkey,
                search_executor_factory=_exec_factory,
            )
            hybrid_svc = HybridRetrievalService(
                lexical_service=bm25_services[rep_val],
                dense_service=dense_svc,
                config=HybridConfig(rrf_k=60, candidate_pool_size=50),
            )

            dense_ranks: list[int | None] = []
            hybrid_ranks: list[int | None] = []
            dense_lat: list[float] = []
            hybrid_lat: list[float] = []
            hard_neg_top1_sims: list[float] = []
            pos_top1_sims: list[float] = []

            for qd in BENCHMARK_QUERIES:
                q = SearchQuery(
                    element_name=qd["element_name"],
                    technical_description=qd["text"],
                    representation_type=rep_enum,
                    top_k=10,
                )
                t0 = time.perf_counter()
                d_res = dense_svc.search(q)
                dense_lat.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                h_res = hybrid_svc.search(q)
                hybrid_lat.append((time.perf_counter() - t1) * 1000.0)

                if rep_val == "B" and d_res.hits:
                    per_query_top1.setdefault(qd["qid"], {})[alias] = d_res.hits[0].definition_id

                if qd["expected_keywords"]:
                    if d_res.hits:
                        sim_val = getattr(
                            d_res.hits[0], "cosine_similarity", getattr(d_res.hits[0], "score", 0.0)
                        )
                        pos_top1_sims.append(float(sim_val))
                    d_first = next(
                        (
                            h.rank
                            for h in d_res.hits
                            if _is_provisional_hit(
                                *def_lookup.get(h.definition_id, ("", "")),
                                qd["expected_keywords"],
                            )
                        ),
                        None,
                    )
                    h_first = next(
                        (
                            h.rank
                            for h in h_res.hits
                            if _is_provisional_hit(
                                *def_lookup.get(h.definition_id, ("", "")),
                                qd["expected_keywords"],
                            )
                        ),
                        None,
                    )
                    dense_ranks.append(d_first)
                    hybrid_ranks.append(h_first)
                elif d_res.hits:
                    sim_val = getattr(
                        d_res.hits[0], "cosine_similarity", getattr(d_res.hits[0], "score", 0.0)
                    )
                    hard_neg_top1_sims.append(float(sim_val))

            rep_out[rep_val] = {
                "corpus_fingerprint": snap.corpus_fingerprint,
                "embedding_model_id": snap.embedding_model_id,
                "dense": {
                    **_compute_metrics(dense_ranks, 1),
                    **_compute_metrics(dense_ranks, 5),
                    **_compute_metrics(dense_ranks, 10),
                    "p50_ms": round(statistics.median(dense_lat), 2),
                    "p95_ms": round(sorted(dense_lat)[int(0.95 * (len(dense_lat) - 1))], 2),
                    "mean_pos_top1_sim": round(statistics.mean(pos_top1_sims), 4)
                    if pos_top1_sims
                    else None,
                    "mean_hard_neg_top1_sim": round(statistics.mean(hard_neg_top1_sims), 4)
                    if hard_neg_top1_sims
                    else None,
                },
                "hybrid_rrf": {
                    **_compute_metrics(hybrid_ranks, 1),
                    **_compute_metrics(hybrid_ranks, 5),
                    **_compute_metrics(hybrid_ranks, 10),
                    "p50_ms": round(statistics.median(hybrid_lat), 2),
                    "p95_ms": round(sorted(hybrid_lat)[int(0.95 * (len(hybrid_lat) - 1))], 2),
                },
            }

        vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        model_results[alias] = {
            "model_id": prov.config.model_id,
            "revision": prov.config.revision,
            "config_fingerprint": prov.config.fingerprint,
            "artifact_fingerprint": prov.artifact_fingerprint,
            "load_seconds": load_sec,
            "peak_vram_mb": vram_mb,
            "representations": rep_out,
        }
        del prov
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    disagreements = [
        qid
        for qid, mapping in sorted(per_query_top1.items())
        if len(set(mapping.values())) > 1
    ]

    payload = {
        "benchmark_version": "qwen-vs-bge-v1",
        "relevance_label_kind": "provisional_synthetic_keyword_qrels",
        "query_count": len(BENCHMARK_QUERIES),
        "positive_query_count": sum(1 for q in BENCHMARK_QUERIES if q["expected_keywords"]),
        "hard_negative_query_count": sum(
            1 for q in BENCHMARK_QUERIES if not q["expected_keywords"]
        ),
        "db_integrity": {
            "bge_records_md5": bge_md5,
            "bge_bindings_md5": bge_bind_md5,
            "models": model_rows,
            "counts_by_model": counts_by_model,
        },
        "bm25": bm25_metrics,
        "models": model_results,
        "top1_disagreement_qids_rep_B": disagreements,
    }
    out_path = REPO_ROOT / "docs" / "experiments" / "qwen_vs_bge_benchmark.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
