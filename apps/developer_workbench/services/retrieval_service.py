"""Unified retrieval orchestration reusing packages/rag/* with anti-leakage, cache & trace."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping, Sequence

from apps.developer_workbench.services.anti_leakage import (
    SourceIdentityResolution,
    assert_no_leaked_patents,
    assert_retrieval_allowed,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder, _utc_now_iso
from packages.models.embeddings.config import load_embedding_config
from packages.models.embeddings.factory import get_model_spec
from packages.models.embeddings.qwen import (
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
)
from packages.models.rerankers.config import load_reranker_config
from packages.models.rerankers.factory import create_reranker_provider
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.retrieval import SemanticRetrievalService
from packages.rag.search.bm25 import (
    BM25Config,
    BM25SearchService,
    build_element_lexical_query,
    build_patent_lexical_query,
)
from packages.rag.search.fusion import RRFConfig, reciprocal_rank_fusion
from packages.rag.search.reranking import CrossEncoderRerankingService
from packages.rag.search.semantic import (
    format_element_query_for_formulation,
    format_patent_query_text,
)

PATENT_SQL_TEMPLATE = (
    "SELECT p.id, p.patent_code, p.file_name, p.title, p.all_elements, pe.embedded_text, "
    "(pe.embedding <=> %s::vector) AS cosine_distance, "
    "(1.0 - (pe.embedding <=> %s::vector)) AS cosine_similarity "
    "FROM patent_embeddings pe JOIN patents p ON p.id = pe.patent_id "
    "WHERE pe.model_id = %s AND pe.representation_id = %s [filters] "
    "ORDER BY cosine_distance ASC, p.id ASC LIMIT %s;"
)

ELEMENT_SQL_TEMPLATE = (
    "WITH ranked AS (SELECT DISTINCT ON (pe.id) pe.id, pe.element_name, pe.reference_number, "
    "p.id AS patent_id, p.patent_code, p.title, de.definition_id, de.embedded_text, "
    "(de.embedding <=> %s::vector) AS cosine_distance, "
    "(1.0 - (de.embedding <=> %s::vector)) AS cosine_similarity "
    "FROM definition_embeddings de JOIN element_definitions ed ON ed.id = de.definition_id "
    "JOIN patent_elements pe ON pe.id = ed.element_id JOIN patents p ON p.id = pe.patent_id "
    "WHERE de.model_id = %s AND de.representation_id = %s [filters] "
    "ORDER BY pe.id ASC, cosine_distance ASC, de.definition_id ASC) "
    "SELECT * FROM ranked ORDER BY cosine_distance ASC, element_id ASC LIMIT %s;"
)


@dataclass(frozen=True)
class PatentRetrievalParams:
    """Validated configuration for Stage 6 Patent-Level Retrieval."""

    query_formulation: str = "all_elements"  # all_elements | title_all_elements
    candidate_representation: str = "all_elements"  # all_elements | title_all_elements
    retrieval_strategy: str = "hybrid_rrf"  # semantic | bm25 | hybrid_rrf
    model_key: str = "embeddinggemma-2-hf-fp32"
    semantic_depth: int = 50
    lexical_representation: str = "all_elements"
    bm25_depth: int = 50
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    rrf_semantic_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    enable_reranker: bool = False
    rerank_depth: int = 20
    rerank_query_representation: str = "all_elements"
    rerank_candidate_representation: str = "all_elements"
    rerank_batch_size: int = 16
    rerank_max_length: int = 1024
    top_k: int = 20

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class ElementRetrievalParams:
    """Validated configuration for Stage 8 Element-Level Retrieval."""

    scope_mode: str = "entire_corpus"  # entire_corpus | top_n_patents | all_retrieved_patents | manual_patents
    top_n_patents: int = 10
    query_formulation: str = "element_name_only"  # element_name_only | element_plus_all_elements
    candidate_representation: str = "name_only"
    retrieval_strategy: str = "hybrid_rrf"  # semantic | bm25 | hybrid_rrf
    model_key: str = "qwen3-embedding-0.6b-hf-fp16"
    semantic_depth: int = 50
    lexical_representation: str = "name_only"
    bm25_depth: int = 50
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    rrf_semantic_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    enable_reranker: bool = False
    rerank_depth: int = 20
    rerank_query_representation: str = "element_name_only"
    rerank_candidate_representation: str = "name_only"
    rerank_batch_size: int = 16
    rerank_max_length: int = 1024
    top_k: int = 20

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def resolve_element_scope_patent_ids(
    params: ElementRetrievalParams,
    *,
    stage6_ranking: Sequence[Mapping[str, Any]] = (),
    stage7_selected_ids: Sequence[int] = (),
) -> tuple[list[int] | None, str]:
    """Compute pre-Top-K patent_ids filter list for Stage 8 search scopes."""
    if params.scope_mode == "entire_corpus":
        return None, "Entire eligible historical corpus (no patent_ids restriction)"
    if params.scope_mode == "top_n_patents":
        ids = [int(r["patent_id"]) for r in stage6_ranking[: max(1, params.top_n_patents)] if r.get("patent_id") is not None]
        return list(dict.fromkeys(ids)), f"Top-{params.top_n_patents} patents from Stage 6 ({len(ids)} patents)"
    if params.scope_mode == "all_retrieved_patents":
        ids = [int(r["patent_id"]) for r in stage6_ranking if r.get("patent_id") is not None]
        return list(dict.fromkeys(ids)), f"All retrieved patents from Stage 6 ({len(ids)} patents)"
    if params.scope_mode == "manual_patents":
        ids = list(dict.fromkeys(int(x) for x in stage7_selected_ids))
        return ids, f"Manually selected patents from Stage 7 ({len(ids)} patents)"
    raise ValueError(f"Unsupported scope_mode {params.scope_mode!r}.")


def _format_rerank_patent_text(cand: Mapping[str, Any], rep: str) -> str:
    elems = ", ".join(cand.get("all_elements") or [])
    title = cand.get("title") or ""
    if rep == "title_all_elements" and title:
        return f"Başlık: {title}\nUnsurlar: {elems}"
    return str(cand.get("embedded_text") or elems)


def _format_rerank_element_text(cand: Mapping[str, Any], rep: str) -> str:
    name = str(cand.get("element_name") or "")
    title = str(cand.get("title") or "")
    defs = cand.get("definitions") or []
    joined_defs = " ".join(str(d.get("definition") or "").strip() for d in defs if d.get("definition"))
    if not joined_defs and cand.get("definition_preview"):
        joined_defs = str(cand["definition_preview"])
    elems = ", ".join(cand.get("all_elements") or [])
    if rep == "name_only":
        return f"Unsur İsmi: {name}"
    if rep == "name_definition":
        return f"Unsur İsmi: {name}\nTanım: {joined_defs}" if joined_defs else f"Unsur İsmi: {name}"
    if rep == "name_definition_title":
        parts = [f"Tarifname Başlığı: {title}"] if title else []
        parts.append(f"Unsur İsmi: {name}")
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        return "\n".join(parts)
    if rep == "name_definition_elements":
        parts = [f"Unsur İsmi: {name}"]
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        if elems:
            parts.append(f"Tarifnamede Geçen Tüm Unsurlar: {elems}")
        return "\n".join(parts)
    if rep == "full_context":
        parts = [f"Tarifname Başlığı: {title}"] if title else []
        parts.append(f"Unsur İsmi: {name}")
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        if elems:
            parts.append(f"Tarifnamede Geçen Tüm Unsurlar: {elems}")
        return "\n".join(parts)
    return str(cand.get("embedded_text") or name)


class WorkbenchRetrievalService:
    """Adapter invoking actual ``packages/rag`` engines with leakage guards, cache & trace."""

    def __init__(
        self,
        *,
        cache: WorkbenchCacheStore,
        semantic_service: SemanticRetrievalService | None = None,
        bm25_service_cache: dict[tuple[str, str, float, float], BM25SearchService] | None = None,
        reranker_service: CrossEncoderRerankingService | None = None,
        corpus_snapshot_hash: str = "unknown",
        dsn: str | None = None,
        env_file: str = ".env",
    ) -> None:
        self.cache = cache
        self._semantic_service = semantic_service
        self._bm25_cache = bm25_service_cache if bm25_service_cache is not None else {}
        self._reranker_service = reranker_service
        self.corpus_snapshot_hash = corpus_snapshot_hash
        self.dsn = dsn
        self.env_file = env_file

    def _get_semantic(self) -> SemanticRetrievalService:
        if self._semantic_service is None:
            self._semantic_service = SemanticRetrievalService(dsn=self.dsn, env_file=self.env_file)
        return self._semantic_service

    def _get_bm25(self, pat_rep: str, elem_rep: str, k1: float, b: float) -> BM25SearchService:
        key = (pat_rep, elem_rep, round(float(k1), 4), round(float(b), 4))
        if key not in self._bm25_cache:
            self._bm25_cache[key] = BM25SearchService.from_postgres(
                dsn=self.dsn,
                env_file=self.env_file,
                patent_representation=pat_rep,
                element_representation=elem_rep,
                config=BM25Config(k1=float(k1), b=float(b)),
            )
        return self._bm25_cache[key]

    def _get_reranker(self, *, max_length: int, batch_size: int) -> CrossEncoderRerankingService:
        if self._reranker_service is not None:
            self._reranker_service.max_length = int(max_length)
            self._reranker_service.cache = self.cache.bge_cache
            return self._reranker_service
        cfg = load_reranker_config(env_file=self.env_file, require_base_url=True)
        provider = create_reranker_provider(cfg)
        return CrossEncoderRerankingService(
            provider,
            model_id=cfg.model,
            max_length=int(max_length),
            normalize=cfg.normalize,
            cache=self.cache.bge_cache,
        )

    def _build_patent_cache_payload(
        self,
        elements: Sequence[str],
        title: str | None,
        params: PatentRetrievalParams,
        resolution: SourceIdentityResolution,
    ) -> dict[str, Any]:
        formatted_q = format_patent_query_text(
            elements,
            representation_name=params.query_formulation,
            title=title,
        )
        return {
            "stage": "patent_retrieval",
            "formatted_query_text": formatted_q,
            "params": params.to_dict(),
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
            "exclude_patent_ids": list(resolution.excluded_db_patent_ids),
        }

    def estimate_patent_remote_calls(
        self,
        elements: Sequence[str],
        title: str | None,
        params: PatentRetrievalParams,
        resolution: SourceIdentityResolution,
    ) -> dict[str, Any]:
        """Dry-run cache estimate before executing Stage 6 (zero remote calls)."""
        payload = self._build_patent_cache_payload(elements, title, params, resolution)
        stage_hit = self.cache.check_stage("patent_retrieval", payload)
        vec_hit = "N/A"
        est_embed = 0
        if params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
            spec = get_model_spec(params.model_key)
            q_text = payload["formatted_query_text"]
            instr = (
                DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION
                if params.model_key == "qwen3-embedding-0.6b-hf-fp16"
                else None
            )
            vl = self.cache.get_query_vector(
                model_key=params.model_key,
                model_identity=spec.model_id,
                model_revision=None,
                formatted_query_text=q_text,
                instruction=instr,
            )
            vec_hit = vl.status
            est_embed = 0 if (stage_hit.status == "HIT" or vl.status == "HIT") else 1
        est_bge = (
            0
            if (not params.enable_reranker or stage_hit.status == "HIT")
            else params.rerank_depth
        )
        return {
            "stage_cache_status": stage_hit.status,
            "saved_at": stage_hit.original_timestamp,
            "query_vector_cache_status": vec_hit,
            "estimated_embedding_calls": est_embed,
            "estimated_bge_pairs_max": est_bge,
        }

    def run_patent_retrieval(
        self,
        elements: Sequence[str],
        *,
        title: str | None,
        params: PatentRetrievalParams,
        resolution: SourceIdentityResolution,
        recorder: ExecutionTraceRecorder,
        force_recompute: bool = False,
        model_revision: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute Stage 6 Patent-Level Retrieval with strict pre-Top-K exclusions."""
        assert_retrieval_allowed(resolution)
        deduped = dedupe_elements_preserve_order(elements)
        if not deduped:
            raise ValueError("Cannot run patent retrieval with an empty Unsur list.")

        formatted_sem_q = format_patent_query_text(
            deduped,
            representation_name=params.query_formulation,
            title=title,
        )
        formatted_lex_q = build_patent_lexical_query(
            deduped,
            representation=params.lexical_representation,
            title=title,
        )
        excl_ids = list(resolution.excluded_db_patent_ids)
        cache_payload = self._build_patent_cache_payload(deduped, title, params, resolution)

        if not force_recompute:
            hit = self.cache.check_stage(
                "patent_retrieval",
                cache_payload,
                model_revision=model_revision,
                instance_fingerprint=instance_fingerprint,
            )
            if hit.status == "HIT" and isinstance(hit.payload, dict):
                # Re-verify anti-leakage even on cached entries!
                assert_no_leaked_patents(
                    [int(r["patent_id"]) for r in hit.payload.get("final_ranking", []) if r.get("patent_id") is not None],
                    resolution,
                    stage_label="patent_retrieval_cache_replay",
                )
                recorder.record(
                    stage_name="patent_retrieval",
                    operation_status="cached",
                    service_or_agent="WorkbenchRetrievalService.run_patent_retrieval",
                    symbol_obj=WorkbenchRetrievalService.run_patent_retrieval,
                    cache_hit=True,
                    model=params.model_key if params.retrieval_strategy != "bm25" else "bm25",
                    config_snapshot={"saved_at": hit.original_timestamp, "cache_key": hit.cache_key},
                    retrieval_details={
                        "serialized_query": formatted_sem_q,
                        "candidate_representation": params.candidate_representation,
                        "exclude_patent_ids": excl_ids,
                        "cache_status": "HIT",
                    },
                )
                return {**hit.payload, "cache_hit": True, "cache_saved_at": hit.original_timestamp, "cache_key": hit.cache_key}

        t_total = time.perf_counter()
        semantic_rows: list[dict[str, Any]] = []
        bm25_rows: list[dict[str, Any]] = []
        rrf_rows: list[dict[str, Any]] = []
        reranked_rows: list[dict[str, Any]] = []
        latencies: dict[str, float | None] = {
            "embedding": None,
            "semantic_db": None,
            "bm25": None,
            "rrf": None,
            "bge": None,
        }
        vec_cache_hit = False
        vector_dims: int | None = None
        used_model_id: int | None = None
        used_rep_id: int | None = None

        # 1. Semantic Search
        if params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
            sem_svc = self._get_semantic()
            spec = get_model_spec(params.model_key)
            instr = (
                DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION
                if params.model_key == "qwen3-embedding-0.6b-hf-fp16"
                else None
            )
            vec_lookup = None if force_recompute else self.cache.get_query_vector(
                model_key=params.model_key,
                model_identity=spec.model_id,
                model_revision=model_revision,
                formatted_query_text=formatted_sem_q,
                instruction=instr,
                instance_fingerprint=instance_fingerprint,
            )
            if vec_lookup is not None and vec_lookup.status == "HIT":
                q_vec = list(vec_lookup.payload)
                latencies["embedding"] = 0.0
                vec_cache_hit = True
            else:
                _, q_vec, embed_s = sem_svc.embed_patent_query(
                    deduped,
                    model_key=params.model_key,
                    query_representation=params.query_formulation,
                    title=title,
                )
                latencies["embedding"] = round(embed_s, 4)
                self.cache.save_query_vector(
                    model_key=params.model_key,
                    model_identity=spec.model_id,
                    model_revision=model_revision,
                    formatted_query_text=formatted_sem_q,
                    vector=q_vec,
                    instruction=instr,
                    instance_fingerprint=instance_fingerprint,
                )
            vector_dims = len(q_vec)
            s_resp = sem_svc.retrieve_similar_patents(
                deduped,
                model_key=params.model_key,
                representation_name=params.candidate_representation,
                query_representation=params.query_formulation,
                precomputed_query_vector=q_vec,
                title=title,
                top_k=params.semantic_depth,
                exclude_patent_ids=excl_ids or None,
            )
            latencies["semantic_db"] = round(s_resp.db_retrieval_latency_seconds, 4)
            assert_no_leaked_patents([r.patent_id for r in s_resp.results], resolution, stage_label="patent_semantic")
            for r in s_resp.results:
                used_model_id = r.model_id
                used_rep_id = r.representation_id
                semantic_rows.append(
                    {
                        "candidate_id": f"PAT_{r.patent_id}",
                        "patent_id": r.patent_id,
                        "patent_code": r.patent_code,
                        "file_name": r.file_name,
                        "title": r.title,
                        "all_elements": list(r.all_elements),
                        "embedded_text": getattr(r, "embedded_text", ""),
                        "cosine_distance": round(r.cosine_distance, 6),
                        "cosine_similarity": round(r.cosine_similarity, 6),
                        "semantic_rank": r.rank,
                        "rank": r.rank,
                        "provenance": "semantic_only",
                    }
                )
            recorder.record(
                stage_name="patent_retrieval",
                operation_status="executed",
                service_or_agent="SemanticRetrievalService.retrieve_similar_patents",
                symbol_obj=SemanticRetrievalService.retrieve_similar_patents,
                model=params.model_key,
                cache_hit=vec_cache_hit,
                retrieval_details={
                    "serialized_query": formatted_sem_q,
                    "model_id": used_model_id,
                    "representation_id": used_rep_id,
                    "representation_name": params.candidate_representation,
                    "db_table": "patent_embeddings",
                    "effective_filters": {"exclude_patent_ids": excl_ids},
                    "vector_dims": vector_dims,
                    "candidate_count": len(semantic_rows),
                    "sql_template": PATENT_SQL_TEMPLATE,
                    "sanitized_sql_params": {
                        "model_id": used_model_id,
                        "representation_id": used_rep_id,
                        "exclude_patent_ids": excl_ids,
                        "limit": params.semantic_depth,
                    },
                },
                latency_seconds=(latencies["embedding"] or 0.0) + (latencies["semantic_db"] or 0.0),
            )

        # 2. BM25 Search
        if params.retrieval_strategy in {"bm25", "hybrid_rrf"}:
            t_b = time.perf_counter()
            bm25_svc = self._get_bm25(
                params.lexical_representation,
                "name_only",
                params.bm25_k1,
                params.bm25_b,
            )
            hits = bm25_svc.search_patents(
                deduped,
                title=title,
                query_representation=params.lexical_representation,
                top_k=params.bm25_depth,
                exclude_patent_ids=excl_ids or None,
            )
            latencies["bm25"] = round(time.perf_counter() - t_b, 4)
            assert_no_leaked_patents([h.patent_id for h in hits], resolution, stage_label="patent_bm25")
            for h in hits:
                bm25_rows.append(
                    {
                        **h.to_dict(),
                        "bm25_rank": h.rank,
                        "provenance": "bm25_only",
                    }
                )
            recorder.record(
                stage_name="patent_retrieval",
                operation_status="executed",
                service_or_agent="BM25SearchService.search_patents",
                symbol_obj=BM25SearchService.search_patents,
                model="BM25Okapi",
                retrieval_details={
                    "serialized_query": formatted_lex_q,
                    "lexical_representation": params.lexical_representation,
                    "effective_filters": {"exclude_patent_ids": excl_ids},
                    "k1": params.bm25_k1,
                    "b": params.bm25_b,
                    "candidate_count": len(bm25_rows),
                },
                latency_seconds=latencies["bm25"] or 0.0,
            )

        # 3. RRF Fusion
        if params.retrieval_strategy == "hybrid_rrf":
            t_r = time.perf_counter()
            rrf_cfg = RRFConfig(
                k_rrf=params.rrf_k,
                semantic_weight=params.rrf_semantic_weight,
                bm25_weight=params.rrf_bm25_weight,
                semantic_candidate_depth=params.semantic_depth,
                bm25_candidate_depth=params.bm25_depth,
            )
            fused = reciprocal_rank_fusion(
                semantic_rows,
                bm25_rows,
                config=rrf_cfg,
                top_k=max(params.top_k, params.rerank_depth),
            )
            latencies["rrf"] = round(time.perf_counter() - t_r, 4)
            rrf_rows = [c.to_dict() for c in fused]
            assert_no_leaked_patents([int(r["patent_id"]) for r in rrf_rows], resolution, stage_label="patent_rrf")
            recorder.record(
                stage_name="patent_retrieval",
                operation_status="executed",
                service_or_agent="reciprocal_rank_fusion",
                symbol_obj=reciprocal_rank_fusion,
                retrieval_details={
                    "rrf_params": rrf_cfg.to_dict(),
                    "candidate_count": len(rrf_rows),
                },
                latency_seconds=latencies["rrf"] or 0.0,
            )
            base_candidates = rrf_rows
        elif params.retrieval_strategy == "semantic":
            base_candidates = semantic_rows
        else:
            base_candidates = bm25_rows

        # 4. Optional BGE Cross-Encoder Reranking
        reranker_meta: dict[str, Any] | None = None
        if params.enable_reranker and base_candidates:
            rer_svc = self._get_reranker(
                max_length=params.rerank_max_length,
                batch_size=params.rerank_batch_size,
            )
            prefix = base_candidates[: params.rerank_depth]
            tail = base_candidates[params.rerank_depth :]
            q_rer = format_patent_query_text(
                deduped,
                representation_name=params.rerank_query_representation,
                title=title,
            )
            cand_texts = {
                str(c["candidate_id"]): _format_rerank_patent_text(c, params.rerank_candidate_representation)
                for c in prefix
            }
            reranked, reranker_meta = rer_svc.rerank(
                q_rer,
                prefix,
                cand_texts,
                final_top_k=len(prefix),
                inference_configuration=f"wb_patent_{params.rerank_max_length}_{params.rerank_candidate_representation}",
            )
            latencies["bge"] = round(float(reranker_meta.get("latency_seconds") or 0.0), 4)
            reranked_rows = [r.to_dict() for r in reranked]
            assert_no_leaked_patents([int(r["patent_id"]) for r in reranked_rows], resolution, stage_label="patent_bge")
            recorder.record(
                stage_name="patent_retrieval",
                operation_status="executed",
                service_or_agent="CrossEncoderRerankingService.rerank",
                symbol_obj=CrossEncoderRerankingService.rerank,
                model=rer_svc.model_id,
                cache_hit=int(reranker_meta.get("scored_pairs", 0)) == 0,
                retrieval_details={
                    "rerank_depth": params.rerank_depth,
                    "query_text_preview": q_rer[:240],
                    "candidate_representation": params.rerank_candidate_representation,
                    "telemetry": reranker_meta,
                    "sample_pair_inputs": [
                        {"candidate_id": cid, "text_preview": txt[:160]}
                        for cid, txt in list(cand_texts.items())[:3]
                    ],
                },
                latency_seconds=latencies["bge"] or 0.0,
            )
            final_rows = (reranked_rows + tail)[: params.top_k]
        else:
            final_rows = base_candidates[: params.top_k]

        # Re-assign clean sequential final_rank without erasing original scores/ranks
        final_normalized: list[dict[str, Any]] = []
        for idx, row in enumerate(final_rows, start=1):
            final_normalized.append({**row, "final_rank": idx})

        result_bundle = {
            "scope": "patent",
            "params": params.to_dict(),
            "formatted_semantic_query": formatted_sem_q,
            "formatted_lexical_query": formatted_lex_q,
            "excluded_patent_ids": excl_ids,
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
            "semantic_ranking": semantic_rows,
            "bm25_ranking": bm25_rows,
            "rrf_ranking": rrf_rows,
            "reranked_ranking": reranked_rows,
            "final_ranking": final_normalized,
            "latencies": {**latencies, "total": round(time.perf_counter() - t_total, 4)},
            "query_vector_cache_hit": vec_cache_hit,
            "reranker_telemetry": reranker_meta,
            "cache_hit": False,
            "cache_saved_at": _utc_now_iso(),
        }
        cache_key = self.cache.save_stage(
            "patent_retrieval",
            cache_payload,
            result_bundle,
            model_revision=model_revision,
            instance_fingerprint=instance_fingerprint,
        )
        return {**result_bundle, "cache_key": cache_key}

    def run_element_retrieval(
        self,
        target_elements: Sequence[str],
        *,
        all_invention_elements: Sequence[str],
        params: ElementRetrievalParams,
        resolution: SourceIdentityResolution,
        stage6_ranking: Sequence[Mapping[str, Any]] = (),
        stage7_selected_ids: Sequence[int] = (),
        recorder: ExecutionTraceRecorder,
        force_recompute: bool = False,
        model_revision: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute Stage 8 Element-Level Retrieval with strict pre-Top-K scope + exclusion."""
        assert_retrieval_allowed(resolution)
        targets = dedupe_elements_preserve_order(target_elements)
        if not targets:
            raise ValueError("Select at least one approved Unsur for element-level retrieval.")

        scope_patent_ids, scope_label = resolve_element_scope_patent_ids(
            params,
            stage6_ranking=stage6_ranking,
            stage7_selected_ids=stage7_selected_ids,
        )
        excl_ids = list(resolution.excluded_db_patent_ids)
        # Ensure source patent IDs are never present even in a manually supplied scope list.
        if scope_patent_ids is not None:
            excl_set = set(excl_ids)
            scope_patent_ids = [pid for pid in scope_patent_ids if pid not in excl_set]

        cache_payload = {
            "stage": "element_retrieval",
            "targets": targets,
            "all_invention_elements": dedupe_elements_preserve_order(all_invention_elements),
            "params": params.to_dict(),
            "scope_patent_ids": scope_patent_ids,
            "exclude_patent_ids": excl_ids,
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
        }
        if not force_recompute:
            hit = self.cache.check_stage(
                "element_retrieval",
                cache_payload,
                model_revision=model_revision,
                instance_fingerprint=instance_fingerprint,
            )
            if hit.status == "HIT" and isinstance(hit.payload, dict):
                recorder.record(
                    stage_name="element_retrieval",
                    operation_status="cached",
                    service_or_agent="WorkbenchRetrievalService.run_element_retrieval",
                    symbol_obj=WorkbenchRetrievalService.run_element_retrieval,
                    cache_hit=True,
                    model=params.model_key if params.retrieval_strategy != "bm25" else "bm25",
                    config_snapshot={"saved_at": hit.original_timestamp, "cache_key": hit.cache_key},
                    outputs_summary={"target_count": len(targets), "scope": scope_label},
                )
                return {**hit.payload, "cache_hit": True, "cache_saved_at": hit.original_timestamp, "cache_key": hit.cache_key}

        t_total = time.perf_counter()
        per_element_results: dict[str, dict[str, Any]] = {}

        for target in targets:
            sem_q = format_element_query_for_formulation(
                target,
                query_formulation=params.query_formulation,
                patent_elements=all_invention_elements,
            )
            lex_q = build_element_lexical_query(
                target,
                query_formulation=params.query_formulation,
                patent_elements=all_invention_elements,
            )
            semantic_rows: list[dict[str, Any]] = []
            bm25_rows: list[dict[str, Any]] = []
            rrf_rows: list[dict[str, Any]] = []
            reranked_rows: list[dict[str, Any]] = []
            rer_meta: dict[str, Any] | None = None

            if scope_patent_ids is not None and not scope_patent_ids:
                per_element_results[target] = {
                    "target_element": target,
                    "formatted_semantic_query": sem_q,
                    "formatted_lexical_query": lex_q,
                    "scope_label": scope_label,
                    "semantic_ranking": [],
                    "bm25_ranking": [],
                    "rrf_ranking": [],
                    "reranked_ranking": [],
                    "final_ranking": [],
                    "reranker_telemetry": None,
                }
                continue

            if params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
                sem_svc = self._get_semantic()
                spec = get_model_spec(params.model_key)
                instr = (
                    DEFAULT_QWEN_QUERY_INSTRUCTION
                    if params.model_key == "qwen3-embedding-0.6b-hf-fp16"
                    else None
                )
                vl = None if force_recompute else self.cache.get_query_vector(
                    model_key=params.model_key,
                    model_identity=spec.model_id,
                    model_revision=model_revision,
                    formatted_query_text=sem_q,
                    instruction=instr,
                    instance_fingerprint=instance_fingerprint,
                )
                vec_hit = False
                if vl is not None and vl.status == "HIT":
                    q_vec = list(vl.payload)
                    vec_hit = True
                else:
                    _, q_vec, _ = sem_svc.embed_element_query(
                        target,
                        model_key=params.model_key,
                        query_formulation=params.query_formulation,
                        patent_elements=all_invention_elements,
                    )
                    self.cache.save_query_vector(
                        model_key=params.model_key,
                        model_identity=spec.model_id,
                        model_revision=model_revision,
                        formatted_query_text=sem_q,
                        vector=q_vec,
                        instruction=instr,
                        instance_fingerprint=instance_fingerprint,
                    )
                s_resp = sem_svc.retrieve_similar_elements(
                    target,
                    model_key=params.model_key,
                    representation_name=params.candidate_representation,
                    query_formulation=params.query_formulation,
                    patent_elements=all_invention_elements,
                    precomputed_query_vector=q_vec,
                    top_k=params.semantic_depth,
                    patent_ids=scope_patent_ids,
                    exclude_patent_ids=excl_ids or None,
                    deduplicate_by_element=True,
                )
                assert_no_leaked_patents([r.patent_id for r in s_resp.results], resolution, stage_label="element_semantic")
                used_mid: int | None = None
                used_rid: int | None = None
                for r in s_resp.results:
                    used_mid = r.model_id
                    used_rid = r.representation_id
                    semantic_rows.append(
                        {
                            "candidate_id": f"ELEM_{r.element_id}",
                            "element_id": r.element_id,
                            "element_name": r.element_name,
                            "reference_number": r.reference_number,
                            "patent_id": r.patent_id,
                            "patent_code": r.patent_code,
                            "file_name": r.file_name,
                            "title": r.title,
                            "matched_definition_id": r.matched_definition_id,
                            "definitions": list(r.definitions),
                            "definition_count": len(r.definitions),
                            "embedded_text": getattr(r, "embedded_text", ""),
                            "cosine_distance": round(r.cosine_distance, 6),
                            "cosine_similarity": round(r.cosine_similarity, 6),
                            "semantic_rank": r.rank,
                            "rank": r.rank,
                            "provenance": "semantic_only",
                        }
                    )
                recorder.record(
                    stage_name="element_retrieval",
                    operation_status="executed",
                    service_or_agent="SemanticRetrievalService.retrieve_similar_elements",
                    symbol_obj=SemanticRetrievalService.retrieve_similar_elements,
                    model=params.model_key,
                    cache_hit=vec_hit,
                    retrieval_details={
                        "target_element": target,
                        "serialized_query": sem_q,
                        "model_id": used_mid,
                        "representation_id": used_rid,
                        "representation_name": params.candidate_representation,
                        "db_table": "definition_embeddings",
                        "effective_filters": {"patent_ids": scope_patent_ids, "exclude_patent_ids": excl_ids},
                        "vector_dims": len(q_vec),
                        "candidate_count": len(semantic_rows),
                        "sql_template": ELEMENT_SQL_TEMPLATE,
                    },
                )

            if params.retrieval_strategy in {"bm25", "hybrid_rrf"}:
                bm25_svc = self._get_bm25(
                    "all_elements",
                    params.lexical_representation,
                    params.bm25_k1,
                    params.bm25_b,
                )
                hits = bm25_svc.search_elements(
                    target,
                    query_formulation=params.query_formulation,
                    patent_elements=all_invention_elements,
                    top_k=params.bm25_depth,
                    patent_ids=scope_patent_ids,
                    exclude_patent_ids=excl_ids or None,
                )
                assert_no_leaked_patents([h.patent_id for h in hits], resolution, stage_label="element_bm25")
                for h in hits:
                    bm25_rows.append({**h.to_dict(), "bm25_rank": h.rank, "provenance": "bm25_only"})

            if params.retrieval_strategy == "hybrid_rrf":
                rrf_cfg = RRFConfig(
                    k_rrf=params.rrf_k,
                    semantic_weight=params.rrf_semantic_weight,
                    bm25_weight=params.rrf_bm25_weight,
                    semantic_candidate_depth=params.semantic_depth,
                    bm25_candidate_depth=params.bm25_depth,
                )
                fused = reciprocal_rank_fusion(
                    semantic_rows,
                    bm25_rows,
                    config=rrf_cfg,
                    top_k=max(params.top_k, params.rerank_depth),
                )
                rrf_rows = [c.to_dict() for c in fused]
                base_candidates = rrf_rows
            elif params.retrieval_strategy == "semantic":
                base_candidates = semantic_rows
            else:
                base_candidates = bm25_rows

            if params.enable_reranker and base_candidates:
                rer_svc = self._get_reranker(
                    max_length=params.rerank_max_length,
                    batch_size=params.rerank_batch_size,
                )
                prefix = base_candidates[: params.rerank_depth]
                tail = base_candidates[params.rerank_depth :]
                q_rer = format_element_query_for_formulation(
                    target,
                    query_formulation=params.rerank_query_representation,
                    patent_elements=all_invention_elements,
                )
                cand_texts = {
                    str(c["candidate_id"]): _format_rerank_element_text(c, params.rerank_candidate_representation)
                    for c in prefix
                }
                reranked, rer_meta = rer_svc.rerank(
                    q_rer,
                    prefix,
                    cand_texts,
                    final_top_k=len(prefix),
                    inference_configuration=f"wb_elem_{params.rerank_max_length}_{params.rerank_candidate_representation}",
                )
                reranked_rows = [r.to_dict() for r in reranked]
                final_rows = (reranked_rows + tail)[: params.top_k]
            else:
                final_rows = base_candidates[: params.top_k]

            final_normalized = [{**r, "final_rank": i} for i, r in enumerate(final_rows, start=1)]
            per_element_results[target] = {
                "target_element": target,
                "formatted_semantic_query": sem_q,
                "formatted_lexical_query": lex_q,
                "scope_label": scope_label,
                "scope_patent_ids": scope_patent_ids,
                "semantic_ranking": semantic_rows,
                "bm25_ranking": bm25_rows,
                "rrf_ranking": rrf_rows,
                "reranked_ranking": reranked_rows,
                "final_ranking": final_normalized,
                "reranker_telemetry": rer_meta,
            }

        bundle = {
            "scope": "element",
            "params": params.to_dict(),
            "scope_label": scope_label,
            "scope_patent_ids": scope_patent_ids,
            "excluded_patent_ids": excl_ids,
            "targets": targets,
            "per_element": per_element_results,
            "total_latency_seconds": round(time.perf_counter() - t_total, 4),
            "cache_hit": False,
            "cache_saved_at": _utc_now_iso(),
        }
        cache_key = self.cache.save_stage(
            "element_retrieval",
            cache_payload,
            bundle,
            model_revision=model_revision,
            instance_fingerprint=instance_fingerprint,
        )
        return {**bundle, "cache_key": cache_key}
