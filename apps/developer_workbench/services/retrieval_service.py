"""Unified retrieval orchestration reusing packages/rag/* with anti-leakage, cache & trace."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from apps.developer_workbench.services.anti_leakage import (
    SourceIdentityResolution,
    assert_no_leaked_patents,
    assert_retrieval_allowed,
)
from apps.developer_workbench.services.cache_store import (
    WorkbenchCacheStore,
    is_verified_corpus_hash,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder, _utc_now_iso
from packages.domain.retrieval import (
    RETRIEVAL_SCHEMA_VERSION,
    PerUnsurRetrievalRecord,
    TargetUnsurRef,
)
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
    CONTEXTUAL_BM25_STRATEGY_VERSION,
    DEFAULT_BM25_CONTEXT_WEIGHT,
    DEFAULT_BM25_REQUIRE_TARGET_MATCH,
    DEFAULT_BM25_TARGET_WEIGHT,
    ELEMENT_LEXICAL_STRATEGIES,
    build_patent_lexical_query,
    format_element_lexical_query_preview,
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
    "(1.0 - (de.embedding <=> %s::vector)) AS cosine_similarity, p.all_elements "
    "FROM definition_embeddings de JOIN element_definitions ed ON ed.id = de.definition_id "
    "JOIN patent_elements pe ON pe.id = ed.element_id JOIN patents p ON p.id = pe.patent_id "
    "WHERE de.model_id = %s AND de.representation_id = %s [filters] "
    "ORDER BY pe.id ASC, cosine_distance ASC, de.definition_id ASC) "
    "SELECT * FROM ranked ORDER BY cosine_distance ASC, element_id ASC LIMIT %s;"
)

ELEMENT_ITEM_CACHE_STAGE = "element_retrieval_item_v2"


def _short_fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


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
    """Validated configuration for Stage 8 Element-Level Retrieval (per-Unsur)."""

    scope_mode: str = "entire_corpus"  # entire_corpus | top_n_patents | all_retrieved_patents | manual_patents
    top_n_patents: int = 10
    query_formulation: str = "element_name_only"  # semantic: element_name_only | element_plus_all_elements
    lexical_query_strategy: str = "target_only"  # bm25: target_only | weighted_target_context
    bm25_target_weight: float = DEFAULT_BM25_TARGET_WEIGHT
    bm25_context_weight: float = DEFAULT_BM25_CONTEXT_WEIGHT
    bm25_require_target_match: bool = DEFAULT_BM25_REQUIRE_TARGET_MATCH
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

    def __post_init__(self) -> None:
        if self.lexical_query_strategy not in ELEMENT_LEXICAL_STRATEGIES:
            raise ValueError(
                f"Unsupported lexical_query_strategy {self.lexical_query_strategy!r}. "
                f"Supported: {ELEMENT_LEXICAL_STRATEGIES}"
            )
        if self.bm25_target_weight <= 0.0:
            raise ValueError("bm25_target_weight must be positive.")
        if self.bm25_context_weight < 0.0:
            raise ValueError("bm25_context_weight must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "bm25_strategy_version": (
                CONTEXTUAL_BM25_STRATEGY_VERSION
                if self.lexical_query_strategy == "weighted_target_context"
                else "bm25_baseline_phase_3_3"
            ),
        }

    def config_fingerprint(self) -> str:
        """Deterministic fingerprint of effective ranking parameters (ignoring unused branches)."""
        effective: dict[str, Any] = {
            "schema_version": RETRIEVAL_SCHEMA_VERSION,
            "scope_mode": self.scope_mode,
            "retrieval_strategy": self.retrieval_strategy,
            "top_k": self.top_k,
        }
        if self.retrieval_strategy in {"semantic", "hybrid_rrf"}:
            effective.update(
                {
                    "query_formulation": self.query_formulation,
                    "candidate_representation": self.candidate_representation,
                    "model_key": self.model_key,
                    "semantic_depth": self.semantic_depth,
                }
            )
        if self.retrieval_strategy in {"bm25", "hybrid_rrf"}:
            effective.update(
                {
                    "lexical_query_strategy": self.lexical_query_strategy,
                    "lexical_representation": self.lexical_representation,
                    "bm25_depth": self.bm25_depth,
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                }
            )
            if self.lexical_query_strategy == "weighted_target_context":
                effective.update(
                    {
                        "bm25_strategy_version": CONTEXTUAL_BM25_STRATEGY_VERSION,
                        "bm25_target_weight": self.bm25_target_weight,
                        "bm25_context_weight": self.bm25_context_weight,
                        "bm25_require_target_match": self.bm25_require_target_match,
                    }
                )
        if self.retrieval_strategy == "hybrid_rrf":
            effective.update(
                {
                    "rrf_k": self.rrf_k,
                    "rrf_semantic_weight": self.rrf_semantic_weight,
                    "rrf_bm25_weight": self.rrf_bm25_weight,
                }
            )
        if self.enable_reranker:
            effective.update(
                {
                    "enable_reranker": True,
                    "rerank_depth": self.rerank_depth,
                    "rerank_query_representation": self.rerank_query_representation,
                    "rerank_candidate_representation": self.rerank_candidate_representation,
                    "rerank_max_length": self.rerank_max_length,
                }
            )
        return _short_fingerprint(effective)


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


def _format_rerank_element_text(cand: Mapping[str, Any], rep: str) -> tuple[str, list[str]]:
    """Format candidate text for Cross-Encoder reranking and report any missing required fields."""
    name = str(cand.get("historical_element_name") or cand.get("element_name") or "").strip()
    title = str(cand.get("historical_patent_title") or cand.get("title") or "").strip()
    defs = cand.get("definitions") or []
    joined_defs = " ".join(str(d.get("definition") or "").strip() for d in defs if d.get("definition"))
    if not joined_defs and cand.get("definition_preview"):
        joined_defs = str(cand["definition_preview"]).strip()
    all_elems = list(cand.get("historical_patent_all_elements") or cand.get("all_elements") or [])
    elems_text = ", ".join(all_elems)

    missing: list[str] = []
    if rep in {"name_definition", "name_definition_title", "name_definition_elements", "full_context"} and not joined_defs:
        missing.append("definitions")
    if rep in {"name_definition_title", "full_context"} and not title:
        missing.append("historical_patent_title")
    if rep in {"name_definition_elements", "full_context"} and not all_elems:
        missing.append("historical_patent_all_elements")

    if rep == "name_only":
        return f"Unsur İsmi: {name}", missing
    if rep == "name_definition":
        return (f"Unsur İsmi: {name}\nTanım: {joined_defs}" if joined_defs else f"Unsur İsmi: {name}"), missing
    if rep == "name_definition_title":
        parts = [f"Tarifname Başlığı: {title}"] if title else []
        parts.append(f"Unsur İsmi: {name}")
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        return "\n".join(parts), missing
    if rep == "name_definition_elements":
        parts = [f"Unsur İsmi: {name}"]
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        if elems_text:
            parts.append(f"Tarifnamede Geçen Tüm Unsurlar: {elems_text}")
        return "\n".join(parts), missing
    if rep == "full_context":
        parts = [f"Tarifname Başlığı: {title}"] if title else []
        parts.append(f"Unsur İsmi: {name}")
        if joined_defs:
            parts.append(f"Tanım: {joined_defs}")
        if elems_text:
            parts.append(f"Tarifnamede Geçen Tüm Unsurlar: {elems_text}")
        return "\n".join(parts), missing
    return str(cand.get("embedded_text") or name), missing


def _normalize_element_candidate_metadata(
    row: Mapping[str, Any],
    *,
    final_rank: int | None = None,
) -> dict[str, Any]:
    """Ensure semantic, BM25, RRF, and reranked candidates expose identical v2 metadata."""
    hist_eid = int(row.get("historical_element_id", row.get("element_id", row.get("entity_id", 0))))
    hist_pid = int(row.get("historical_patent_id", row.get("patent_id", 0)))
    hist_name = str(row.get("historical_element_name") or row.get("element_name") or "")
    hist_code = str(row.get("historical_patent_code") or row.get("patent_code") or "")
    raw_title = row.get("historical_patent_title") if "historical_patent_title" in row else row.get("title")
    hist_title = str(raw_title).strip() if raw_title else None
    hist_all_elems = list(row.get("historical_patent_all_elements") or row.get("all_elements") or [])
    defs = list(row.get("definitions") or [])
    prov = str(row.get("retrieval_provenance") or row.get("provenance") or row.get("retrieval_method") or "unknown")

    missing = list(row.get("metadata_unavailable_fields") or [])
    for field_name, present in (
        ("historical_patent_title", bool(hist_title)),
        ("definitions", bool(defs)),
        ("historical_patent_all_elements", bool(hist_all_elems)),
    ):
        if not present and field_name not in missing:
            missing.append(field_name)

    normalized = {
        **dict(row),
        "candidate_id": str(row.get("candidate_id") or f"ELEM_{hist_eid}"),
        "historical_element_id": hist_eid,
        "historical_element_name": hist_name,
        "historical_patent_id": hist_pid,
        "historical_patent_code": hist_code,
        "historical_patent_title": hist_title,
        "historical_patent_all_elements": hist_all_elems,
        "element_id": hist_eid,
        "element_name": hist_name,
        "patent_id": hist_pid,
        "patent_code": hist_code,
        "title": hist_title,
        "all_elements": hist_all_elems,
        "definitions": defs,
        "definition_count": len(defs),
        "definition_preview": (
            str(defs[0].get("definition") or "")[:240]
            if defs
            else str(row.get("definition_preview") or "")
        ),
        "retrieval_provenance": prov,
        "provenance": prov,
        "metadata_unavailable_fields": sorted(set(missing)),
    }
    if final_rank is not None:
        normalized["final_rank"] = int(final_rank)
    return normalized


def _normalize_target_refs(
    target_elements: Sequence[TargetUnsurRef | Mapping[str, Any] | str],
    *,
    invention_scope_id: str,
) -> list[TargetUnsurRef]:
    """Normalize target inputs into stable ``TargetUnsurRef`` records without merging distinct IDs."""
    refs: list[TargetUnsurRef] = []
    seen_ids: set[str] = set()
    seen_legacy_names: set[str] = set()

    for raw in target_elements:
        if isinstance(raw, TargetUnsurRef):
            ref = raw
        elif isinstance(raw, Mapping):
            tid = str(raw.get("target_element_id") or raw.get("element_id") or "").strip()
            tname = str(raw.get("target_element_name") or raw.get("canonical_name") or raw.get("name") or "").strip()
            scope = str(raw.get("invention_scope_id") or invention_scope_id).strip()
            if not tid:
                raise ValueError(f"Target mapping missing stable target_element_id/element_id: {raw!r}")
            ref = TargetUnsurRef(invention_scope_id=scope, target_element_id=tid, target_element_name=tname)
        else:
            name = str(raw).strip()
            if not name:
                continue
            if name in seen_legacy_names:
                continue
            seen_legacy_names.add(name)
            fallback_id = "LEGACY-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
            ref = TargetUnsurRef(
                invention_scope_id=invention_scope_id,
                target_element_id=fallback_id,
                target_element_name=name,
            )

        if ref.target_element_id in seen_ids:
            continue
        seen_ids.add(ref.target_element_id)
        refs.append(ref)
    return refs


def _check_all_rankings_no_leakage(
    record: Mapping[str, Any],
    resolution: SourceIdentityResolution,
    *,
    stage_label: str,
) -> None:
    """Assert zero excluded patent IDs appear in ANY ranking list of a record."""
    for field_name in ("semantic_ranking", "bm25_ranking", "rrf_ranking", "reranked_ranking", "final_ranking"):
        rows = record.get(field_name) or []
        pids = [
            int(r.get("historical_patent_id", r.get("patent_id")))
            for r in rows
            if r.get("historical_patent_id", r.get("patent_id")) is not None
        ]
        if pids:
            assert_no_leaked_patents(pids, resolution, stage_label=f"{stage_label}.{field_name}")


class WorkbenchRetrievalService:
    """Adapter invoking actual ``packages/rag`` engines with leakage guards, cache & trace."""

    def __init__(
        self,
        *,
        cache: WorkbenchCacheStore,
        semantic_service: SemanticRetrievalService | None = None,
        bm25_service_cache: dict[tuple[str, str, float, float], BM25SearchService] | None = None,
        reranker_service: CrossEncoderRerankingService | None = None,
        corpus_snapshot_hash: str = "unverified",
        dsn: str | None = None,
        env_file: str = ".env",
    ) -> None:
        self.cache = cache
        self._semantic_service = semantic_service
        self._bm25_cache = bm25_service_cache if bm25_service_cache is not None else {}
        self._reranker_service = reranker_service
        self.corpus_snapshot_hash = corpus_snapshot_hash
        self.corpus_snapshot_verified = is_verified_corpus_hash(corpus_snapshot_hash)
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
        stage_hit = (
            self.cache.check_stage("patent_retrieval", payload)
            if self.corpus_snapshot_verified
            else None
        )
        stage_status = stage_hit.status if stage_hit is not None else "UNVERIFIED_CORPUS"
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
            est_embed = 0 if (stage_status == "HIT" or vl.status == "HIT") else 1
        est_bge = (
            0
            if (not params.enable_reranker or stage_status == "HIT")
            else params.rerank_depth
        )
        return {
            "stage_cache_status": stage_status,
            "saved_at": stage_hit.original_timestamp if stage_hit else None,
            "corpus_snapshot_verified": self.corpus_snapshot_verified,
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
        allow_unverified_corpus_cache: bool = False,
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
        can_use_stage_cache = (not force_recompute) and (
            self.corpus_snapshot_verified or allow_unverified_corpus_cache
        )

        if can_use_stage_cache:
            hit = self.cache.check_stage(
                "patent_retrieval",
                cache_payload,
                model_revision=model_revision,
                instance_fingerprint=instance_fingerprint,
            )
            if hit.status == "HIT" and isinstance(hit.payload, dict):
                try:
                    _check_all_rankings_no_leakage(
                        hit.payload,
                        resolution,
                        stage_label="patent_retrieval_cache_replay",
                    )
                except ValueError:
                    # Quarantine leaking cached result and recompute cleanly.
                    recorder.record(
                        stage_name="patent_retrieval",
                        operation_status="skipped",
                        service_or_agent="WorkbenchRetrievalService.run_patent_retrieval",
                        symbol_obj=WorkbenchRetrievalService.run_patent_retrieval,
                        outputs_summary={"reason": "quarantined_leaking_cache", "cache_key": hit.cache_key},
                    )
                else:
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
                            "corpus_snapshot_verified": self.corpus_snapshot_verified,
                            "cache_status": "HIT",
                        },
                    )
                    return {
                        **hit.payload,
                        "corpus_snapshot_verified": self.corpus_snapshot_verified,
                        "cache_hit": True,
                        "cache_saved_at": hit.original_timestamp,
                        "cache_key": hit.cache_key,
                    }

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
                },
                latency_seconds=latencies["bge"] or 0.0,
            )
            final_rows = (reranked_rows + tail)[: params.top_k]
        else:
            final_rows = base_candidates[: params.top_k]

        final_normalized = [{**row, "final_rank": idx} for idx, row in enumerate(final_rows, start=1)]
        result_bundle = {
            "scope": "patent",
            "params": params.to_dict(),
            "formatted_semantic_query": formatted_sem_q,
            "formatted_lexical_query": formatted_lex_q,
            "excluded_patent_ids": excl_ids,
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
            "corpus_snapshot_verified": self.corpus_snapshot_verified,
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

    def _build_element_item_cache_payload(
        self,
        target: TargetUnsurRef,
        *,
        all_invention_elements: Sequence[str],
        params: ElementRetrievalParams,
        scope_patent_ids: list[int] | None,
        excl_ids: list[int],
    ) -> dict[str, Any]:
        """Build an exact, minimal per-Unsur cache payload containing ONLY effective dependencies."""
        uses_semantic = params.retrieval_strategy in {"semantic", "hybrid_rrf"}
        uses_bm25 = params.retrieval_strategy in {"bm25", "hybrid_rrf"}
        sem_uses_ctx = uses_semantic and params.query_formulation == "element_plus_all_elements"
        bm25_uses_ctx = uses_bm25 and params.lexical_query_strategy == "weighted_target_context"
        deduped_all = dedupe_elements_preserve_order(all_invention_elements)

        payload: dict[str, Any] = {
            "schema_version": RETRIEVAL_SCHEMA_VERSION,
            "target_element_name": target.target_element_name,
            "retrieval_strategy": params.retrieval_strategy,
            "scope_patent_ids": scope_patent_ids,
            "exclude_patent_ids": sorted(excl_ids),
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
            "top_k": params.top_k,
        }
        if sem_uses_ctx or bm25_uses_ctx:
            payload["all_invention_elements"] = deduped_all

        if uses_semantic:
            spec = get_model_spec(params.model_key)
            sem_q = format_element_query_for_formulation(
                target.target_element_name,
                query_formulation=params.query_formulation,
                patent_elements=deduped_all if sem_uses_ctx else None,
            )
            payload["semantic"] = {
                "query_formulation": params.query_formulation,
                "formatted_semantic_query": sem_q,
                "model_key": params.model_key,
                "model_identity": spec.model_id,
                "candidate_representation": params.candidate_representation,
                "semantic_depth": params.semantic_depth,
            }
        if uses_bm25:
            bm25_cfg: dict[str, Any] = {
                "lexical_query_strategy": params.lexical_query_strategy,
                "lexical_representation": params.lexical_representation,
                "bm25_depth": params.bm25_depth,
                "bm25_k1": params.bm25_k1,
                "bm25_b": params.bm25_b,
            }
            if params.lexical_query_strategy == "weighted_target_context":
                bm25_cfg.update(
                    {
                        "bm25_strategy_version": CONTEXTUAL_BM25_STRATEGY_VERSION,
                        "bm25_target_weight": params.bm25_target_weight,
                        "bm25_context_weight": params.bm25_context_weight,
                        "bm25_require_target_match": params.bm25_require_target_match,
                    }
                )
            payload["bm25"] = bm25_cfg
        if params.retrieval_strategy == "hybrid_rrf":
            payload["rrf"] = {
                "rrf_k": params.rrf_k,
                "rrf_semantic_weight": params.rrf_semantic_weight,
                "rrf_bm25_weight": params.rrf_bm25_weight,
            }
        if params.enable_reranker:
            payload["reranker"] = {
                "rerank_depth": params.rerank_depth,
                "rerank_query_representation": params.rerank_query_representation,
                "rerank_candidate_representation": params.rerank_candidate_representation,
                "rerank_max_length": params.rerank_max_length,
            }
        return payload

    def estimate_element_remote_calls(
        self,
        target_elements: Sequence[TargetUnsurRef | Mapping[str, Any] | str],
        *,
        all_invention_elements: Sequence[str],
        params: ElementRetrievalParams,
        resolution: SourceIdentityResolution,
        stage6_ranking: Sequence[Mapping[str, Any]] = (),
        stage7_selected_ids: Sequence[int] = (),
        invention_scope_id: str = "default",
    ) -> dict[str, Any]:
        """Dry-run per-Unsur cache & remote call estimate (zero remote calls)."""
        refs = _normalize_target_refs(target_elements, invention_scope_id=invention_scope_id)
        scope_ids, scope_label = resolve_element_scope_patent_ids(
            params,
            stage6_ranking=stage6_ranking,
            stage7_selected_ids=stage7_selected_ids,
        )
        excl_ids = list(resolution.excluded_db_patent_ids)
        if scope_ids is not None:
            excl_set = set(excl_ids)
            scope_ids = [pid for pid in scope_ids if pid not in excl_set]

        per_target: list[dict[str, Any]] = []
        est_embed = 0
        est_bge = 0
        stage_hits = 0

        for ref in refs:
            payload = self._build_element_item_cache_payload(
                ref,
                all_invention_elements=all_invention_elements,
                params=params,
                scope_patent_ids=scope_ids,
                excl_ids=excl_ids,
            )
            hit = (
                self.cache.check_stage(ELEMENT_ITEM_CACHE_STAGE, payload)
                if self.corpus_snapshot_verified
                else None
            )
            s_status = hit.status if hit is not None else "UNVERIFIED_CORPUS"
            v_status = "N/A"
            if s_status == "HIT":
                stage_hits += 1
            elif params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
                spec = get_model_spec(params.model_key)
                sem_q = format_element_query_for_formulation(
                    ref.target_element_name,
                    query_formulation=params.query_formulation,
                    patent_elements=all_invention_elements,
                )
                instr = (
                    DEFAULT_QWEN_QUERY_INSTRUCTION
                    if params.model_key == "qwen3-embedding-0.6b-hf-fp16"
                    else None
                )
                vl = self.cache.get_query_vector(
                    model_key=params.model_key,
                    model_identity=spec.model_id,
                    model_revision=None,
                    formatted_query_text=sem_q,
                    instruction=instr,
                )
                v_status = vl.status
                if vl.status != "HIT":
                    est_embed += 1
            if s_status != "HIT" and params.enable_reranker:
                est_bge += params.rerank_depth

            per_target.append(
                {
                    "target_element_id": ref.target_element_id,
                    "target_element_name": ref.target_element_name,
                    "stage_cache_status": s_status,
                    "query_vector_cache_status": v_status,
                }
            )

        return {
            "scope_label": scope_label,
            "corpus_snapshot_verified": self.corpus_snapshot_verified,
            "target_count": len(refs),
            "stage_cache_hits": stage_hits,
            "estimated_embedding_calls": est_embed,
            "estimated_bge_pairs_max": est_bge,
            "per_target": per_target,
        }

    def run_element_retrieval(
        self,
        target_elements: Sequence[TargetUnsurRef | Mapping[str, Any] | str],
        *,
        all_invention_elements: Sequence[str],
        params: ElementRetrievalParams,
        resolution: SourceIdentityResolution,
        stage6_ranking: Sequence[Mapping[str, Any]] = (),
        stage7_selected_ids: Sequence[int] = (),
        recorder: ExecutionTraceRecorder,
        invention_scope_id: str = "default",
        force_recompute: bool = False,
        model_revision: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
        allow_unverified_corpus_cache: bool = False,
        on_target_complete: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute independent per-Unsur Stage 8 retrieval with per-target cache & resilience."""
        assert_retrieval_allowed(resolution)
        target_refs = _normalize_target_refs(target_elements, invention_scope_id=invention_scope_id)
        if not target_refs:
            raise ValueError("Select at least one approved Unsur for element-level retrieval.")

        deduped_all = dedupe_elements_preserve_order(all_invention_elements)
        scope_patent_ids, scope_label = resolve_element_scope_patent_ids(
            params,
            stage6_ranking=stage6_ranking,
            stage7_selected_ids=stage7_selected_ids,
        )
        excl_ids = list(resolution.excluded_db_patent_ids)
        if scope_patent_ids is not None:
            excl_set = set(excl_ids)
            scope_patent_ids = [pid for pid in scope_patent_ids if pid not in excl_set]

        cfg_fp = params.config_fingerprint()
        can_use_stage_cache = (not force_recompute) and (
            self.corpus_snapshot_verified or allow_unverified_corpus_cache
        )

        uses_semantic = params.retrieval_strategy in {"semantic", "hybrid_rrf"}
        uses_bm25 = params.retrieval_strategy in {"bm25", "hybrid_rrf"}
        spec = get_model_spec(params.model_key) if uses_semantic else None

        t_total = time.perf_counter()
        per_element_by_id: dict[str, dict[str, Any]] = {}
        completed_count = 0
        failed_count = 0
        cache_hits_count = 0

        for ref in target_refs:
            tid = ref.target_element_id
            tname = ref.target_element_name
            sem_q = (
                format_element_query_for_formulation(
                    tname,
                    query_formulation=params.query_formulation,
                    patent_elements=deduped_all,
                )
                if uses_semantic
                else ""
            )
            lex_q = (
                format_element_lexical_query_preview(
                    tname,
                    lexical_strategy=params.lexical_query_strategy,
                    patent_elements=deduped_all,
                    target_weight=params.bm25_target_weight,
                    context_weight=params.bm25_context_weight,
                    require_target_match=params.bm25_require_target_match,
                )
                if uses_bm25
                else ""
            )
            dep_snapshot = {
                "target_element_name": tname,
                "scope_mode": params.scope_mode,
                "scope_patent_ids": scope_patent_ids,
                "excluded_patent_ids": sorted(excl_ids),
                "config_fingerprint": cfg_fp,
                "corpus_snapshot_hash": self.corpus_snapshot_hash,
                "all_invention_elements_hash": (
                    _short_fingerprint({"elems": deduped_all})
                    if (
                        (uses_semantic and params.query_formulation == "element_plus_all_elements")
                        or (uses_bm25 and params.lexical_query_strategy == "weighted_target_context")
                    )
                    else None
                ),
            }
            cache_payload = self._build_element_item_cache_payload(
                ref,
                all_invention_elements=deduped_all,
                params=params,
                scope_patent_ids=scope_patent_ids,
                excl_ids=excl_ids,
            )

            # 1. Check independent per-target cache
            if can_use_stage_cache:
                hit = self.cache.check_stage(
                    ELEMENT_ITEM_CACHE_STAGE,
                    cache_payload,
                    model_revision=model_revision,
                    instance_fingerprint=instance_fingerprint,
                )
                if hit.status == "HIT" and isinstance(hit.payload, dict):
                    try:
                        _check_all_rankings_no_leakage(
                            hit.payload,
                            resolution,
                            stage_label=f"element_cache_replay.{tid}",
                        )
                    except ValueError as leak_err:
                        recorder.record(
                            stage_name="element_retrieval",
                            operation_status="skipped",
                            service_or_agent="WorkbenchRetrievalService.run_element_retrieval",
                            symbol_obj=WorkbenchRetrievalService.run_element_retrieval,
                            outputs_summary={
                                "target_element_id": tid,
                                "reason": "quarantined_leaking_cache",
                                "error": str(leak_err),
                                "cache_key": hit.cache_key,
                            },
                        )
                    else:
                        replayed = PerUnsurRetrievalRecord.model_validate(
                            {
                                **hit.payload,
                                "invention_scope_id": ref.invention_scope_id,
                                "target_element_id": tid,
                                "target_element_name": tname,
                                "corpus_snapshot_verified": self.corpus_snapshot_verified,
                                "cache_hit": True,
                                "cache_key": hit.cache_key,
                                "cache_saved_at": hit.original_timestamp,
                                "is_stale": False,
                                "stale_reasons": [],
                                "dependency_snapshot": dep_snapshot,
                            }
                        ).model_dump()
                        per_element_by_id[tid] = replayed
                        completed_count += 1
                        cache_hits_count += 1
                        recorder.record(
                            stage_name="element_retrieval",
                            operation_status="cached",
                            service_or_agent="WorkbenchRetrievalService.run_element_retrieval",
                            symbol_obj=WorkbenchRetrievalService.run_element_retrieval,
                            cache_hit=True,
                            model=params.model_key if uses_semantic else "bm25",
                            outputs_summary={
                                "target_element_id": tid,
                                "target_element_name": tname,
                                "scope": scope_label,
                                "cache_key": hit.cache_key,
                            },
                        )
                        if on_target_complete is not None:
                            on_target_complete(tid, replayed)
                        continue

            # 2. Execute this target independently (failures isolated per target!)
            t_item = time.perf_counter()
            run_id = f"eret-{uuid.uuid4().hex[:10]}"
            semantic_rows: list[dict[str, Any]] = []
            bm25_rows: list[dict[str, Any]] = []
            rrf_rows: list[dict[str, Any]] = []
            reranked_rows: list[dict[str, Any]] = []
            rer_meta: dict[str, Any] | None = None
            item_latencies: dict[str, float | None] = {
                "embedding": None,
                "semantic_db": None,
                "bm25": None,
                "rrf": None,
                "bge": None,
                "total": None,
            }
            vec_key: str | None = None
            vec_hit = False

            try:
                if scope_patent_ids is not None and not scope_patent_ids:
                    final_normalized: list[dict[str, Any]] = []
                else:
                    if uses_semantic and spec is not None:
                        sem_svc = self._get_semantic()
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
                        if vl is not None and vl.status == "HIT":
                            q_vec = list(vl.payload)
                            vec_hit = True
                            vec_key = vl.cache_key
                            item_latencies["embedding"] = 0.0
                        else:
                            _, q_vec, embed_s = sem_svc.embed_element_query(
                                tname,
                                model_key=params.model_key,
                                query_formulation=params.query_formulation,
                                patent_elements=deduped_all,
                            )
                            item_latencies["embedding"] = round(embed_s, 4)
                            vec_key = self.cache.save_query_vector(
                                model_key=params.model_key,
                                model_identity=spec.model_id,
                                model_revision=model_revision,
                                formatted_query_text=sem_q,
                                vector=q_vec,
                                instruction=instr,
                                instance_fingerprint=instance_fingerprint,
                            )
                        s_resp = sem_svc.retrieve_similar_elements(
                            tname,
                            model_key=params.model_key,
                            representation_name=params.candidate_representation,
                            query_formulation=params.query_formulation,
                            patent_elements=deduped_all,
                            precomputed_query_vector=q_vec,
                            top_k=params.semantic_depth,
                            patent_ids=scope_patent_ids,
                            exclude_patent_ids=excl_ids or None,
                            deduplicate_by_element=True,
                        )
                        item_latencies["semantic_db"] = round(
                            float(getattr(s_resp, "db_retrieval_latency_seconds", 0.0) or 0.0), 4
                        )
                        assert_no_leaked_patents(
                            [r.patent_id for r in s_resp.results],
                            resolution,
                            stage_label=f"element_semantic.{tid}",
                        )
                        used_mid: int | None = None
                        used_rid: int | None = None
                        for r in s_resp.results:
                            used_mid = r.model_id
                            used_rid = r.representation_id
                            semantic_rows.append(
                                _normalize_element_candidate_metadata(
                                    {
                                        "candidate_id": f"ELEM_{r.element_id}",
                                        "element_id": r.element_id,
                                        "element_name": r.element_name,
                                        "reference_number": r.reference_number,
                                        "patent_id": r.patent_id,
                                        "patent_code": r.patent_code,
                                        "file_name": r.file_name,
                                        "title": r.title,
                                        "all_elements": list(getattr(r, "all_elements", ())),
                                        "matched_definition_id": r.matched_definition_id,
                                        "definitions": list(r.definitions),
                                        "embedded_text": getattr(r, "embedded_text", ""),
                                        "cosine_distance": round(r.cosine_distance, 6),
                                        "cosine_similarity": round(r.cosine_similarity, 6),
                                        "semantic_score": round(r.cosine_similarity, 6),
                                        "semantic_rank": r.rank,
                                        "rank": r.rank,
                                        "provenance": "semantic_only",
                                    }
                                )
                            )
                        recorder.record(
                            stage_name="element_retrieval",
                            operation_status="executed",
                            service_or_agent="SemanticRetrievalService.retrieve_similar_elements",
                            symbol_obj=SemanticRetrievalService.retrieve_similar_elements,
                            model=params.model_key,
                            cache_hit=vec_hit,
                            retrieval_details={
                                "target_element_id": tid,
                                "target_element": tname,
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
                            latency_seconds=(item_latencies["embedding"] or 0.0) + (item_latencies["semantic_db"] or 0.0),
                        )

                    if uses_bm25:
                        t_b = time.perf_counter()
                        bm25_svc = self._get_bm25(
                            "all_elements",
                            params.lexical_representation,
                            params.bm25_k1,
                            params.bm25_b,
                        )
                        hits = bm25_svc.search_elements(
                            tname,
                            lexical_strategy=params.lexical_query_strategy,
                            patent_elements=deduped_all,
                            target_weight=params.bm25_target_weight,
                            context_weight=params.bm25_context_weight,
                            require_target_match=params.bm25_require_target_match,
                            top_k=params.bm25_depth,
                            patent_ids=scope_patent_ids,
                            exclude_patent_ids=excl_ids or None,
                        )
                        item_latencies["bm25"] = round(time.perf_counter() - t_b, 4)
                        assert_no_leaked_patents(
                            [h.patent_id for h in hits],
                            resolution,
                            stage_label=f"element_bm25.{tid}",
                        )
                        for h in hits:
                            bm25_rows.append(
                                _normalize_element_candidate_metadata(
                                    {
                                        **h.to_dict(),
                                        "bm25_rank": h.rank,
                                        "provenance": "bm25_only",
                                    }
                                )
                            )
                        recorder.record(
                            stage_name="element_retrieval",
                            operation_status="executed",
                            service_or_agent="BM25SearchService.search_elements",
                            symbol_obj=BM25SearchService.search_elements,
                            model="BM25Okapi",
                            retrieval_details={
                                "target_element_id": tid,
                                "target_element": tname,
                                "lexical_strategy": params.lexical_query_strategy,
                                "serialized_query": lex_q,
                                "effective_filters": {"patent_ids": scope_patent_ids, "exclude_patent_ids": excl_ids},
                                "candidate_count": len(bm25_rows),
                            },
                            latency_seconds=item_latencies["bm25"] or 0.0,
                        )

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
                        item_latencies["rrf"] = round(time.perf_counter() - t_r, 4)
                        rrf_rows = [_normalize_element_candidate_metadata(c.to_dict()) for c in fused]
                        assert_no_leaked_patents(
                            [int(r["historical_patent_id"]) for r in rrf_rows],
                            resolution,
                            stage_label=f"element_rrf.{tid}",
                        )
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
                            tname,
                            query_formulation=params.rerank_query_representation,
                            patent_elements=deduped_all,
                        )
                        cand_texts: dict[str, str] = {}
                        metadata_warnings: dict[str, list[str]] = {}
                        for c in prefix:
                            cid = str(c["candidate_id"])
                            txt, missing = _format_rerank_element_text(c, params.rerank_candidate_representation)
                            cand_texts[cid] = txt
                            if missing:
                                metadata_warnings[cid] = missing
                        reranked, raw_meta = rer_svc.rerank(
                            q_rer,
                            prefix,
                            cand_texts,
                            final_top_k=len(prefix),
                            inference_configuration=f"wb_elem_{params.rerank_max_length}_{params.rerank_candidate_representation}",
                        )
                        rer_meta = {
                            **dict(raw_meta or {}),
                            "metadata_warnings_count": len(metadata_warnings),
                            "metadata_warnings": metadata_warnings,
                        }
                        item_latencies["bge"] = round(float(rer_meta.get("latency_seconds") or 0.0), 4)
                        reranked_rows = [_normalize_element_candidate_metadata(r.to_dict()) for r in reranked]
                        assert_no_leaked_patents(
                            [int(r["historical_patent_id"]) for r in reranked_rows],
                            resolution,
                            stage_label=f"element_bge.{tid}",
                        )
                        final_rows = (reranked_rows + tail)[: params.top_k]
                    else:
                        final_rows = base_candidates[: params.top_k]

                    final_normalized = [
                        _normalize_element_candidate_metadata(r, final_rank=i)
                        for i, r in enumerate(final_rows, start=1)
                    ]

                item_latencies["total"] = round(time.perf_counter() - t_item, 4)
                saved_at = _utc_now_iso()
                record_obj = PerUnsurRetrievalRecord(
                    retrieval_run_id=run_id,
                    invention_scope_id=ref.invention_scope_id,
                    target_element_id=tid,
                    target_element_name=tname,
                    status="completed",
                    semantic_query_formulation=params.query_formulation if uses_semantic else "disabled",
                    lexical_query_strategy=params.lexical_query_strategy if uses_bm25 else "disabled",
                    formatted_semantic_query=sem_q,
                    formatted_lexical_query=lex_q,
                    embedding_model_key=params.model_key if uses_semantic else None,
                    embedding_model_identity=spec.model_id if spec is not None else None,
                    query_vector_cache_key=vec_key,
                    query_vector_cache_hit=vec_hit,
                    candidate_representation=params.candidate_representation if uses_semantic else "disabled",
                    lexical_representation=params.lexical_representation if uses_bm25 else "disabled",
                    retrieval_config=params.to_dict(),
                    config_fingerprint=cfg_fp,
                    scope_mode=params.scope_mode,
                    scope_label=scope_label,
                    scope_patent_ids=scope_patent_ids,
                    excluded_patent_ids=excl_ids,
                    corpus_snapshot_hash=self.corpus_snapshot_hash,
                    corpus_snapshot_verified=self.corpus_snapshot_verified,
                    semantic_ranking=semantic_rows,
                    bm25_ranking=bm25_rows,
                    rrf_ranking=rrf_rows,
                    reranked_ranking=reranked_rows,
                    final_ranking=final_normalized,
                    latencies=item_latencies,
                    reranker_telemetry=rer_meta,
                    cache_hit=False,
                    cache_saved_at=saved_at,
                    created_at=saved_at,
                    is_stale=False,
                    stale_reasons=[],
                    dependency_snapshot=dep_snapshot,
                )
                record_dict = record_obj.model_dump()
                cache_key = self.cache.save_stage(
                    ELEMENT_ITEM_CACHE_STAGE,
                    cache_payload,
                    record_dict,
                    model_revision=model_revision,
                    instance_fingerprint=instance_fingerprint,
                )
                record_dict["cache_key"] = cache_key
                per_element_by_id[tid] = record_dict
                completed_count += 1
                if on_target_complete is not None:
                    on_target_complete(tid, record_dict)

            except Exception as exc:
                failed_count += 1
                item_latencies["total"] = round(time.perf_counter() - t_item, 4)
                err_text = f"{type(exc).__name__}: {exc}"
                failed_dict = PerUnsurRetrievalRecord(
                    retrieval_run_id=run_id,
                    invention_scope_id=ref.invention_scope_id,
                    target_element_id=tid,
                    target_element_name=tname,
                    status="failed",
                    error_message=err_text,
                    semantic_query_formulation=params.query_formulation if uses_semantic else "disabled",
                    lexical_query_strategy=params.lexical_query_strategy if uses_bm25 else "disabled",
                    formatted_semantic_query=sem_q,
                    formatted_lexical_query=lex_q,
                    embedding_model_key=params.model_key if uses_semantic else None,
                    embedding_model_identity=spec.model_id if spec is not None else None,
                    query_vector_cache_key=vec_key,
                    query_vector_cache_hit=vec_hit,
                    candidate_representation=params.candidate_representation if uses_semantic else "disabled",
                    lexical_representation=params.lexical_representation if uses_bm25 else "disabled",
                    retrieval_config=params.to_dict(),
                    config_fingerprint=cfg_fp,
                    scope_mode=params.scope_mode,
                    scope_label=scope_label,
                    scope_patent_ids=scope_patent_ids,
                    excluded_patent_ids=excl_ids,
                    corpus_snapshot_hash=self.corpus_snapshot_hash,
                    corpus_snapshot_verified=self.corpus_snapshot_verified,
                    latencies=item_latencies,
                    is_stale=False,
                    stale_reasons=[],
                    dependency_snapshot=dep_snapshot,
                ).model_dump()
                per_element_by_id[tid] = failed_dict
                recorder.record(
                    stage_name="element_retrieval",
                    operation_status="failed",
                    service_or_agent="WorkbenchRetrievalService.run_element_retrieval",
                    symbol_obj=WorkbenchRetrievalService.run_element_retrieval,
                    outputs_summary={"target_element_id": tid, "target_element_name": tname, "error": err_text},
                )
                if on_target_complete is not None:
                    on_target_complete(tid, failed_dict)

        return {
            "schema_version": RETRIEVAL_SCHEMA_VERSION,
            "scope": "element",
            "invention_scope_id": invention_scope_id,
            "params": params.to_dict(),
            "config_fingerprint": cfg_fp,
            "scope_label": scope_label,
            "scope_patent_ids": scope_patent_ids,
            "excluded_patent_ids": excl_ids,
            "corpus_snapshot_hash": self.corpus_snapshot_hash,
            "corpus_snapshot_verified": self.corpus_snapshot_verified,
            "target_order": [r.target_element_id for r in target_refs],
            "targets": [r.target_element_name for r in target_refs],
            "per_element_by_id": per_element_by_id,
            "per_element": per_element_by_id,
            "summary_counts": {
                "total": len(target_refs),
                "completed": completed_count,
                "failed": failed_count,
                "cache_hits": cache_hits_count,
            },
            "total_latency_seconds": round(time.perf_counter() - t_total, 4),
            "cache_hit": (cache_hits_count == len(target_refs) and failed_count == 0),
            "cache_saved_at": _utc_now_iso(),
        }
