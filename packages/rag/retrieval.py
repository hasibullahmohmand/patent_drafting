"""High-level semantic retrieval service, HITL workflow boundary, and CLI runner.

Connects the Phase 3.1 remote HTTP embedding provider (Google Colab) with
PostgreSQL + pgvector Exact KNN search for both patent-level (``all_elements`` /
``title_all_elements``) and element-level (``name_only``) representations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from packages.models.embeddings.base import EmbeddingModelUnavailableError
from packages.models.embeddings.config import EmbeddingConfig, load_embedding_config
from packages.models.embeddings.factory import (
    DEFAULT_PATENT_MODEL_KEYS,
    create_embedding_provider,
    get_model_spec,
)
from packages.models.embeddings.qwen import (
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
)
from packages.models.embeddings.remote_provider import (
    RemoteEmbeddingProvider,
    verify_remote_models_match_registry,
)
from packages.rag.database.connection import get_connection
from packages.rag.database.repositories import fetch_stored_embedding_samples
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.search.semantic import (
    ElementSearchResult,
    PatentSearchResult,
    _resolve_definition_representation_id,
    _resolve_model_id,
    _resolve_patent_representation_id,
    format_element_query_for_formulation,
    format_element_query_text,
    format_patent_query_text,
    search_similar_elements,
    search_similar_patents,
)


@dataclass(frozen=True)
class PatentRetrievalResponse:
    """Structured result for a patent-level semantic retrieval request."""

    query_mode: str
    input_elements: tuple[str, ...]
    input_title: str | None
    formatted_query_text: str
    model_key: str
    representation_name: str
    representation_version: int
    dimensions: int
    top_k: int
    remote_embedding_latency_seconds: float
    db_retrieval_latency_seconds: float
    end_to_end_latency_seconds: float
    results: tuple[PatentSearchResult, ...]
    fixture_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_mode": self.query_mode,
            "fixture_label": self.fixture_label,
            "input_elements": list(self.input_elements),
            "input_title": self.input_title,
            "formatted_query_text": self.formatted_query_text,
            "model_key": self.model_key,
            "representation_name": self.representation_name,
            "representation_version": self.representation_version,
            "dimensions": self.dimensions,
            "top_k": self.top_k,
            "score_type": "cosine_similarity (1.0 - pgvector <=> cosine_distance); not a calibrated probability",
            "remote_embedding_latency_seconds": round(self.remote_embedding_latency_seconds, 4),
            "db_retrieval_latency_seconds": round(self.db_retrieval_latency_seconds, 4),
            "end_to_end_latency_seconds": round(self.end_to_end_latency_seconds, 4),
            "results": [
                {
                    "rank": r.rank,
                    "patent_id": r.patent_id,
                    "patent_code": r.patent_code,
                    "file_name": r.file_name,
                    "title": r.title,
                    "all_elements": list(r.all_elements),
                    "all_elements_source": r.all_elements_source,
                    "cosine_distance": round(r.cosine_distance, 6),
                    "cosine_similarity": round(r.cosine_similarity, 6),
                    "model_id": r.model_id,
                    "representation_id": r.representation_id,
                }
                for r in self.results
            ],
        }


@dataclass(frozen=True)
class ElementRetrievalResponse:
    """Structured result for an element-level semantic retrieval request."""

    query_mode: str
    input_element: str
    formatted_query_text: str
    model_key: str
    representation_name: str
    representation_version: int
    dimensions: int
    top_k: int
    deduplicate_by_element: bool
    patent_ids_filter: tuple[int, ...] | None
    remote_embedding_latency_seconds: float
    db_retrieval_latency_seconds: float
    end_to_end_latency_seconds: float
    results: tuple[ElementSearchResult, ...]
    exclude_patent_ids: tuple[int, ...] | None = None
    exclude_element_ids: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_mode": self.query_mode,
            "input_element": self.input_element,
            "formatted_query_text": self.formatted_query_text,
            "model_key": self.model_key,
            "representation_name": self.representation_name,
            "representation_version": self.representation_version,
            "dimensions": self.dimensions,
            "top_k": self.top_k,
            "deduplicate_by_element": self.deduplicate_by_element,
            "patent_ids_filter": list(self.patent_ids_filter) if self.patent_ids_filter is not None else None,
            "exclude_patent_ids": list(self.exclude_patent_ids) if self.exclude_patent_ids is not None else None,
            "exclude_element_ids": list(self.exclude_element_ids) if self.exclude_element_ids is not None else None,
            "score_type": "cosine_similarity (1.0 - pgvector <=> cosine_distance); not a calibrated probability",
            "remote_embedding_latency_seconds": round(self.remote_embedding_latency_seconds, 4),
            "db_retrieval_latency_seconds": round(self.db_retrieval_latency_seconds, 4),
            "end_to_end_latency_seconds": round(self.end_to_end_latency_seconds, 4),
            "results": [
                {
                    "rank": r.rank,
                    "element_id": r.element_id,
                    "element_name": r.element_name,
                    "reference_number": r.reference_number,
                    "patent_id": r.patent_id,
                    "patent_code": r.patent_code,
                    "file_name": r.file_name,
                    "title": r.title,
                    "matched_definition_id": r.matched_definition_id,
                    "all_elements": list(getattr(r, "all_elements", ())),
                    "definitions": list(r.definitions),
                    "cosine_distance": round(r.cosine_distance, 6),
                    "cosine_similarity": round(r.cosine_similarity, 6),
                    "model_id": r.model_id,
                    "representation_id": r.representation_id,
                }
                for r in self.results
            ],
        }


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero-norm vector.")
    return dot / (norm_a * norm_b)


def extract_approved_element_names(workflow_state: Mapping[str, Any]) -> list[str]:
    """Extract approved Unsur names from a Phase 2 LangGraph state strictly.

    Refuses ``pending``, ``revise_requested``, ``cancelled``, or missing review
    states so unapproved candidates are never silently sent to retrieval.
    """
    status = workflow_state.get("review_status")
    if status != "approved":
        raise ValueError(
            f"Cannot retrieve using workflow state with review_status={status!r}. "
            "Retrieval requires expert-approved elements (review_status='approved')."
        )
    raw_elements = workflow_state.get("approved_elements") or []
    if not raw_elements:
        raise ValueError("Workflow state is approved but 'approved_elements' is empty.")

    names: list[str] = []
    for idx, item in enumerate(raw_elements, start=1):
        if isinstance(item, Mapping):
            raw_name = item.get("name") or item.get("canonical_name") or item.get("element_name") or ""
        elif isinstance(item, str):
            raw_name = item
        else:
            raise ValueError(f"Unsupported approved_elements entry at index {idx}: {type(item).__name__}")
        cleaned = str(raw_name).strip()
        if cleaned:
            names.append(cleaned)

    deduped = dedupe_elements_preserve_order(names)
    if not deduped:
        raise ValueError("Workflow state 'approved_elements' contained no non-blank Unsur names.")
    return deduped


class SemanticRetrievalService:
    """Coordinates remote query embedding generation and PostgreSQL Exact KNN search."""

    def __init__(
        self,
        *,
        provider: RemoteEmbeddingProvider | None = None,
        config: EmbeddingConfig | None = None,
        dsn: str | None = None,
        env_file: Path | str | None = None,
    ) -> None:
        self.env_file = env_file
        self.dsn = dsn
        self.config = config if config is not None else load_embedding_config(
            env_file=env_file,
            require_base_url=(provider is None),
        )
        self.provider = (
            provider
            if provider is not None
            else create_embedding_provider(self.config)
        )

    def _resolve_model_key(self, model_key: str | None) -> str:
        resolved = (model_key or self.config.default_model).strip()
        if not resolved:
            raise EmbeddingModelUnavailableError(
                "No embedding model specified. Pass model_key or set EMBEDDING_DEFAULT_MODEL."
            )
        return resolved

    def embed_patent_query(
        self,
        elements: Sequence[str],
        *,
        model_key: str | None = None,
        query_representation: str = "all_elements",
        title: str | None = None,
    ) -> tuple[str, list[float], float]:
        """Format and embed a patent query for reuse across candidate representations."""
        resolved_model = self._resolve_model_key(model_key)
        deduped = dedupe_elements_preserve_order(elements)
        formatted_text = format_patent_query_text(
            deduped,
            representation_name=query_representation,
            title=title,
        )
        instruction = (
            DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION
            if resolved_model == "qwen3-embedding-0.6b-hf-fp16"
            else None
        )
        t0 = time.perf_counter()
        query_vector = self.provider.embed_query(
            formatted_text,
            resolved_model,
            instruction=instruction,
        )
        return formatted_text, query_vector, time.perf_counter() - t0

    def embed_element_query(
        self,
        element_name: str,
        *,
        model_key: str | None = None,
        query_formulation: str = "element_name_only",
        patent_elements: Sequence[str] | None = None,
    ) -> tuple[str, list[float], float]:
        """Format and embed an element query (never containing target ``Tanım``)."""
        resolved_model = self._resolve_model_key(model_key)
        formatted_text = format_element_query_for_formulation(
            element_name,
            query_formulation=query_formulation,
            patent_elements=patent_elements,
        )
        instruction = (
            DEFAULT_QWEN_QUERY_INSTRUCTION
            if resolved_model == "qwen3-embedding-0.6b-hf-fp16"
            else None
        )
        t0 = time.perf_counter()
        query_vector = self.provider.embed_query(
            formatted_text,
            resolved_model,
            instruction=instruction,
        )
        return formatted_text, query_vector, time.perf_counter() - t0

    def retrieve_similar_patents(
        self,
        elements: Sequence[str],
        *,
        model_key: str | None = None,
        representation_name: str = "all_elements",
        representation_version: int = 1,
        query_representation: str | None = None,
        precomputed_query_vector: Sequence[float] | None = None,
        title: str | None = None,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        fixture_label: str | None = None,
    ) -> PatentRetrievalResponse:
        """Embed an approved Unsur list and search ``patent_embeddings`` via Exact KNN."""
        resolved_model = self._resolve_model_key(model_key)
        spec = get_model_spec(resolved_model)
        deduped = dedupe_elements_preserve_order(elements)
        effective_query_rep = query_representation or representation_name
        formatted_text = format_patent_query_text(
            deduped,
            representation_name=effective_query_rep,
            title=title,
        )

        instruction = (
            DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION
            if resolved_model == "qwen3-embedding-0.6b-hf-fp16"
            else None
        )

        t_total_start = time.perf_counter()
        if precomputed_query_vector is not None:
            query_vector: Sequence[float] = precomputed_query_vector
            embed_latency = 0.0
        else:
            t_embed_start = time.perf_counter()
            query_vector = self.provider.embed_query(
                formatted_text,
                resolved_model,
                instruction=instruction,
            )
            embed_latency = time.perf_counter() - t_embed_start

        t_db_start = time.perf_counter()
        with get_connection(dsn=self.dsn, env_file=self.env_file) as conn:
            with conn.cursor() as cur:
                results = search_similar_patents(
                    cur,
                    model_key=resolved_model,
                    representation_name=representation_name,
                    representation_version=representation_version,
                    query_vector=query_vector,
                    top_k=top_k,
                    patent_ids=patent_ids,
                    exclude_patent_ids=exclude_patent_ids,
                )
        db_latency = time.perf_counter() - t_db_start
        total_latency = time.perf_counter() - t_total_start

        return PatentRetrievalResponse(
            query_mode="patent",
            input_elements=tuple(deduped),
            input_title=title,
            formatted_query_text=formatted_text,
            model_key=resolved_model,
            representation_name=representation_name,
            representation_version=representation_version,
            dimensions=spec.dimensions,
            top_k=top_k,
            remote_embedding_latency_seconds=embed_latency,
            db_retrieval_latency_seconds=db_latency,
            end_to_end_latency_seconds=total_latency,
            results=tuple(results),
            fixture_label=fixture_label,
        )

    def search_patents_with_vector(
        self,
        query_vector: Sequence[float],
        *,
        model_key: str | None = None,
        representation_name: str = "all_elements",
        representation_version: int = 1,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
    ) -> tuple[list[PatentSearchResult], float]:
        """Run patent-level Exact KNN search using a precomputed query vector."""
        resolved_model = self._resolve_model_key(model_key)
        t_db_start = time.perf_counter()
        with get_connection(dsn=self.dsn, env_file=self.env_file) as conn:
            with conn.cursor() as cur:
                results = search_similar_patents(
                    cur,
                    model_key=resolved_model,
                    representation_name=representation_name,
                    representation_version=representation_version,
                    query_vector=query_vector,
                    top_k=top_k,
                    patent_ids=patent_ids,
                    exclude_patent_ids=exclude_patent_ids,
                )
        return results, time.perf_counter() - t_db_start

    def search_elements_with_vector(
        self,
        query_vector: Sequence[float],
        *,
        model_key: str | None = None,
        representation_name: str = "name_only",
        representation_version: int = 1,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        exclude_element_ids: Sequence[int] | None = None,
        deduplicate_by_element: bool = True,
    ) -> tuple[list[ElementSearchResult], float]:
        """Run element-level Exact KNN search using a precomputed query vector."""
        resolved_model = self._resolve_model_key(model_key)
        t_db_start = time.perf_counter()
        with get_connection(dsn=self.dsn, env_file=self.env_file) as conn:
            with conn.cursor() as cur:
                results = search_similar_elements(
                    cur,
                    model_key=resolved_model,
                    representation_name=representation_name,
                    representation_version=representation_version,
                    query_vector=query_vector,
                    top_k=top_k,
                    patent_ids=patent_ids,
                    exclude_patent_ids=exclude_patent_ids,
                    exclude_element_ids=exclude_element_ids,
                    deduplicate_by_element=deduplicate_by_element,
                )
        return results, time.perf_counter() - t_db_start

    def retrieve_similar_elements(
        self,
        element_name: str,
        *,
        model_key: str | None = None,
        representation_name: str = "name_only",
        representation_version: int = 1,
        query_formulation: str = "element_name_only",
        patent_elements: Sequence[str] | None = None,
        precomputed_query_vector: Sequence[float] | None = None,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        exclude_element_ids: Sequence[int] | None = None,
        deduplicate_by_element: bool = True,
    ) -> ElementRetrievalResponse:
        """Embed one approved Unsur (without target Tanım) and search ``definition_embeddings``."""
        resolved_model = self._resolve_model_key(model_key)
        spec = get_model_spec(resolved_model)
        if query_formulation == "element_name_only" and representation_name == "name_only":
            formatted_text = format_element_query_text(
                element_name,
                representation_name="name_only",
            )
        else:
            formatted_text = format_element_query_for_formulation(
                element_name,
                query_formulation=query_formulation,
                patent_elements=patent_elements,
            )

        instruction = (
            DEFAULT_QWEN_QUERY_INSTRUCTION
            if resolved_model == "qwen3-embedding-0.6b-hf-fp16"
            else None
        )

        t_total_start = time.perf_counter()
        if precomputed_query_vector is not None:
            query_vector: Sequence[float] = precomputed_query_vector
            embed_latency = 0.0
        else:
            t_embed_start = time.perf_counter()
            query_vector = self.provider.embed_query(
                formatted_text,
                resolved_model,
                instruction=instruction,
            )
            embed_latency = time.perf_counter() - t_embed_start

        results, db_latency = self.search_elements_with_vector(
            query_vector,
            model_key=resolved_model,
            representation_name=representation_name,
            representation_version=representation_version,
            top_k=top_k,
            patent_ids=patent_ids,
            exclude_patent_ids=exclude_patent_ids,
            exclude_element_ids=exclude_element_ids,
            deduplicate_by_element=deduplicate_by_element,
        )
        total_latency = time.perf_counter() - t_total_start

        return ElementRetrievalResponse(
            query_mode="element",
            input_element=element_name.strip(),
            formatted_query_text=formatted_text,
            model_key=resolved_model,
            representation_name=representation_name,
            representation_version=representation_version,
            dimensions=spec.dimensions,
            top_k=top_k,
            deduplicate_by_element=deduplicate_by_element,
            patent_ids_filter=tuple(int(x) for x in patent_ids) if patent_ids is not None else None,
            exclude_patent_ids=tuple(int(x) for x in exclude_patent_ids) if exclude_patent_ids is not None else None,
            exclude_element_ids=tuple(int(x) for x in exclude_element_ids) if exclude_element_ids is not None else None,
            remote_embedding_latency_seconds=embed_latency,
            db_retrieval_latency_seconds=db_latency,
            end_to_end_latency_seconds=total_latency,
            results=tuple(results),
        )

    def check_stored_vector_compatibility(
        self,
        *,
        model_key: str,
        representation_name: str,
        scope: str,
        representation_version: int = 1,
        sample_size: int = 3,
    ) -> dict[str, Any]:
        """Re-embed stored ``embedded_text`` samples remotely and compare with pgvector rows."""
        spec = get_model_spec(model_key)
        with get_connection(dsn=self.dsn, env_file=self.env_file) as conn:
            with conn.cursor() as cur:
                model_id, _ = _resolve_model_id(cur, model_key)
                if scope == "patent":
                    rep_id = _resolve_patent_representation_id(
                        cur, representation_name, representation_version
                    )
                elif scope == "definition":
                    rep_id = _resolve_definition_representation_id(
                        cur, representation_name, representation_version
                    )
                else:
                    raise ValueError(f"Unsupported scope {scope!r}; expected 'patent' or 'definition'.")

                samples = fetch_stored_embedding_samples(
                    cur,
                    model_id=model_id,
                    representation_id=rep_id,
                    scope=scope,
                    limit=sample_size,
                )

        if not samples:
            raise ValueError(
                f"No stored vectors found for model={model_key!r}, "
                f"representation={representation_name!r} v{representation_version} ({scope})."
            )

        texts = [s["embedded_text"] for s in samples]
        t0 = time.perf_counter()
        remote_vecs = self.provider.embed_documents(texts, model_key)
        remote_latency = time.perf_counter() - t0

        comparisons: list[dict[str, Any]] = []
        for sample, remote_vec in zip(samples, remote_vecs):
            stored_vec = sample["vector"]
            cos_sim = _cosine_similarity(stored_vec, remote_vec)
            abs_diffs = [abs(a - b) for a, b in zip(stored_vec, remote_vec)]
            l2_diff = math.sqrt(sum(d * d for d in abs_diffs))
            comparisons.append(
                {
                    "entity_id": sample["entity_id"],
                    "patent_code": sample["patent_code"],
                    "label": sample.get("file_name") or sample.get("element_name"),
                    "text_preview": sample["embedded_text"][:140],
                    "cosine_similarity": round(cos_sim, 6),
                    "l2_diff": round(l2_diff, 6),
                    "max_abs_diff": round(max(abs_diffs), 6),
                }
            )

        sims = [c["cosine_similarity"] for c in comparisons]
        return {
            "model_key": model_key,
            "db_model_id": model_id,
            "model_id": spec.model_id,
            "quantization": spec.quantization,
            "dimensions": spec.dimensions,
            "scope": scope,
            "representation_name": representation_name,
            "representation_version": representation_version,
            "sample_count": len(comparisons),
            "remote_batch_latency_seconds": round(remote_latency, 4),
            "min_cosine_similarity": min(sims),
            "max_cosine_similarity": max(sims),
            "mean_cosine_similarity": round(sum(sims) / len(sims), 6),
            "samples": comparisons,
        }


def retrieve_for_approved_workflow(
    workflow_state: Mapping[str, Any],
    retrieval_service: SemanticRetrievalService,
    *,
    model_key: str | None = None,
    representation_name: str = "all_elements",
    top_k: int = 10,
    include_title: bool = False,
) -> PatentRetrievalResponse:
    """Integration boundary connecting an approved Phase 2 LangGraph state to retrieval."""
    approved_names = extract_approved_element_names(workflow_state)
    title: str | None = None
    if include_title:
        analysis = workflow_state.get("invention_analysis")
        if isinstance(analysis, Mapping):
            raw_title = analysis.get("title") or analysis.get("invention_title")
            if raw_title:
                title = str(raw_title)
    return retrieval_service.retrieve_similar_patents(
        approved_names,
        model_key=model_key,
        representation_name=representation_name,
        title=title,
        top_k=top_k,
    )


def _parse_int_csv(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    values: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        values.append(int(tok))
    return values


def _load_elements_from_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Elements file is empty: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        raw_list = payload.get("elements") if isinstance(payload, dict) else payload
        if not isinstance(raw_list, list):
            raise ValueError(f"Unsupported JSON elements fixture format in {path}")
        names: list[str] = []
        for item in raw_list:
            if isinstance(item, dict):
                val = item.get("canonical_name") or item.get("name") or item.get("element_name") or ""
            else:
                val = item
            cleaned = str(val).strip()
            if cleaned:
                names.append(cleaned)
        return names
    raw_items: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            raw_items.append(cleaned)
    return raw_items


def _parse_elements_arg(raw: str | None, elements_file: Path | None) -> list[str]:
    if elements_file is not None:
        return _load_elements_from_file(elements_file)
    if not raw or not raw.strip():
        raise ValueError("Provide --elements or --elements-file for patent-level retrieval.")
    if "\n" in raw:
        return [line.strip() for line in raw.splitlines() if line.strip()]
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ARIES Phase 3.1 remote embedding & pgvector semantic retrieval runner."
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Path to .env file.")
    parser.add_argument("--health-check", action="store_true", help="Check remote embedding service health.")
    parser.add_argument(
        "--check-compatibility",
        action="store_true",
        help="Re-embed stored database samples remotely and compare with pgvector vectors.",
    )
    parser.add_argument("--sample-size", type=int, default=3, help="Sample size for --check-compatibility.")
    parser.add_argument("--scope", choices=("patent", "definition"), default="patent", help="Scope for --check-compatibility.")
    parser.add_argument("--mode", choices=("patent", "element"), default="patent", help="Retrieval mode.")
    parser.add_argument("--model", default=None, help="Single registered model key.")
    parser.add_argument("--all-models", action="store_true", help="Run across all 3 remote-compatible models.")
    parser.add_argument("--representation", default=None, help="Representation name (default: all_elements or name_only).")
    parser.add_argument("--element", default=None, help="Single Unsur name for element-level retrieval.")
    parser.add_argument("--elements", default=None, help="Comma- or newline-separated Unsur list for patent-level retrieval.")
    parser.add_argument("--elements-file", type=Path, default=None, help="Plain-text or JSON fixture file with Unsur list.")
    parser.add_argument("--title", default=None, help="Optional patent title for title_all_elements.")
    parser.add_argument("--fixture-label", default=None, help="Explicit label when running a non-human-approved test fixture.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--patent-ids", default=None, help="Comma-separated patent IDs to restrict search.")
    parser.add_argument("--exclude-patent-ids", default=None, help="Comma-separated patent IDs to exclude (patent mode).")
    parser.add_argument("--include-duplicates", action="store_true", help="Do not deduplicate element-level results by element_id.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save structured JSON output.")
    args = parser.parse_args(argv)

    service = SemanticRetrievalService(env_file=args.env_file)
    model_keys = list(DEFAULT_PATENT_MODEL_KEYS) if args.all_models else [
        service._resolve_model_key(args.model)
    ]

    output_payload: dict[str, Any]
    if args.health_check:
        health = service.provider.health_check()
        compatibility = verify_remote_models_match_registry(health)
        output_payload = {
            "health": {
                "status": health.status,
                "endpoint_url": health.endpoint_url,
                "device": health.device,
                "gpu": health.gpu,
                "latency_seconds": round(health.latency_seconds, 4),
                "loaded_models": list(health.loaded_models.keys()),
                "failed_models": health.failed_models,
            },
            "registry_compatibility": compatibility,
        }
    elif args.check_compatibility:
        rep = args.representation or ("all_elements" if args.scope == "patent" else "name_only")
        reports = [
            service.check_stored_vector_compatibility(
                model_key=mk,
                representation_name=rep,
                scope=args.scope,
                sample_size=args.sample_size,
            )
            for mk in model_keys
        ]
        output_payload = {"compatibility_reports": reports}
    elif args.mode == "patent":
        rep = args.representation or "all_elements"
        elements = _parse_elements_arg(args.elements, args.elements_file)
        include_ids = _parse_int_csv(args.patent_ids)
        exclude_ids = _parse_int_csv(args.exclude_patent_ids)
        runs = [
            service.retrieve_similar_patents(
                elements,
                model_key=mk,
                representation_name=rep,
                title=args.title,
                top_k=args.top_k,
                patent_ids=include_ids,
                exclude_patent_ids=exclude_ids,
                fixture_label=args.fixture_label,
            ).to_dict()
            for mk in model_keys
        ]
        output_payload = {"runs": runs}
    else:
        rep = args.representation or "name_only"
        if not args.element or not args.element.strip():
            raise SystemExit("Provide --element for --mode element.")
        include_ids = _parse_int_csv(args.patent_ids)
        runs = [
            service.retrieve_similar_elements(
                args.element,
                model_key=mk,
                representation_name=rep,
                top_k=args.top_k,
                patent_ids=include_ids,
                deduplicate_by_element=not args.include_duplicates,
            ).to_dict()
            for mk in model_keys
        ]
        output_payload = {"runs": runs}

    rendered = json.dumps(output_payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved retrieval output to {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
