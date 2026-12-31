"""Versioned dense semantic retrieval over pgvector corpus snapshots (DEV-014)."""

import hashlib
import math
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal, Protocol

from pydantic import Field, model_validator

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    Sha256Digest,
    to_float32_vector,
)
from packages.domain.enums import RetrievalMethod, SearchRepresentationType
from packages.domain.raw_sources import NonEmptyString, PositiveInteger, RawSourceModel
from packages.domain.retrieval import SearchQuery
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.ports import SourceUnitOfWorkFactory
from packages.models.gateway import ModelGateway
from packages.rag.bm25 import (
    BM25Document,
    calculate_corpus_fingerprint,
    load_corpus,
)
from packages.rag.embedding_errors import EmbeddingStorageIntegrityError
from packages.rag.embedding_ports import EmbeddingUnitOfWorkFactory


class DenseCandidate(Protocol):
    representation_id: int
    definition_id: int
    representation_type: SearchRepresentationType
    embedding_record_id: int
    input_sha256: str
    cosine_distance: float


class DenseSearchExecutor(Protocol):
    def search_exact_cosine(
        self,
        *,
        embedding_model_id: int,
        query_vector: tuple[float, ...],
        source_import_id: int,
        representation_type: SearchRepresentationType,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
        top_k: int = 20,
    ) -> tuple[DenseCandidate, ...]: ...

    def count_bound_representations(
        self,
        *,
        embedding_model_id: int,
        source_import_id: int,
        representation_type: SearchRepresentationType,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> int: ...


class DenseCorpusSnapshot(RawSourceModel):
    """Immutable identity binding a corporate corpus snapshot to an embedding model."""

    source_import_id: PositiveInteger
    representation_type: SearchRepresentationType
    representation_version: NonEmptyString = "1"
    normalization_version: NonEmptyString = "1"
    quality_rule_version: NonEmptyString = "1"
    context_version: NonEmptyString = "1"
    document_count: PositiveInteger
    corpus_fingerprint: Sha256Digest
    embedding_model_id: PositiveInteger
    config_fingerprint: Sha256Digest
    artifact_fingerprint: Sha256Digest


class DenseSearchHit(RawSourceModel):
    """A ranked dense semantic search candidate with full corporate/Excel provenance."""

    representation_id: PositiveInteger
    definition_id: PositiveInteger
    representation_type: SearchRepresentationType
    embedding_record_id: PositiveInteger
    input_sha256: Sha256Digest
    rank: PositiveInteger
    cosine_distance: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    cosine_similarity: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    retrieval_method: Literal[RetrievalMethod.DENSE] = RetrievalMethod.DENSE
    element_name: str = ""
    definition_text: str = ""
    source_file_name: str = ""
    patent_title: str | None = None
    excel_sheet_name: str | None = None
    excel_row_number: int | None = None


class DenseSearchResult(RawSourceModel):
    """Validated dense retrieval result."""

    query: SearchQuery
    snapshot: DenseCorpusSnapshot
    query_text: str
    query_input_sha256: Sha256Digest | None
    hits: tuple[DenseSearchHit, ...] = ()

    @property
    def hit_count(self) -> int:
        return len(self.hits)

    @property
    def has_hits(self) -> bool:
        return bool(self.hits)

    @model_validator(mode="after")
    def validate_hits(self):
        if self.query.representation_type != self.snapshot.representation_type:
            raise ValueError("Query and snapshot representation types differ.")
        if len(self.hits) > self.query.top_k:
            raise ValueError("Dense result exceeds top_k.")

        seen_reps = set()
        seen_defs = set()
        prev = None
        for expected_rank, hit in enumerate(self.hits, start=1):
            if hit.rank != expected_rank:
                raise ValueError("Dense hit ranks must be sequential.")
            if hit.representation_id in seen_reps:
                raise ValueError("Duplicate representation in dense results.")
            if hit.definition_id in seen_defs:
                raise ValueError("Duplicate definition in dense results.")
            if prev is not None:
                if hit.cosine_distance < prev.cosine_distance - 1e-12:
                    raise ValueError("Dense hits must be ordered by ascending cosine distance.")
                if (
                    abs(hit.cosine_distance - prev.cosine_distance) <= 1e-12
                    and hit.representation_id < prev.representation_id
                ):
                    raise ValueError("Invalid deterministic tie-breaking order.")
            seen_reps.add(hit.representation_id)
            seen_defs.add(hit.definition_id)
            prev = hit
        return self


def build_query_text(query: SearchQuery) -> str:
    """Format a structured SearchQuery into query text matching representation type."""
    if query.representation_type == SearchRepresentationType.DEFINITION_ONLY:
        return query.technical_description.strip()

    lines = [
        f"Unsur: {query.element_name.strip()}",
        f"Tanım: {query.technical_description.strip()}",
    ]
    if query.representation_type == SearchRepresentationType.NAME_DEFINITION:
        return "\n".join(lines)

    if query.patent_title is not None:
        lines.append(f"Patent başlığı: {query.patent_title.strip()}")
    if query.context_terms:
        lines.append("Bağlam unsurları: " + ", ".join(t.strip() for t in query.context_terms))
    return "\n".join(lines)


class DenseRetrievalService:
    """Exact pgvector cosine retrieval over a verified corporate corpus snapshot."""

    def __init__(
        self,
        *,
        snapshot: DenseCorpusSnapshot,
        gateway: ModelGateway,
        model_key: str,
        search_executor_factory: Callable[[], AbstractContextManager[DenseSearchExecutor]],
    ) -> None:
        config, artifact_fingerprint, _ = gateway.describe(model_key)
        identity = EmbeddingModelIdentity.from_config(config, artifact_fingerprint)
        if (
            identity.config_fingerprint != snapshot.config_fingerprint
            or identity.artifact_fingerprint != snapshot.artifact_fingerprint
        ):
            raise EmbeddingStorageIntegrityError(
                "Model provider identity does not match dense corpus snapshot."
            )

        self._snapshot = snapshot
        self._gateway = gateway
        self._model_key = model_key
        self._search_executor_factory = search_executor_factory

    @property
    def snapshot(self) -> DenseCorpusSnapshot:
        return self._snapshot

    @classmethod
    def build_snapshot(
        cls,
        *,
        source_uow_factory: SourceUnitOfWorkFactory,
        embedding_uow_factory: EmbeddingUnitOfWorkFactory,
        search_executor_factory: Callable[[], AbstractContextManager[DenseSearchExecutor]],
        gateway: ModelGateway,
        model_key: str,
        source_import_id: int,
        representation_type: SearchRepresentationType,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> DenseCorpusSnapshot:
        """Build and verify a dense corpus snapshot aligned with BM25 fingerprint."""
        config, artifact_fingerprint, _ = gateway.describe(model_key)
        identity = EmbeddingModelIdentity.from_config(config, artifact_fingerprint)

        with source_uow_factory.snapshot() as source_uow:
            representations = load_corpus(
                source_uow.corporate_repository,
                source_import_id,
                representation_type,
                representation_version=representation_version,
                normalization_version=normalization_version,
                quality_rule_version=quality_rule_version,
                context_version=context_version,
            )

        documents = tuple(
            BM25Document(
                representation_id=item.id,
                definition_id=item.definition_id,
                representation_hash=item.representation_hash,
            )
            for item in representations
            if item.id is not None
        )
        corpus_fingerprint = calculate_corpus_fingerprint(
            source_import_id=source_import_id,
            representation_type=representation_type,
            representation_version=representation_version,
            normalization_version=normalization_version,
            quality_rule_version=quality_rule_version,
            context_version=context_version,
            documents=documents,
        )

        with embedding_uow_factory() as emb_uow:
            stored_model = emb_uow.model_repository.get_by_identity(
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            if stored_model is None:
                raise EmbeddingStorageIntegrityError(
                    "Embedding model identity is not persisted in PostgreSQL."
                )

        with search_executor_factory() as executor:
            bound_count = executor.count_bound_representations(
                embedding_model_id=stored_model.id,
                source_import_id=source_import_id,
                representation_type=representation_type,
                representation_version=representation_version,
                normalization_version=normalization_version,
                quality_rule_version=quality_rule_version,
                context_version=context_version,
            )

        if bound_count != len(documents):
            raise EmbeddingStorageIntegrityError(
                f"Dense corpus coverage incomplete ({bound_count}/{len(documents)})."
            )

        return DenseCorpusSnapshot(
            source_import_id=source_import_id,
            representation_type=representation_type,
            representation_version=representation_version,
            normalization_version=normalization_version,
            quality_rule_version=quality_rule_version,
            context_version=context_version,
            document_count=len(documents),
            corpus_fingerprint=corpus_fingerprint,
            embedding_model_id=stored_model.id,
            config_fingerprint=stored_model.config_fingerprint,
            artifact_fingerprint=stored_model.artifact_fingerprint,
        )

    def validate_current(
        self,
        *,
        source_uow_factory: SourceUnitOfWorkFactory,
        embedding_uow_factory: EmbeddingUnitOfWorkFactory,
    ) -> None:
        """Verify snapshot freshness against current PostgreSQL corpus."""
        current = self.build_snapshot(
            source_uow_factory=source_uow_factory,
            embedding_uow_factory=embedding_uow_factory,
            search_executor_factory=self._search_executor_factory,
            gateway=self._gateway,
            model_key=self._model_key,
            source_import_id=self._snapshot.source_import_id,
            representation_type=self._snapshot.representation_type,
            representation_version=self._snapshot.representation_version,
            normalization_version=self._snapshot.normalization_version,
            quality_rule_version=self._snapshot.quality_rule_version,
            context_version=self._snapshot.context_version,
        )
        if current != self._snapshot:
            raise SourceDataIntegrityError(
                "Dense corpus snapshot is stale."
            )

    def search(self, query: SearchQuery) -> DenseSearchResult:
        """Embed query with purpose='query' and run exact pgvector cosine search."""
        if query.representation_type != self._snapshot.representation_type:
            raise ValueError("Query representation type does not match snapshot.")

        query_text = build_query_text(query)
        if not query_text.strip():
            return DenseSearchResult(
                query=query,
                snapshot=self._snapshot,
                query_text="",
                query_input_sha256=None,
                hits=(),
            )

        # Verify live provider identity still matches snapshot before embedding query.
        current_cfg, current_artifact, _ = self._gateway.describe(self._model_key)
        current_id = EmbeddingModelIdentity.from_config(current_cfg, current_artifact)
        if (
            current_id.config_fingerprint != self._snapshot.config_fingerprint
            or current_id.artifact_fingerprint != self._snapshot.artifact_fingerprint
        ):
            raise EmbeddingStorageIntegrityError(
                "Query embedding model identity no longer matches dense corpus snapshot."
            )

        batch = self._gateway.embed(
            self._model_key,
            (query_text,),
            purpose="query",
        )
        query_vector = to_float32_vector(batch.vectors[0])
        query_hash = hashlib.sha256(query_text.encode("utf-8")).hexdigest()

        with self._search_executor_factory() as executor:
            # Verify bound coverage in the same transaction snapshot as the search.
            bound_count = executor.count_bound_representations(
                embedding_model_id=self._snapshot.embedding_model_id,
                source_import_id=self._snapshot.source_import_id,
                representation_type=self._snapshot.representation_type,
                representation_version=self._snapshot.representation_version,
                normalization_version=self._snapshot.normalization_version,
                quality_rule_version=self._snapshot.quality_rule_version,
                context_version=self._snapshot.context_version,
            )
            if bound_count != self._snapshot.document_count:
                raise EmbeddingStorageIntegrityError(
                    f"Dense corpus snapshot drifted "
                    f"({bound_count}/{self._snapshot.document_count})."
                )

            rows = executor.search_exact_cosine(
                embedding_model_id=self._snapshot.embedding_model_id,
                query_vector=query_vector,
                source_import_id=self._snapshot.source_import_id,
                representation_type=self._snapshot.representation_type,
                representation_version=self._snapshot.representation_version,
                normalization_version=self._snapshot.normalization_version,
                quality_rule_version=self._snapshot.quality_rule_version,
                context_version=self._snapshot.context_version,
                top_k=query.top_k,
            )

        hits = []
        seen_defs: set[int] = set()
        for row in rows:
            if row.definition_id in seen_defs:
                continue
            raw_dist = float(row.cosine_distance)
            if not math.isfinite(raw_dist):
                raise EmbeddingStorageIntegrityError("Non-finite cosine distance.")
            distance = max(0.0, min(2.0, raw_dist))
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            seen_defs.add(row.definition_id)
            hits.append(
                DenseSearchHit(
                    representation_id=row.representation_id,
                    definition_id=row.definition_id,
                    representation_type=row.representation_type,
                    embedding_record_id=row.embedding_record_id,
                    input_sha256=row.input_sha256,
                    rank=len(hits) + 1,
                    cosine_distance=distance,
                    cosine_similarity=similarity,
                    element_name=getattr(row, "element_name", ""),
                    definition_text=getattr(row, "definition_text", ""),
                    source_file_name=getattr(row, "source_file_name", ""),
                    patent_title=getattr(row, "patent_title", None),
                    excel_sheet_name=getattr(row, "excel_sheet_name", None),
                    excel_row_number=getattr(row, "excel_row_number", None),
                )
            )
            if len(hits) >= query.top_k:
                break

        return DenseSearchResult(
            query=query,
            snapshot=self._snapshot,
            query_text=query_text,
            query_input_sha256=query_hash,
            hits=tuple(hits),
        )
