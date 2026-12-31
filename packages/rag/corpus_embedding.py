"""Resumable, idempotent corporate corpus embedding generation service."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter

from packages.domain.corporate import SearchRepresentation
from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
    RepresentationEmbedding,
    StoredEmbeddingRecord,
)
from packages.domain.enums import SearchRepresentationType
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.ports import SourceUnitOfWorkFactory
from packages.models.batch_service import EmbeddingBatchService
from packages.models.gateway import ModelGateway
from packages.rag.bm25 import (
    BM25Document,
    calculate_corpus_fingerprint,
    load_corpus,
)
from packages.rag.embedding_errors import (
    EmbeddingStorageIntegrityError,
    EmbeddingStorageValidationError,
)
from packages.rag.embedding_ports import EmbeddingUnitOfWorkFactory

DEFAULT_PAGE_SIZE = 256
TOKEN_COUNT_CHUNK_SIZE = 256


@dataclass(frozen=True, slots=True)
class CorpusSelection:
    """Versioned corporate search corpus slice to embed."""

    source_import_id: int
    representation_type: SearchRepresentationType
    representation_version: str = "1"
    normalization_version: str = "1"
    quality_rule_version: str = "1"
    context_version: str = "1"

    def __post_init__(self) -> None:
        if type(self.source_import_id) is not int or self.source_import_id <= 0:
            raise EmbeddingStorageValidationError(
                "source_import_id must be a positive integer."
            )
        if not isinstance(self.representation_type, SearchRepresentationType):
            raise EmbeddingStorageValidationError(
                "Invalid representation_type."
            )
        for value in (
            self.representation_version,
            self.normalization_version,
            self.quality_rule_version,
            self.context_version,
        ):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise EmbeddingStorageValidationError(
                    "Processing version values must be non-empty trimmed strings."
                )


@dataclass(frozen=True, slots=True)
class CorpusEmbeddingProgress:
    """Progress snapshot emitted after each processed page."""

    page_index: int
    total_pages: int
    processed_representations: int
    total_representations: int
    generated_vectors: int
    created_bindings: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class CorpusEmbeddingReport:
    """Serializable execution report for corpus embedding generation."""

    source_import_id: int
    representation_type: str
    representation_version: str
    normalization_version: str
    quality_rule_version: str
    context_version: str
    corpus_fingerprint: str
    model_id: str
    model_revision: str
    config_fingerprint: str
    artifact_fingerprint: str
    dimension: int
    max_tokens: int
    dry_run: bool
    page_size: int
    total_representations: int
    unique_input_count: int
    duplicate_input_count: int
    already_bound_count: int
    existing_vector_count: int
    missing_vector_count: int
    missing_binding_count: int
    generated_vector_count: int
    created_binding_count: int
    batch_count: int
    page_count: int
    max_token_count: int | None
    verified_bound_count: int
    coverage_ratio: float
    elapsed_seconds: float
    vectors_per_second: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )


def exact_input_sha256(text: str) -> str:
    """Compute exact UTF-8 SHA-256 without modifying search text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CorpusEmbeddingService:
    """Generate and bind document embeddings for a versioned corporate corpus."""

    def __init__(
        self,
        *,
        source_uow_factory: SourceUnitOfWorkFactory,
        embedding_uow_factory: EmbeddingUnitOfWorkFactory,
        gateway: ModelGateway,
        batch_service: EmbeddingBatchService,
    ) -> None:
        self._source_uow_factory = source_uow_factory
        self._embedding_uow_factory = embedding_uow_factory
        self._gateway = gateway
        self._batch_service = batch_service

    def _load_snapshot_corpus(
        self,
        selection: CorpusSelection,
    ) -> tuple[tuple[SearchRepresentation, ...], str]:
        with self._source_uow_factory.snapshot() as source_uow:
            representations = load_corpus(
                source_uow.corporate_repository,
                selection.source_import_id,
                selection.representation_type,
                representation_version=selection.representation_version,
                normalization_version=selection.normalization_version,
                quality_rule_version=selection.quality_rule_version,
                context_version=selection.context_version,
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
        if len(documents) != len(representations):
            raise SourceDataIntegrityError(
                "Corpus contains unpersisted representations."
            )

        corpus_fingerprint = calculate_corpus_fingerprint(
            source_import_id=selection.source_import_id,
            representation_type=selection.representation_type,
            representation_version=selection.representation_version,
            normalization_version=selection.normalization_version,
            quality_rule_version=selection.quality_rule_version,
            context_version=selection.context_version,
            documents=documents,
        )
        return representations, corpus_fingerprint

    def _inspect_existing_state(
        self,
        identity: EmbeddingModelIdentity,
        rep_items: tuple[tuple[int, str, str], ...],
        unique_hashes: tuple[str, ...],
        *,
        page_size: int,
    ) -> tuple[int | None, set[int], set[str]]:
        """Inspect currently bound representation IDs and stored input hashes."""
        with self._embedding_uow_factory() as uow:
            model = uow.model_repository.get_by_identity(
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            if model is None:
                return None, set(), set()

            bound_rep_ids: set[int] = set()
            for offset in range(0, len(rep_items), page_size):
                chunk = rep_items[offset : offset + page_size]
                chunk_ids = tuple(item[0] for item in chunk)
                expected_hash_by_id = {item[0]: item[2] for item in chunk}
                bindings = uow.binding_repository.get_many(
                    search_representation_ids=chunk_ids,
                    embedding_model_id=model.id,
                )
                for rep_id, binding in bindings.items():
                    if binding.input_sha256 != expected_hash_by_id[rep_id]:
                        raise EmbeddingStorageIntegrityError(
                            "Existing representation binding hash does not match corpus."
                        )
                    bound_rep_ids.add(rep_id)

            existing_hashes: set[str] = set()
            for offset in range(0, len(unique_hashes), page_size):
                chunk_hashes = unique_hashes[offset : offset + page_size]
                records = uow.embedding_repository.get_many_by_keys(
                    embedding_model_id=model.id,
                    purpose="document",
                    input_hashes=chunk_hashes,
                )
                existing_hashes.update(records.keys())

            return model.id, bound_rep_ids, existing_hashes

    def _count_max_tokens(
        self,
        model_key: str,
        unique_texts: tuple[str, ...],
        *,
        max_tokens: int,
    ) -> int:
        max_observed = 0
        for offset in range(0, len(unique_texts), TOKEN_COUNT_CHUNK_SIZE):
            chunk = unique_texts[offset : offset + TOKEN_COUNT_CHUNK_SIZE]
            counts = self._gateway.count_tokens(
                model_key,
                chunk,
                purpose="document",
            )
            chunk_max = max(counts)
            if chunk_max > max_tokens:
                raise EmbeddingStorageValidationError(
                    f"Corpus input exceeds configured max_tokens ({chunk_max} > {max_tokens})."
                )
            if chunk_max > max_observed:
                max_observed = chunk_max
        return max_observed

    def _verify_full_coverage(
        self,
        model_id: int,
        rep_items: tuple[tuple[int, str, str], ...],
        *,
        page_size: int,
    ) -> int:
        verified = 0
        with self._embedding_uow_factory() as uow:
            for offset in range(0, len(rep_items), page_size):
                chunk = rep_items[offset : offset + page_size]
                chunk_ids = tuple(item[0] for item in chunk)
                expected_hash_by_id = {item[0]: item[2] for item in chunk}
                bindings = uow.binding_repository.get_many(
                    search_representation_ids=chunk_ids,
                    embedding_model_id=model_id,
                )
                if len(bindings) != len(chunk):
                    raise EmbeddingStorageIntegrityError(
                        "Corpus embedding coverage verification failed: missing bindings."
                    )
                for rep_id, binding in bindings.items():
                    if (
                        binding.embedding_model_id != model_id
                        or binding.purpose != "document"
                        or binding.input_sha256 != expected_hash_by_id[rep_id]
                    ):
                        raise EmbeddingStorageIntegrityError(
                            "Corpus embedding coverage verification failed: invalid binding."
                        )
                    verified += 1
        return verified

    def run(
        self,
        selection: CorpusSelection,
        model_key: str,
        *,
        dry_run: bool = True,
        page_size: int = DEFAULT_PAGE_SIZE,
        check_tokens_on_dry_run: bool = True,
        progress_callback: Callable[[CorpusEmbeddingProgress], None] | None = None,
    ) -> CorpusEmbeddingReport:
        if type(page_size) is not int or page_size < 1:
            raise EmbeddingStorageValidationError("page_size must be a positive integer.")

        started = perf_counter()

        config, artifact_fingerprint, _ = self._gateway.describe(model_key)
        identity = EmbeddingModelIdentity.from_config(config, artifact_fingerprint)

        representations, corpus_fingerprint = self._load_snapshot_corpus(selection)

        rep_items: list[tuple[int, str, str]] = []
        unique_text_by_hash: dict[str, str] = {}
        for rep in representations:
            if rep.id is None:
                raise SourceDataIntegrityError("Unpersisted search representation.")
            input_hash = exact_input_sha256(rep.search_text)
            previous = unique_text_by_hash.setdefault(input_hash, rep.search_text)
            if previous != rep.search_text:
                raise SourceDataIntegrityError("Input SHA-256 collision detected.")
            rep_items.append((rep.id, rep.search_text, input_hash))

        rep_tuple = tuple(rep_items)
        unique_hashes = tuple(unique_text_by_hash.keys())
        total_reps = len(rep_tuple)
        unique_count = len(unique_hashes)
        duplicate_count = total_reps - unique_count

        model_id, bound_rep_ids, existing_hashes = self._inspect_existing_state(
            identity,
            rep_tuple,
            unique_hashes,
            page_size=page_size,
        )

        already_bound_count = len(bound_rep_ids)
        existing_vector_count = len(existing_hashes)
        missing_vector_count = unique_count - existing_vector_count
        missing_binding_count = total_reps - already_bound_count

        if dry_run:
            max_token_count = (
                self._count_max_tokens(
                    model_key,
                    tuple(unique_text_by_hash.values()),
                    max_tokens=config.max_tokens,
                )
                if check_tokens_on_dry_run
                else None
            )
            elapsed = perf_counter() - started
            return CorpusEmbeddingReport(
                source_import_id=selection.source_import_id,
                representation_type=selection.representation_type.value,
                representation_version=selection.representation_version,
                normalization_version=selection.normalization_version,
                quality_rule_version=selection.quality_rule_version,
                context_version=selection.context_version,
                corpus_fingerprint=corpus_fingerprint,
                model_id=config.model_id,
                model_revision=config.revision,
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
                dimension=config.dimension,
                max_tokens=config.max_tokens,
                dry_run=True,
                page_size=page_size,
                total_representations=total_reps,
                unique_input_count=unique_count,
                duplicate_input_count=duplicate_count,
                already_bound_count=already_bound_count,
                existing_vector_count=existing_vector_count,
                missing_vector_count=missing_vector_count,
                missing_binding_count=missing_binding_count,
                generated_vector_count=0,
                created_binding_count=0,
                batch_count=0,
                page_count=0,
                max_token_count=max_token_count,
                verified_bound_count=already_bound_count,
                coverage_ratio=already_bound_count / total_reps,
                elapsed_seconds=elapsed,
                vectors_per_second=0.0,
            )

        # Ensure immutable model identity is registered before page processing.
        with self._embedding_uow_factory() as uow:
            stored_model, _ = uow.model_repository.get_or_create(identity)
            uow.commit()
        model_id = stored_model.id

        unbound_items = tuple(
            item for item in rep_tuple if item[0] not in bound_rep_ids
        )
        total_pages = (len(unbound_items) + page_size - 1) // page_size

        generated_vector_count = 0
        created_binding_count = 0
        batch_count = 0
        processed_reps = already_bound_count

        for page_index in range(total_pages):
            offset = page_index * page_size
            page_items = unbound_items[offset : offset + page_size]
            page_hashes = tuple(dict.fromkeys(item[2] for item in page_items))

            # Short read transaction: check authoritative DB state for this page.
            with self._embedding_uow_factory() as uow:
                existing_records = uow.embedding_repository.get_many_by_keys(
                    embedding_model_id=model_id,
                    purpose="document",
                    input_hashes=page_hashes,
                )

            missing_page_hashes = tuple(
                h for h in page_hashes if h not in existing_records
            )

            generated_records_to_persist: tuple[EmbeddingRecord, ...] = ()
            if missing_page_hashes:
                missing_texts = tuple(
                    unique_text_by_hash[h] for h in missing_page_hashes
                )
                # GPU / model inference happens strictly outside any DB transaction.
                execution = self._batch_service.embed(
                    model_key,
                    missing_texts,
                    purpose="document",
                )
                if (
                    execution.batch.config != config
                    or execution.artifact_fingerprint != artifact_fingerprint
                ):
                    raise EmbeddingStorageIntegrityError(
                        "Embedding batch identity mismatch during corpus generation."
                    )

                generated_vector_count += execution.stats.generated_count
                batch_count += execution.stats.batch_count

                generated_records_to_persist = tuple(
                    EmbeddingRecord.from_batch(
                        stored_model,
                        execution.batch,
                        artifact_fingerprint=execution.artifact_fingerprint,
                        index=idx,
                    )
                    for idx in range(len(missing_page_hashes))
                )

            # Short atomic write transaction: persist vectors (idempotently) and bindings.
            with self._embedding_uow_factory() as uow:
                records_by_hash: dict[str, StoredEmbeddingRecord] = dict(
                    existing_records
                )
                if generated_records_to_persist:
                    persisted = uow.embedding_repository.get_or_create_many(
                        generated_records_to_persist
                    )
                    for stored_rec, _ in persisted:
                        records_by_hash[stored_rec.input_sha256] = stored_rec

                bindings = tuple(
                    RepresentationEmbedding.from_record(
                        search_representation_id=rep_id,
                        input_sha256=input_hash,
                        record=records_by_hash[input_hash],
                    )
                    for rep_id, _, input_hash in page_items
                )
                persisted_bindings = uow.binding_repository.get_or_create_many(
                    bindings
                )
                created_binding_count += sum(
                    1 for _, created in persisted_bindings if created
                )
                uow.commit()

            processed_reps += len(page_items)
            if progress_callback is not None:
                progress_callback(
                    CorpusEmbeddingProgress(
                        page_index=page_index + 1,
                        total_pages=total_pages,
                        processed_representations=processed_reps,
                        total_representations=total_reps,
                        generated_vectors=generated_vector_count,
                        created_bindings=created_binding_count,
                        elapsed_seconds=perf_counter() - started,
                    )
                )

        verified_bound_count = self._verify_full_coverage(
            model_id,
            rep_tuple,
            page_size=page_size,
        )
        elapsed = perf_counter() - started
        vectors_per_second = (
            generated_vector_count / elapsed if elapsed > 0 else 0.0
        )

        return CorpusEmbeddingReport(
            source_import_id=selection.source_import_id,
            representation_type=selection.representation_type.value,
            representation_version=selection.representation_version,
            normalization_version=selection.normalization_version,
            quality_rule_version=selection.quality_rule_version,
            context_version=selection.context_version,
            corpus_fingerprint=corpus_fingerprint,
            model_id=config.model_id,
            model_revision=config.revision,
            config_fingerprint=identity.config_fingerprint,
            artifact_fingerprint=identity.artifact_fingerprint,
            dimension=config.dimension,
            max_tokens=config.max_tokens,
            dry_run=False,
            page_size=page_size,
            total_representations=total_reps,
            unique_input_count=unique_count,
            duplicate_input_count=duplicate_count,
            already_bound_count=already_bound_count,
            existing_vector_count=existing_vector_count,
            missing_vector_count=missing_vector_count,
            missing_binding_count=missing_binding_count,
            generated_vector_count=generated_vector_count,
            created_binding_count=created_binding_count,
            batch_count=batch_count,
            page_count=total_pages,
            max_token_count=None,
            verified_bound_count=verified_bound_count,
            coverage_ratio=verified_bound_count / total_reps,
            elapsed_seconds=elapsed,
            vectors_per_second=vectors_per_second,
        )
