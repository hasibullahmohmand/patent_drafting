"""Versioned BM25 index construction and persistence."""

import errno
import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import bm25s

from packages.domain.corporate import SearchRepresentation
from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import (
    BM25Config,
    BM25IndexManifest,
    LexicalSearchHit,
    LexicalSearchResult,
    SearchQuery,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.ports import (
    CorporateKnowledgeRepository,
    SourceUnitOfWorkFactory,
)
from packages.rag.representations import (
    calculate_representation_hash,
)
from packages.rag.tokenizer import (
    TOKENIZER_VERSION,
    tokenize_query,
    tokenize_representation,
)

DEFAULT_INDEX_ROOT = Path("storage/indexes/bm25")
PAGE_SIZE = 1000


@dataclass(frozen=True, slots=True)
class BM25Document:
    representation_id: int
    definition_id: int
    representation_hash: str


@dataclass(frozen=True, slots=True)
class BM25Index:
    manifest: BM25IndexManifest
    documents: tuple[BM25Document, ...]
    engine: bm25s.BM25


def load_corpus(
    repository: CorporateKnowledgeRepository,
    source_import_id: int,
    representation_type: SearchRepresentationType,
    *,
    representation_version: str = "1",
    normalization_version: str = "1",
    quality_rule_version: str = "1",
    context_version: str = "1",
) -> tuple[SearchRepresentation, ...]:
    """Load and validate a versioned search corpus."""

    filters = {
        "representation_type": representation_type,
        "representation_version": representation_version,
        "normalization_version": normalization_version,
        "quality_rule_version": quality_rule_version,
        "context_version": context_version,
    }

    expected_count = repository.count_search_representations(
        source_import_id,
        **filters,
    )

    if expected_count == 0:
        raise SourceDataIntegrityError(
            "Cannot index an empty corpus."
        )

    documents = []
    definition_ids = set()
    cursor = 0

    while True:
        page = repository.list_search_representations(
            source_import_id,
            after_id=cursor,
            limit=PAGE_SIZE,
            **filters,
        )

        if not page:
            break

        for item in page:
            if item.id is None or item.id <= cursor:
                raise SourceDataIntegrityError(
                    "Invalid corpus pagination."
                )

            if item.definition_id in definition_ids:
                raise SourceDataIntegrityError(
                    "Repeated definition in corpus."
                )

            if (
                item.representation_type != representation_type
                or item.representation_version
                != representation_version
            ):
                raise SourceDataIntegrityError(
                    "Unexpected representation version or type."
                )

            expected_hash = calculate_representation_hash(
                representation_type=item.representation_type,
                representation_version=item.representation_version,
                search_text=item.search_text,
            )

            if expected_hash != item.representation_hash:
                raise SourceDataIntegrityError(
                    "Representation hash mismatch."
                )

            cursor = item.id
            definition_ids.add(item.definition_id)
            documents.append(item)

    final_count = repository.count_search_representations(
        source_import_id,
        **filters,
    )

    if len(documents) != expected_count or final_count != expected_count:
        raise SourceDataIntegrityError(
            "Corpus changed during loading."
        )

    return tuple(documents)


def hash_payload(payload: dict) -> str:
    """Calculate a deterministic SHA-256 fingerprint."""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def calculate_corpus_fingerprint(
    *,
    source_import_id: int,
    representation_type: SearchRepresentationType,
    representation_version: str,
    normalization_version: str,
    quality_rule_version: str,
    context_version: str,
    documents: tuple[BM25Document, ...],
) -> str:
    return hash_payload({
        "source_import_id": source_import_id,
        "representation_type": representation_type.value,
        "representation_version": representation_version,
        "normalization_version": normalization_version,
        "quality_rule_version": quality_rule_version,
        "context_version": context_version,
        "documents": [
            {
                "representation_id": item.representation_id,
                "definition_id": item.definition_id,
                "representation_hash": item.representation_hash,
            }
            for item in documents
        ],
    })


def calculate_index_fingerprint(
    *,
    corpus_fingerprint: str,
    config: BM25Config,
    library_version: str,
) -> str:
    return hash_payload({
        "corpus_fingerprint": corpus_fingerprint,
        "config": config.model_dump(mode="json"),
        "library_version": library_version,
    })


class BM25IndexBuilder:
    """Build BM25 indexes from persisted representations."""

    def build(
        self,
        repository: CorporateKnowledgeRepository,
        source_import_id: int,
        representation_type: SearchRepresentationType,
        *,
        config: BM25Config | None = None,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> BM25Index:

        config = config or BM25Config()

        if config.tokenizer_version != TOKENIZER_VERSION:
            raise ValueError(
                "Unsupported tokenizer version."
            )

        representations = load_corpus(
            repository,
            source_import_id,
            representation_type,
            representation_version=representation_version,
            normalization_version=normalization_version,
            quality_rule_version=quality_rule_version,
            context_version=context_version,
        )

        documents = []
        tokenized_corpus = []

        for item in representations:
            if item.id is None:
                raise SourceDataIntegrityError(
                    "Unpersisted representation."
                )

            tokens = tokenize_representation(
                item.search_text,
                representation_type,
            )

            if not tokens:
                raise SourceDataIntegrityError(
                    f"Empty token list for representation {item.id}."
                )

            documents.append(
                BM25Document(
                    representation_id=item.id,
                    definition_id=item.definition_id,
                    representation_hash=item.representation_hash,
                )
            )

            tokenized_corpus.append(list(tokens))

        documents = tuple(documents)

        library_version = version("bm25s")

        corpus_fingerprint = calculate_corpus_fingerprint(
            source_import_id=source_import_id,
            representation_type=representation_type,
            representation_version=representation_version,
            normalization_version=normalization_version,
            quality_rule_version=quality_rule_version,
            context_version=context_version,
            documents=documents,
        )

        index_fingerprint = calculate_index_fingerprint(
            corpus_fingerprint=corpus_fingerprint,
            config=config,
            library_version=library_version,
        )

        engine = bm25s.BM25(
            method=config.method.value,
            idf_method=config.method.value,
            k1=config.k1,
            b=config.b,
            backend="numpy",
        )

        engine.index(
            tokenized_corpus,
            show_progress=False,
        )

        manifest = BM25IndexManifest(
            source_import_id=source_import_id,
            representation_type=representation_type,
            representation_version=representation_version,
            normalization_version=normalization_version,
            quality_rule_version=quality_rule_version,
            context_version=context_version,
            config=config,
            document_count=len(documents),
            corpus_fingerprint=corpus_fingerprint,
            index_fingerprint=index_fingerprint,
            library_version=library_version,
        )

        return BM25Index(
            manifest=manifest,
            documents=documents,
            engine=engine,
        )


def calculate_file_checksum(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def collect_checksums(directory: Path) -> dict[str, str]:
    checksums = {}

    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise SourceDataIntegrityError(
                "Symbolic links are not allowed in index storage."
            )

        if not path.is_file():
            continue

        relative = path.relative_to(directory).as_posix()

        if relative == "checksums.json":
            continue

        checksums[relative] = calculate_file_checksum(path)

    return checksums


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


class BM25IndexStore:
    """Persist and load immutable BM25 index artifacts."""

    def __init__(
        self,
        root: Path = DEFAULT_INDEX_ROOT,
    ):
        self.root = root

    def get_path(
        self,
        manifest: BM25IndexManifest,
    ) -> Path:
        return (
            self.root
            / f"import_{manifest.source_import_id}"
            / manifest.representation_type.value
            / manifest.index_fingerprint
        )

    def save(self, index: BM25Index) -> Path:
        target = self.get_path(index.manifest)

        if target.exists():
            existing = self.load(
                index.manifest,
            )

            if existing.documents != index.documents:
                raise SourceDataIntegrityError(
                    "Existing index document mapping differs."
                )

            return target

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = Path(
            tempfile.mkdtemp(
                prefix=".building-",
                dir=target.parent,
            )
        )

        try:
            write_json(
                temporary / "manifest.json",
                index.manifest.model_dump(mode="json"),
            )

            write_json(
                temporary / "document_ids.json",
                [
                    {
                        "representation_id": item.representation_id,
                        "definition_id": item.definition_id,
                        "representation_hash": item.representation_hash,
                    }
                    for item in index.documents
                ],
            )

            index.engine.save(
                str(temporary / "index"),
                allow_pickle=False,
                show_progress=False,
            )

            write_json(
                temporary / "checksums.json",
                collect_checksums(temporary),
            )

            self._load_directory(
                temporary,
                index.manifest,
            )

            try:
                temporary.rename(target)
            except OSError as exc:
                # Another publisher may have atomically installed the same index.
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.EACCES):
                    raise
                if not target.is_dir():
                    raise
                existing = self.load(index.manifest)
                if existing.documents != index.documents:
                    raise SourceDataIntegrityError(
                        "Concurrent index document mapping differs."
                    ) from exc

            return target

        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def load(
        self,
        expected: BM25IndexManifest,
    ) -> BM25Index:
        return self._load_directory(
            self.get_path(expected),
            expected,
        )

    def _load_directory(
        self,
        directory: Path,
        expected: BM25IndexManifest,
    ) -> BM25Index:

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        stored_checksums = json.loads(
            (directory / "checksums.json").read_text(
                encoding="utf-8"
            )
        )

        if collect_checksums(directory) != stored_checksums:
            raise SourceDataIntegrityError(
                "Index file checksum mismatch."
            )

        manifest = BM25IndexManifest.model_validate_json(
            (directory / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        if manifest != expected:
            raise SourceDataIntegrityError(
                "Index manifest mismatch."
            )

        if manifest.library_version != version("bm25s"):
            raise SourceDataIntegrityError(
                "BM25 library version mismatch."
            )

        if manifest.config.tokenizer_version != TOKENIZER_VERSION:
            raise SourceDataIntegrityError(
                "Tokenizer version mismatch."
            )

        raw_documents = json.loads(
            (directory / "document_ids.json").read_text(
                encoding="utf-8"
            )
        )

        documents = tuple(
            BM25Document(**item)
            for item in raw_documents
        )

        self._validate_documents(
            manifest,
            documents,
        )

        engine = bm25s.BM25.load(
            str(directory / "index"),
            load_corpus=False,
            mmap=False,
            allow_pickle=False,
        )

        if engine.scores["num_docs"] != manifest.document_count:
            raise SourceDataIntegrityError(
                "Index document count mismatch."
            )

        if (
            engine.method != manifest.config.method.value
            or engine.k1 != manifest.config.k1
            or engine.b != manifest.config.b
        ):
            raise SourceDataIntegrityError(
                "Stored BM25 configuration mismatch."
            )

        return BM25Index(
            manifest=manifest,
            documents=documents,
            engine=engine,
        )

    @staticmethod
    def _validate_documents(
        manifest: BM25IndexManifest,
        documents: tuple[BM25Document, ...],
    ) -> None:

        if len(documents) != manifest.document_count:
            raise SourceDataIntegrityError(
                "Document mapping count mismatch."
            )

        previous_id = 0
        definition_ids = set()

        for item in documents:
            if (
                type(item.representation_id) is not int
                or item.representation_id <= previous_id
            ):
                raise SourceDataIntegrityError(
                    "Invalid document mapping order."
                )

            if (
                type(item.definition_id) is not int
                or item.definition_id <= 0
                or item.definition_id in definition_ids
            ):
                raise SourceDataIntegrityError(
                    "Invalid definition mapping."
                )

            if (
                not isinstance(item.representation_hash, str)
                or len(item.representation_hash) != 64
                or any(
                    char not in "0123456789abcdef"
                    for char in item.representation_hash
                )
            ):
                raise SourceDataIntegrityError(
                    "Invalid representation hash."
                )

            previous_id = item.representation_id
            definition_ids.add(item.definition_id)

        corpus_fingerprint = calculate_corpus_fingerprint(
            source_import_id=manifest.source_import_id,
            representation_type=manifest.representation_type,
            representation_version=manifest.representation_version,
            normalization_version=manifest.normalization_version,
            quality_rule_version=manifest.quality_rule_version,
            context_version=manifest.context_version,
            documents=documents,
        )

        if corpus_fingerprint != manifest.corpus_fingerprint:
            raise SourceDataIntegrityError(
                "Corpus fingerprint mismatch."
            )

        index_fingerprint = calculate_index_fingerprint(
            corpus_fingerprint=corpus_fingerprint,
            config=manifest.config,
            library_version=manifest.library_version,
        )

        if index_fingerprint != manifest.index_fingerprint:
            raise SourceDataIntegrityError(
                "Index fingerprint mismatch."
            )


def validate_index_against_corpus(
    repository: CorporateKnowledgeRepository,
    index: BM25Index,
) -> None:
    """Verify that an index matches the current source corpus."""

    manifest = index.manifest

    representations = load_corpus(
        repository,
        source_import_id=manifest.source_import_id,
        representation_type=manifest.representation_type,
        representation_version=manifest.representation_version,
        normalization_version=manifest.normalization_version,
        quality_rule_version=manifest.quality_rule_version,
        context_version=manifest.context_version,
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

    if documents != index.documents:
        raise SourceDataIntegrityError(
            "Index document mapping differs from current corpus."
        )

    fingerprint = calculate_corpus_fingerprint(
        source_import_id=manifest.source_import_id,
        representation_type=manifest.representation_type,
        representation_version=manifest.representation_version,
        normalization_version=manifest.normalization_version,
        quality_rule_version=manifest.quality_rule_version,
        context_version=manifest.context_version,
        documents=documents,
    )

    if fingerprint != manifest.corpus_fingerprint:
        raise SourceDataIntegrityError(
            "Index is stale. Corpus fingerprint mismatch."
        )


class LexicalRetrievalService:
    """Deterministic lexical retrieval over a validated BM25 index."""

    def __init__(
        self,
        index: BM25Index,
    ):
        self._index = index

        BM25IndexStore._validate_documents(
            index.manifest,
            index.documents,
        )

        if (
            index.manifest.config.tokenizer_version
            != TOKENIZER_VERSION
        ):
            raise SourceDataIntegrityError(
                "Unsupported tokenizer version."
            )

        if (
            index.manifest.library_version
            != version("bm25s")
        ):
            raise SourceDataIntegrityError(
                "BM25 library version mismatch."
            )

        if (
            index.engine.scores["num_docs"]
            != index.manifest.document_count
        ):
            raise SourceDataIntegrityError(
                "Index document count mismatch."
            )

    @property
    def manifest(self) -> BM25IndexManifest:
        return self._index.manifest

    @classmethod
    def from_store(
        cls,
        factory: SourceUnitOfWorkFactory,
        store: BM25IndexStore,
        manifest: BM25IndexManifest,
    ) -> "LexicalRetrievalService":
        """Load an index and verify it against PostgreSQL."""

        index = store.load(manifest)

        service = cls(index)
        service.validate_current(factory)
        return service

    def validate_current(self, factory: SourceUnitOfWorkFactory) -> None:
        """Recheck a loaded index at an explicit corpus-use boundary."""
        with factory.snapshot() as uow:
            validate_index_against_corpus(
                uow.corporate_repository,
                self._index,
            )

    def search(
        self,
        query: SearchQuery,
    ) -> LexicalSearchResult:
        """Retrieve and rank lexical search candidates."""

        if (
            query.representation_type
            != self.manifest.representation_type
        ):
            raise ValueError(
                "Query representation type does not match index."
            )

        query_tokens = tokenize_query(query)

        if not query_tokens:
            return LexicalSearchResult(
                query=query,
                index_manifest=self.manifest,
                query_tokens=(),
                hits=(),
            )

        # Repeated query tokens should not artificially
        # increase the contribution of a search term.
        scoring_tokens = tuple(
            dict.fromkeys(query_tokens)
        )

        scores = self._index.engine.get_scores(
            list(scoring_tokens)
        )

        if len(scores) != len(self._index.documents):
            raise SourceDataIntegrityError(
                "BM25 score count mismatch."
            )

        candidates = []

        for document, raw_score in zip(
            self._index.documents,
            scores,
            strict=True,
        ):
            score = float(raw_score)

            if not math.isfinite(score):
                raise SourceDataIntegrityError(
                    "Non-finite BM25 score."
                )

            if score < 0:
                raise SourceDataIntegrityError(
                    "Unexpected negative Lucene BM25 score."
                )

            if score == 0:
                continue

            candidates.append(
                (document, score)
            )

        candidates.sort(
            key=lambda item: (
                -item[1],
                item[0].representation_id,
            )
        )

        selected = candidates[:query.top_k]

        hits = tuple(
            LexicalSearchHit(
                representation_id=document.representation_id,
                definition_id=document.definition_id,
                representation_type=query.representation_type,
                rank=rank,
                score=score,
            )
            for rank, (document, score) in enumerate(
                selected,
                start=1,
            )
        )

        return LexicalSearchResult(
            query=query,
            index_manifest=self.manifest,
            query_tokens=query_tokens,
            hits=hits,
        )
