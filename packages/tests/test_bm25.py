"""Unit tests for lexical retrieval."""

import json
import math
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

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
from packages.rag.bm25 import (
    BM25IndexBuilder,
    BM25IndexStore,
    LexicalRetrievalService,
    calculate_index_fingerprint,
    collect_checksums,
    load_corpus,
    validate_index_against_corpus,
)
from packages.rag.representations import (
    calculate_representation_hash,
)
from packages.rag.tokenizer import (
    build_query_text,
    normalize_lexical_text,
    prepare_query_context_terms,
    tokenize,
    tokenize_query,
    tokenize_representation,
)

A = SearchRepresentationType.DEFINITION_ONLY
B = SearchRepresentationType.NAME_DEFINITION
C = SearchRepresentationType.CONTEXTUAL


def make_representation(
    representation_id: int,
    text: str,
    *,
    kind: SearchRepresentationType = B,
    definition_id: int | None = None,
) -> SearchRepresentation:

    return SearchRepresentation(
        id=representation_id,
        definition_id=(
            representation_id
            if definition_id is None
            else definition_id
        ),
        representation_type=kind,
        representation_version="1",
        search_text=text,
        representation_hash=calculate_representation_hash(
            representation_type=kind,
            representation_version="1",
            search_text=text,
        ),
    )


def make_query(**updates) -> SearchQuery:
    data = {
        "element_name": "Sensör",
        "technical_description": "Sıcaklığı ölçen sensör.",
        "representation_type": B,
        "top_k": 20,
    }

    data.update(updates)

    return SearchQuery(**data)


def replace_model(model, **updates):
    data = model.model_dump()
    data.update(updates)

    return type(model).model_validate(data)


class FakeCorporateRepository:
    """In-memory repository for isolated BM25 tests."""

    def __init__(self, rows):
        self.rows = tuple(
            sorted(rows, key=lambda row: row.id)
        )

    def _filtered(self, filters):
        return tuple(
            row
            for row in self.rows
            if (
                row.representation_type
                == filters["representation_type"]
                and row.representation_version
                == filters["representation_version"]
            )
        )

    def count_search_representations(
        self,
        source_import_id,
        **filters,
    ):
        return len(self._filtered(filters))

    def list_search_representations(
        self,
        source_import_id,
        *,
        after_id=0,
        limit=1000,
        **filters,
    ):
        return tuple(
            row
            for row in self._filtered(filters)
            if row.id > after_id
        )[:limit]


@pytest.fixture
def representations():
    return (
        make_representation(
            10,
            "Unsur: Sensör\nTanım: Sıcaklık ölçen sensör.",
        ),
        make_representation(
            20,
            "Unsur: Sensör\nTanım: Sıcaklık ölçen sensör.",
        ),
        make_representation(
            30,
            "Unsur: Vida\nTanım: Parçaları bağlayan vida.",
        ),
        make_representation(
            40,
            "Unsur: İşlemci\nTanım: Sensör verisini işler.",
        ),
    )


@pytest.fixture
def repository(representations):
    return FakeCorporateRepository(representations)


@pytest.fixture
def index(repository):
    return BM25IndexBuilder().build(
        repository,
        source_import_id=1,
        representation_type=B,
    )


@pytest.fixture
def service(index):
    return LexicalRetrievalService(index)


@pytest.mark.parametrize(
    "updates",
    [
        {"technical_description": ""},
        {"technical_description": "   "},
        {"technical_description": "Sensör\x00"},
        {"element_name": None},
        {"element_name": " "},
        {"patent_title": " "},
        {"context_terms": (" ",)},
        {"top_k": 0},
        {"top_k": 101},
    ],
)
def test_invalid_query(updates):
    with pytest.raises(ValidationError):
        make_query(**updates)


def test_definition_only_query_without_name():
    query = SearchQuery(
        technical_description="Sıcaklık ölçümü.",
        representation_type=A,
    )

    assert query.element_name is None


@pytest.mark.parametrize(
    "updates",
    [
        {"k1": 0.0},
        {"k1": -1.0},
        {"k1": float("inf")},
        {"b": -0.1},
        {"b": 1.1},
        {"b": float("nan")},
        {"tokenizer_version": "2"},
        {"index_version": "2"},
    ],
)
def test_invalid_bm25_config(updates):
    with pytest.raises(ValidationError):
        BM25Config(**updates)


@pytest.mark.parametrize(
    "score",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_hit_score(score):
    with pytest.raises(ValidationError):
        LexicalSearchHit(
            representation_id=1,
            definition_id=1,
            representation_type=B,
            rank=1,
            score=score,
        )


def test_manifest_serialization(index):
    restored = BM25IndexManifest.model_validate_json(
        index.manifest.model_dump_json()
    )

    assert restored == index.manifest


def test_result_serialization(service):
    result = service.search(make_query())

    restored = LexicalSearchResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_query_is_immutable():
    query = make_query()

    with pytest.raises(ValidationError):
        query.top_k = 10


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("SICAKLIK", ("sıcaklık",)),
        ("İŞLEMCİ", ("işlemci",)),
        ("ISI", ("ısı",)),
        ("IŞIK", ("ışık",)),
        ("GÖVDE", ("gövde",)),
        ("CAN-BUS", ("can-bus",)),
        ("3D model", ("3d", "model")),
        ("5G", ("5g",)),
        ("12.5 mm", ("12.5", "mm")),
        ("12,5 mm", ("12,5", "mm")),
        ("ISO 9001", ("ıso", "9001")),
        ("C++", ("c++",)),
        ("C#", ("c#",)),
        ("Sensör (10)", ("sensör", "10")),
        ("Giriş/çıkış", ("giriş", "çıkış")),
        ("sensör,10", ("sensör", "10")),
        ("en az bir", ("en", "az", "bir")),
        ("sensör sensör", ("sensör", "sensör")),
        ("motor_kontrol", ("motor", "kontrol")),
        ("", ()),
        ("   ", ()),
        ("!?.", ()),
    ],
)
def test_tokenization(text, expected):
    assert tokenize(text) == expected


def test_unicode_equivalence():
    assert tokenize("go\u0308vde") == tokenize("gövde")


def test_normalization_idempotency():
    text = normalize_lexical_text(
        "İŞLEMCİ VE SICAKLIK"
    )

    assert normalize_lexical_text(text) == text


def test_structural_labels_removed():
    text = (
        "Unsur: Sensör\n"
        "Tanım: Ölçüm yapan unsur."
    )

    assert tokenize_representation(text, B) == (
        "sensör",
        "ölçüm",
        "yapan",
        "unsur",
    )


def test_definition_only_labels_preserved():
    assert tokenize_representation(
        "Tanım: Sensör.",
        A,
    ) == ("tanım", "sensör")


def test_contextual_labels_removed():
    text = (
        "Unsur: Sensör\n"
        "Tanım: Ölçüm yapar.\n"
        "Patent başlığı: Ölçüm sistemi\n"
        "Bağlam unsurları: Gövde"
    )

    assert tokenize_representation(text, C) == (
        "sensör",
        "ölçüm",
        "yapar",
        "ölçüm",
        "sistemi",
        "gövde",
    )


def test_context_terms_are_deduplicated():
    query = make_query(
        representation_type=C,
        context_terms=(
            "Gövde",
            "gövde",
            "Sensör",
            "sensör",
            "İşlemci",
        ),
    )

    assert prepare_query_context_terms(query) == (
        "Gövde",
        "İşlemci",
    )


def test_context_order_independent():
    terms = (
        "Gövde",
        "İşlemci",
        "Kontrol ünitesi",
    )

    first = make_query(
        representation_type=C,
        context_terms=terms,
    )

    second = make_query(
        representation_type=C,
        context_terms=tuple(reversed(terms)),
    )

    assert build_query_text(first) == build_query_text(second)


@pytest.mark.parametrize("kind", [A, B, C])
def test_query_document_tokenization_consistency(kind):
    query = make_query(
        representation_type=kind,
        patent_title="Ölçüm sistemi",
        context_terms=("Gövde",),
    )

    assert tokenize_query(query) == tokenize_representation(
        build_query_text(query),
        kind,
    )


def test_context_does_not_affect_b_query():
    first = make_query()

    second = make_query(
        patent_title="Başka sistem",
        context_terms=("Gövde", "İşlemci"),
    )

    assert tokenize_query(first) == tokenize_query(second)


def test_corpus_loading(repository, representations):
    assert load_corpus(
        repository,
        1,
        B,
    ) == representations


def test_empty_corpus_rejected():
    repository = FakeCorporateRepository(())

    with pytest.raises(SourceDataIntegrityError):
        load_corpus(repository, 1, B)


def test_duplicate_definition_rejected():
    rows = (
        make_representation(
            1,
            "Unsur: Sensör\nTanım: Ölçüm yapar.",
            definition_id=10,
        ),
        make_representation(
            2,
            "Unsur: Vida\nTanım: Bağlantı sağlar.",
            definition_id=10,
        ),
    )

    with pytest.raises(SourceDataIntegrityError):
        load_corpus(
            FakeCorporateRepository(rows),
            1,
            B,
        )


def test_invalid_representation_hash_rejected(
    representations,
):
    modified = replace_model(
        representations[0],
        representation_hash="a" * 64,
    )

    repository = FakeCorporateRepository(
        (modified, *representations[1:])
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="hash mismatch",
    ):
        load_corpus(repository, 1, B)


def test_pagination(monkeypatch, repository):
    monkeypatch.setattr(
        "packages.rag.bm25.PAGE_SIZE",
        2,
    )

    rows = load_corpus(repository, 1, B)

    assert [row.id for row in rows] == [
        10, 20, 30, 40
    ]


def test_count_mismatch_rejected(
    monkeypatch,
    repository,
):
    monkeypatch.setattr(
        repository,
        "count_search_representations",
        lambda *args, **kwargs: 5,
    )

    with pytest.raises(SourceDataIntegrityError):
        load_corpus(repository, 1, B)


def test_invalid_cursor_rejected(
    monkeypatch,
    repository,
    representations,
):
    monkeypatch.setattr(
        repository,
        "list_search_representations",
        lambda *args, **kwargs: representations[:1],
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="pagination",
    ):
        load_corpus(repository, 1, B)


def test_index_fingerprint_deterministic(
    repository,
    index,
):
    rebuilt = BM25IndexBuilder().build(
        repository,
        1,
        B,
    )

    assert rebuilt.manifest == index.manifest
    assert rebuilt.documents == index.documents


def test_input_order_does_not_change_index(
    representations,
    index,
):
    repository = FakeCorporateRepository(
        reversed(representations)
    )

    rebuilt = BM25IndexBuilder().build(
        repository,
        1,
        B,
    )

    assert rebuilt.manifest == index.manifest


def test_config_changes_only_index_fingerprint(
    repository,
    index,
):
    rebuilt = BM25IndexBuilder().build(
        repository,
        1,
        B,
        config=BM25Config(k1=2.0),
    )

    assert (
        rebuilt.manifest.corpus_fingerprint
        == index.manifest.corpus_fingerprint
    )

    assert (
        rebuilt.manifest.index_fingerprint
        != index.manifest.index_fingerprint
    )


def test_library_version_changes_fingerprint(index):
    manifest = index.manifest

    changed = calculate_index_fingerprint(
        corpus_fingerprint=manifest.corpus_fingerprint,
        config=manifest.config,
        library_version="different-version",
    )

    assert changed != manifest.index_fingerprint


def test_content_changes_fingerprints(
    representations,
    index,
):
    modified = make_representation(
        10,
        "Unsur: Sensör\nTanım: Basınç ölçen sensör.",
    )

    repository = FakeCorporateRepository(
        (modified, *representations[1:])
    )

    rebuilt = BM25IndexBuilder().build(
        repository,
        1,
        B,
    )

    assert (
        rebuilt.manifest.corpus_fingerprint
        != index.manifest.corpus_fingerprint
    )

    assert (
        rebuilt.manifest.index_fingerprint
        != index.manifest.index_fingerprint
    )


def test_bm25_score_matches_lucene_formula(
    index,
    representations,
):
    corpus = [
        tokenize_representation(
            row.search_text,
            B,
        )
        for row in representations
    ]

    term = "sensör"

    n = len(corpus)

    df = sum(
        term in tokens
        for tokens in corpus
    )

    avgdl = sum(map(len, corpus)) / n

    idf = math.log(
        1 + (n - df + 0.5) / (df + 0.5)
    )

    config = index.manifest.config

    expected = []

    for tokens in corpus:
        frequency = tokens.count(term)

        denominator = frequency + config.k1 * (
            1 - config.b
            + config.b * len(tokens) / avgdl
        )

        score = idf * frequency / denominator

        expected.append(score)

    actual = index.engine.get_scores([term])

    assert list(actual) == pytest.approx(
        expected,
        rel=1e-6,
        abs=1e-7,
    )


def test_index_document_mapping(index):
    assert index.manifest.document_count == 4

    assert [
        document.representation_id
        for document in index.documents
    ] == [10, 20, 30, 40]


def test_empty_token_document_rejected():
    row = make_representation(
        1,
        "!!!",
        kind=A,
    )

    with pytest.raises(SourceDataIntegrityError):
        BM25IndexBuilder().build(
            FakeCorporateRepository((row,)),
            1,
            A,
        )


def test_index_save_load(tmp_path, index):
    store = BM25IndexStore(tmp_path)

    path = store.save(index)

    assert path.is_dir()

    restored = store.load(index.manifest)

    assert restored.manifest == index.manifest
    assert restored.documents == index.documents

    tokens = ["sensör", "sıcaklık"]

    assert (
        restored.engine.get_scores(tokens)
        == index.engine.get_scores(tokens)
    ).all()


def test_repeated_save_is_idempotent(tmp_path, index):
    store = BM25IndexStore(tmp_path)

    first = store.save(index)

    before = collect_checksums(first)

    second = store.save(index)

    assert first == second
    assert collect_checksums(second) == before


def test_different_config_has_separate_path(
    tmp_path,
    repository,
    index,
):
    store = BM25IndexStore(tmp_path)

    alternative = BM25IndexBuilder().build(
        repository,
        1,
        B,
        config=BM25Config(k1=2.0),
    )

    assert store.save(index) != store.save(alternative)


@pytest.mark.parametrize(
    "filename",
    [
        "manifest.json",
        "document_ids.json",
    ],
)
def test_modified_metadata_rejected(
    tmp_path,
    index,
    filename,
):
    store = BM25IndexStore(tmp_path)
    path = store.save(index)

    with (path / filename).open("ab") as stream:
        stream.write(b" ")

    with pytest.raises(
        SourceDataIntegrityError,
        match="checksum",
    ):
        store.load(index.manifest)


def test_modified_binary_rejected(tmp_path, index):
    store = BM25IndexStore(tmp_path)
    path = store.save(index)

    binary = next(
        (path / "index").rglob("*.npy")
    )

    with binary.open("ab") as stream:
        stream.write(b"corruption")

    with pytest.raises(
        SourceDataIntegrityError,
        match="checksum",
    ):
        store.load(index.manifest)


def test_missing_file_rejected(tmp_path, index):
    store = BM25IndexStore(tmp_path)
    path = store.save(index)

    (path / "document_ids.json").unlink()

    with pytest.raises(SourceDataIntegrityError):
        store.load(index.manifest)


def test_unexpected_file_rejected(tmp_path, index):
    store = BM25IndexStore(tmp_path)
    path = store.save(index)

    (path / "unexpected.txt").write_text(
        "unexpected",
        encoding="utf-8",
    )

    with pytest.raises(SourceDataIntegrityError):
        store.load(index.manifest)


def test_mapping_fingerprint_mismatch(
    tmp_path,
    index,
):
    store = BM25IndexStore(tmp_path)
    path = store.save(index)

    mapping_path = path / "document_ids.json"

    mapping = json.loads(
        mapping_path.read_text(encoding="utf-8")
    )

    mapping[0]["representation_hash"] = "a" * 64

    mapping_path.write_text(
        json.dumps(mapping),
        encoding="utf-8",
    )

    (path / "checksums.json").write_text(
        json.dumps(collect_checksums(path)),
        encoding="utf-8",
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="fingerprint",
    ):
        store.load(index.manifest)


def test_failed_save_cleans_temporary_directory(
    tmp_path,
    index,
    monkeypatch,
):
    store = BM25IndexStore(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("Simulated save failure")

    monkeypatch.setattr(
        index.engine,
        "save",
        fail,
    )

    with pytest.raises(RuntimeError):
        store.save(index)

    assert not store.get_path(index.manifest).exists()

    assert not list(
        tmp_path.rglob(".building-*")
    )


def test_retrieval_returns_positive_scores(service):
    result = service.search(make_query())

    assert result.has_hits

    assert all(
        hit.score > 0
        for hit in result.hits
    )


def test_equal_scores_have_deterministic_order(service):
    result = service.search(make_query())

    first, second = result.hits[:2]

    assert first.representation_id == 10
    assert second.representation_id == 20
    assert first.score == second.score


def test_top_k_tie_boundary(service):
    result = service.search(
        make_query(top_k=1)
    )

    assert result.hit_count == 1
    assert result.hits[0].representation_id == 10


@pytest.mark.parametrize("top_k", [1, 2, 3, 20, 100])
def test_top_k_consistency(service, top_k):
    full = service.search(
        make_query(top_k=100)
    )

    limited = service.search(
        make_query(top_k=top_k)
    )

    assert limited.hits == full.hits[:top_k]


def test_zero_scores_excluded(service):
    result = service.search(make_query())

    assert 30 not in {
        hit.representation_id
        for hit in result.hits
    }


def test_retrieval_deterministic(service):
    query = make_query()

    first = service.search(query)

    for _ in range(10):
        assert service.search(query) == first


def test_unknown_tokens_return_no_hits(service):
    query = make_query(
        element_name="zzqxv123",
        technical_description="zzqxv456",
    )

    assert not service.search(query).has_hits


def test_empty_tokens_return_no_hits(service):
    query = make_query(
        element_name="!!!",
        technical_description="???",
    )

    result = service.search(query)

    assert result.query_tokens == ()
    assert result.hits == ()


def test_repeated_query_tokens_do_not_change_scores(
    service,
):
    first = make_query(
        technical_description="sensör",
    )

    second = make_query(
        technical_description="sensör sensör sensör",
    )

    assert (
        service.search(first).hits
        == service.search(second).hits
    )


def test_representation_type_mismatch(service):
    query = make_query(
        representation_type=A,
    )

    with pytest.raises(ValueError):
        service.search(query)


def test_unique_definition_results(service):
    result = service.search(make_query())

    ids = [
        hit.definition_id
        for hit in result.hits
    ]

    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 0, 0, 0],
        [float("inf"), 0, 0, 0],
        [-1.0, 0, 0, 0],
        [1.0, 2.0],
    ],
)
def test_invalid_engine_scores_rejected(
    monkeypatch,
    index,
    service,
    scores,
):
    monkeypatch.setattr(
        index.engine,
        "get_scores",
        lambda tokens: scores,
    )

    with pytest.raises(SourceDataIntegrityError):
        service.search(make_query())


def test_current_corpus_accepted(repository, index):
    validate_index_against_corpus(
        repository,
        index,
    )


def test_added_document_invalidates_index(
    representations,
    index,
):
    added = make_representation(
        50,
        "Unsur: Gövde\nTanım: Taşıyıcı yapı.",
    )

    repository = FakeCorporateRepository(
        (*representations, added)
    )

    with pytest.raises(SourceDataIntegrityError):
        validate_index_against_corpus(
            repository,
            index,
        )


def test_removed_document_invalidates_index(
    representations,
    index,
):
    repository = FakeCorporateRepository(
        representations[:-1]
    )

    with pytest.raises(SourceDataIntegrityError):
        validate_index_against_corpus(
            repository,
            index,
        )


def test_same_count_modified_corpus_rejected(
    representations,
    index,
):
    modified = make_representation(
        10,
        "Unsur: Sensör\nTanım: Basınç ölçer.",
    )

    repository = FakeCorporateRepository(
        (modified, *representations[1:])
    )

    with pytest.raises(SourceDataIntegrityError):
        validate_index_against_corpus(
            repository,
            index,
        )


def test_concurrent_publication_reuses_verified_index(tmp_path, index, monkeypatch):
    store = BM25IndexStore(tmp_path)
    rename = Path.rename

    def competing_rename(source, target):
        # Simulate a competing publisher winning immediately before rename.
        shutil.copytree(source, target)
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", competing_rename)
    assert store.save(index) == store.get_path(index.manifest)
    assert store.load(index.manifest).documents == index.documents
    assert not list(tmp_path.rglob(".building-*"))
