"""Unit tests for corporate search representations."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
    SearchRepresentation,
)
from packages.domain.enums import (
    ContextTermSourceKind,
    SearchRepresentationType,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.normalization import normalize_search_key
from packages.rag.representations import (
    SearchCorpusBuildResult,
    SearchRepresentationBuilder,
    SearchRepresentationPersistenceResult,
    calculate_representation_hash,
    prepare_context_terms,
)


def make_context(**updates):
    data = {
        "id": 1,
        "source_import_id": 1,
        "source_file_name": "P0001.xlsx",
        "patent_title": "Bir ölçüm sistemi",
        "patent_title_key": "bir ölçüm sistemi",
        "context_hash": "a" * 64,
    }

    data.update(updates)

    return CorporatePatentContext(**data)


def make_definition(definition_id=1, **updates):
    data = {
        "id": definition_id,
        "context_id": 1,
        "source_row_id": definition_id + 100,
        "normalized_source_row_id": definition_id + 200,
        "reference": "10",
        "element_name": "Sensör",
        "definition": "Sıcaklığı ölçen sensör.",
        "position_text": "Gövde",
        "content_hash": "b" * 64,
    }

    data.update(updates)

    data.setdefault(
        "element_name_key",
        normalize_search_key(data["element_name"]),
    )

    return CorporateDefinition(**data)


def make_term(term_id=1, **updates):
    data = {
        "id": term_id,
        "context_id": 1,
        "term": "Gövde",
        "source_kind": ContextTermSourceKind.CONTEXT_LIST,
        "source_row_ids": (101,),
    }

    data.update(updates)

    data.setdefault(
        "term_key",
        normalize_search_key(data["term"]),
    )

    return CorporateContextTerm(**data)


def build(
    definitions=None,
    terms=None,
    context=None,
):
    return SearchRepresentationBuilder().build(
        context=(
            make_context()
            if context is None
            else context
        ),
        definitions=(
            (make_definition(),)
            if definitions is None
            else definitions
        ),
        terms=(
            (make_term(),)
            if terms is None
            else terms
        ),
    )


def make_representation(**updates):
    data = build().representations[0].model_dump()

    data.update(updates)

    return SearchRepresentation.model_validate(data)


def test_representation_identity():
    representation = make_representation()

    assert representation.identity == (
        1,
        SearchRepresentationType.DEFINITION_ONLY,
        "1",
    )


def test_representation_character_count():
    representation = make_representation()

    assert representation.character_count == len(
        representation.search_text
    )


def test_representation_contextual_property():
    representations = build().representations

    assert not representations[0].is_contextual
    assert not representations[1].is_contextual
    assert representations[2].is_contextual


@pytest.mark.parametrize(
    "updates",
    [
        {"id": 0},
        {"definition_id": 0},
        {"definition_id": -1},
        {"representation_type": "D"},
        {"representation_version": ""},
        {"representation_version": " "},
        {"representation_version": " 1 "},
        {"search_text": ""},
        {"search_text": "   "},
        {"search_text": " Sensör"},
        {"search_text": "Sensör\n"},
        {"search_text": "Unsur\r\nTanım"},
        {"search_text": "Sensör\x00"},
        {"representation_hash": "invalid"},
        {"representation_hash": "A" * 64},
        {"representation_hash": "a" * 63},
    ],
)
def test_invalid_representation_rejected(updates):
    with pytest.raises(ValidationError):
        make_representation(**updates)


def test_representation_model_is_immutable():
    representation = make_representation()

    with pytest.raises(ValidationError):
        representation.search_text = "Değiştirilmiş metin"


def make_hash(**updates):
    data = {
        "representation_type": (
            SearchRepresentationType.NAME_DEFINITION
        ),
        "representation_version": "1",
        "search_text": "Unsur: Sensör\nTanım: Ölçüm yapar.",
    }

    data.update(updates)

    return calculate_representation_hash(**data)


def test_hash_is_deterministic():
    assert make_hash() == make_hash()


def test_hash_format():
    result = make_hash()

    assert len(result) == 64
    assert all(
        character in "0123456789abcdef"
        for character in result
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"search_text": "Farklı teknik tanım"},
        {"representation_version": "2"},
        {
            "representation_type": (
                SearchRepresentationType.CONTEXTUAL
            ),
        },
    ],
)
def test_hash_changes_when_content_changes(updates):
    assert make_hash() != make_hash(**updates)


def test_hash_is_independent_of_definition_id():
    first = build().representations

    second = build(
        definitions=(make_definition(2),),
        terms=(),
    ).representations

    assert first[0].identity != second[0].identity
    assert first[0].representation_hash == (
        second[0].representation_hash
    )

    assert first[1].representation_hash == (
        second[1].representation_hash
    )


def test_representation_hash_matches_generated_text():
    for item in build().representations:
        expected = calculate_representation_hash(
            representation_type=item.representation_type,
            representation_version=item.representation_version,
            search_text=item.search_text,
        )

        assert item.representation_hash == expected


def test_context_terms_are_sorted():
    terms = (
        make_term(1, term="Sensör"),
        make_term(2, term="Pompa"),
        make_term(3, term="Gövde"),
    )

    result = prepare_context_terms(terms)

    assert result == (
        ("gövde", "Gövde"),
        ("pompa", "Pompa"),
        ("sensör", "Sensör"),
    )


def test_context_terms_merge_source_kinds():
    terms = (
        make_term(
            1,
            term="Sensör",
            source_kind=ContextTermSourceKind.ELEMENT_NAME,
        ),
        make_term(
            2,
            term="sensör",
            source_kind=ContextTermSourceKind.CONTEXT_LIST,
        ),
    )

    assert prepare_context_terms(terms) == (
        ("sensör", "Sensör"),
    )


def test_context_terms_are_order_independent():
    terms = (
        make_term(1, term="Gövde"),
        make_term(2, term="Pompa"),
        make_term(3, term="Sensör"),
    )

    assert prepare_context_terms(terms) == (
        prepare_context_terms(reversed(terms))
    )


def test_empty_context_terms():
    assert prepare_context_terms(()) == ()


def test_context_term_key_mismatch():
    term = make_term(term_key="yanlış")

    with pytest.raises(SourceDataIntegrityError):
        prepare_context_terms((term,))


def test_unnormalized_context_term_rejected():
    term = make_term(term="  Gövde  ")

    with pytest.raises(SourceDataIntegrityError):
        prepare_context_terms((term,))


def test_builder_produces_three_representations():
    result = build()

    assert result.representation_count == 3

    assert result.counts_by_type == {
        "A": 1,
        "B": 1,
        "C": 1,
    }


def test_definition_only_representation():
    representation = build().representations[0]

    assert representation.search_text == (
        "Sıcaklığı ölçen sensör."
    )


def test_name_definition_representation():
    representation = build().representations[1]

    assert representation.search_text == (
        "Unsur: Sensör\n"
        "Tanım: Sıcaklığı ölçen sensör."
    )


def test_contextual_representation():
    representation = build().representations[2]

    assert representation.search_text == (
        "Unsur: Sensör\n"
        "Tanım: Sıcaklığı ölçen sensör.\n"
        "Patent başlığı: Bir ölçüm sistemi\n"
        "Bağlam unsurları: Gövde"
    )


def test_contextual_representation_excludes_own_name():
    result = build(
        terms=(
            make_term(1, term="Sensör"),
            make_term(2, term="Gövde"),
        ),
    )

    text = result.representations[2].search_text

    assert text.endswith("Bağlam unsurları: Gövde")


def test_contextual_representation_without_title():
    context = make_context(
        patent_title=None,
        patent_title_key=None,
    )

    result = build(context=context)

    assert "Patent başlığı:" not in (
        result.representations[2].search_text
    )


def test_contextual_representation_without_terms():
    result = build(terms=())

    assert "Bağlam unsurları:" not in (
        result.representations[2].search_text
    )


def test_contextual_without_title_or_terms():
    result = build(
        context=make_context(
            patent_title=None,
            patent_title_key=None,
        ),
        terms=(),
    )

    assert result.representations[1].search_text == (
        result.representations[2].search_text
    )

    assert result.representations[1].representation_hash != (
        result.representations[2].representation_hash
    )


def test_builder_does_not_include_source_metadata():
    result = build()

    for item in result.representations:
        assert "P0001.xlsx" not in item.search_text
        assert "Referans:" not in item.search_text
        assert "Konum:" not in item.search_text


def test_exact_duplicate_is_skipped():
    original = make_definition(1)

    duplicate = make_definition(
        2,
        duplicate_of_source_row_id=101,
    )

    result = build(
        definitions=(original, duplicate),
    )

    assert result.input_definition_count == 2
    assert result.skipped_duplicate_count == 1
    assert result.indexed_definition_count == 1
    assert result.representation_count == 3

    assert all(
        item.definition_id == 1
        for item in result.representations
    )


def test_same_name_different_definition_is_preserved():
    first = make_definition(1)

    second = make_definition(
        2,
        definition="Basıncı ölçen sensör.",
        content_hash="c" * 64,
    )

    result = build(definitions=(first, second))

    assert result.representation_count == 6
    assert result.skipped_duplicate_count == 0


def test_same_text_without_duplicate_link_is_preserved():
    result = build(
        definitions=(
            make_definition(1),
            make_definition(2),
        ),
    )

    assert result.representation_count == 6

    assert len({
        item.identity
        for item in result.representations
    }) == 6

    assert result.unique_hash_count == 3


def test_duplicate_without_original_rejected():
    duplicate = make_definition(
        2,
        duplicate_of_source_row_id=101,
    )

    with pytest.raises(SourceDataIntegrityError):
        build(
            definitions=(duplicate,),
            terms=(),
        )


def test_duplicate_chain_rejected():
    definitions = (
        make_definition(1),
        make_definition(
            2,
            duplicate_of_source_row_id=101,
        ),
        make_definition(
            3,
            duplicate_of_source_row_id=102,
        ),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(definitions=definitions)


def test_duplicate_with_different_hash_rejected():
    definitions = (
        make_definition(1),
        make_definition(
            2,
            duplicate_of_source_row_id=101,
            content_hash="c" * 64,
        ),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(definitions=definitions)


def test_duplicate_with_different_definition_rejected():
    definitions = (
        make_definition(1),
        make_definition(
            2,
            duplicate_of_source_row_id=101,
            definition="Basıncı ölçen sensör.",
        ),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(definitions=definitions)


def test_builder_is_deterministic():
    definitions = (
        make_definition(1),
        make_definition(2),
    )

    terms = (
        make_term(1, term="Gövde"),
        make_term(2, term="Pompa"),
    )

    first = build(
        definitions=definitions,
        terms=terms,
    )

    second = build(
        definitions=reversed(definitions),
        terms=reversed(terms),
    )

    assert first == second


def test_context_change_affects_only_contextual_hash():
    first = build(
        terms=(make_term(term="Gövde"),),
    ).representations

    second = build(
        terms=(make_term(term="Pompa"),),
    ).representations

    assert first[0] == second[0]
    assert first[1] == second[1]

    assert first[2].representation_hash != (
        second[2].representation_hash
    )


def test_definition_change_affects_all_hashes():
    first = build().representations

    second = build(
        definitions=(
            make_definition(
                definition="Basıncı ölçen sensör.",
            ),
        ),
    ).representations

    for original, changed in zip(
        first,
        second,
        strict=True,
    ):
        assert original.representation_hash != (
            changed.representation_hash
        )


def test_title_change_affects_only_contextual_representation():
    first = build().representations

    second = build(
        context=make_context(
            patent_title="Bir kontrol sistemi",
            patent_title_key="bir kontrol sistemi",
        ),
    ).representations

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] != second[2]


def test_builder_does_not_modify_inputs():
    definition = make_definition()
    context = make_context()
    term = make_term()

    before = (
        definition.model_dump(),
        context.model_dump(),
        term.model_dump(),
    )

    build(
        definitions=(definition,),
        context=context,
        terms=(term,),
    )

    after = (
        definition.model_dump(),
        context.model_dump(),
        term.model_dump(),
    )

    assert before == after


def test_builder_does_not_truncate_context():
    terms = tuple(
        make_term(
            index,
            term=f"Teknik unsur {index:04d}",
        )
        for index in range(1, 501)
    )

    result = build(terms=terms)

    text = result.representations[2].search_text

    assert all(
        term.term in text
        for term in terms
    )


def test_unpersisted_context_rejected():
    with pytest.raises(SourceDataIntegrityError):
        build(context=make_context(id=None))


def test_empty_definitions_rejected():
    with pytest.raises(SourceDataIntegrityError):
        build(definitions=())


@pytest.mark.parametrize(
    "updates",
    [
        {"id": None},
        {"context_id": 2},
        {"normalization_version": "2"},
        {"quality_rule_version": "2"},
        {"context_version": "2"},
        {"element_name_key": "yanlış"},
        {"definition": "  Ölçüm yapar.  "},
    ],
)
def test_invalid_definition_rejected(updates):
    with pytest.raises(SourceDataIntegrityError):
        build(
            definitions=(make_definition(**updates),),
        )


def test_repeated_definition_identity_rejected():
    definition = make_definition()

    with pytest.raises(SourceDataIntegrityError):
        build(
            definitions=(definition, definition),
        )


def test_repeated_source_identity_rejected():
    definitions = (
        make_definition(1),
        make_definition(2, source_row_id=101),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(definitions=definitions)


@pytest.mark.parametrize(
    "updates",
    [
        {"id": None},
        {"context_id": 2},
        {"source_row_ids": (999,)},
    ],
)
def test_invalid_context_term_rejected(updates):
    with pytest.raises(SourceDataIntegrityError):
        build(terms=(make_term(**updates),))


def test_repeated_term_id_rejected():
    terms = (
        make_term(1, term="Gövde"),
        make_term(1, term="Pompa"),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(terms=terms)


def test_repeated_term_source_identity_rejected():
    terms = (
        make_term(1),
        make_term(2),
    )

    with pytest.raises(SourceDataIntegrityError):
        build(terms=terms)


def make_corpus():
    return SearchCorpusBuildResult(
        source_import_id=1,
        groups=(build(),),
    )


def test_corpus_statistics():
    corpus = make_corpus()

    assert corpus.context_count == 1
    assert corpus.input_definition_count == 1
    assert corpus.indexed_definition_count == 1
    assert corpus.skipped_duplicate_count == 0
    assert corpus.representation_count == 3
    assert corpus.unique_hash_count == 3

    assert corpus.counts_by_type == {
        "A": 1,
        "B": 1,
        "C": 1,
    }


def test_empty_corpus_statistics():
    corpus = replace(
        make_corpus(),
        groups=(),
    )

    assert corpus.context_count == 0
    assert corpus.representation_count == 0
    assert corpus.max_character_count == 0
    assert corpus.unique_hash_count == 0

    assert corpus.counts_by_type == {
        "A": 0,
        "B": 0,
        "C": 0,
    }


def test_corpus_max_character_count():
    corpus = make_corpus()

    assert corpus.max_character_count == max(
        item.character_count
        for item in corpus.representations
    )


def test_dry_run_persistence_result():
    result = SearchRepresentationPersistenceResult(
        build=make_corpus(),
    )

    assert not result.persisted
    assert result.inserted_count == 0
    assert result.existing_count is None


def test_initial_persistence_result():
    result = SearchRepresentationPersistenceResult(
        build=make_corpus(),
        inserted_count=3,
        persisted=True,
    )

    assert result.existing_count == 0


def test_idempotent_persistence_result():
    result = SearchRepresentationPersistenceResult(
        build=make_corpus(),
        inserted_count=0,
        persisted=True,
    )

    assert result.existing_count == 3


@pytest.mark.parametrize(
    ("inserted_count", "persisted"),
    [
        (-1, True),
        (4, True),
        (1, False),
    ],
)
def test_invalid_persistence_result(
    inserted_count,
    persisted,
):
    with pytest.raises(ValueError):
        SearchRepresentationPersistenceResult(
            build=make_corpus(),
            inserted_count=inserted_count,
            persisted=persisted,
        )
