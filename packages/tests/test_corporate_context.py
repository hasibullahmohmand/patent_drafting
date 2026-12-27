"""Tests for deterministic corporate knowledge construction."""

import pytest
from pydantic import ValidationError

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
)
from packages.domain.enums import (
    ContextTermSourceKind,
    NormalizationExclusionReason,
    NormalizationStatus,
    SourceDatasetType,
)
from packages.ingestion.corporate_context import (
    ContextBuildIssueType,
    CorporateContextBuilder,
    CorporateKnowledgePersistenceResult,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.models import NormalizedSourceRow
from packages.ingestion.normalization import (
    calculate_normalized_content_hash,
    normalize_search_key,
)


def make_row(
    source_row_id: int = 1,
    **updates,
) -> NormalizedSourceRow:
    data = {
        "id": source_row_id + 100,
        "source_row_id": source_row_id,
        "dataset_type": SourceDatasetType.PRIMARY,
        "reference": "10",
        "element_name": "Sensör",
        "definition": "Sıcaklığı ölçen sensör.",
        "patent_title": "Bir ölçüm sistemi",
        "source_file_name": "P0001.xlsx",
        "position_text": "Gövde",
        "context_elements_text": "sensör, gövde",
        "status": NormalizationStatus.ELIGIBLE,
    }

    data.update(updates)

    data.setdefault(
        "element_name_key",
        normalize_search_key(data["element_name"]),
    )

    data.setdefault(
        "patent_title_key",
        normalize_search_key(data["patent_title"]),
    )

    if data["status"] == NormalizationStatus.EXCLUDED:
        data.setdefault("content_hash", None)
    else:
        data.setdefault(
            "content_hash",
            calculate_normalized_content_hash(
                element_name=data["element_name"],
                definition=data["definition"],
                reference=data["reference"],
                patent_title=data["patent_title"],
                source_file_name=data["source_file_name"],
            ),
        )

    return NormalizedSourceRow(**data)


def build(*rows):
    return CorporateContextBuilder().build(
        source_import_id=1,
        dataset_type=SourceDatasetType.PRIMARY,
        rows=rows,
    )


def test_build_single_context():
    result = build(make_row())

    assert result.context_count == 1
    assert result.definition_count == 1
    assert result.issue_count == 0
    assert result.input_row_count == 1


def test_group_rows_from_same_file():
    result = build(
        make_row(1),
        make_row(2, element_name="Gövde"),
    )

    assert result.context_count == 1
    assert result.definition_count == 2


def test_same_title_different_files():
    result = build(
        make_row(1),
        make_row(2, source_file_name="P0002.xlsx"),
    )

    assert result.context_count == 2


def test_same_name_different_definitions():
    result = build(
        make_row(1),
        make_row(2, definition="Basıncı ölçen sensör."),
    )

    definitions = result.groups[0].build_definitions(1)

    assert len(definitions) == 2
    assert definitions[0].definition != definitions[1].definition


def test_preserve_duplicate_definition():
    result = build(
        make_row(1),
        make_row(2, duplicate_of_source_row_id=1),
    )

    assert result.definition_count == 2
    assert result.duplicate_count == 1

    definitions = result.groups[0].build_definitions(1)

    assert not definitions[0].is_duplicate
    assert definitions[1].is_duplicate
    assert definitions[1].duplicate_of_source_row_id == 1


def test_missing_source_file():
    result = build(
        make_row(source_file_name=None),
    )

    assert result.context_count == 0
    assert result.unresolved_row_count == 1
    assert result.issue_count == 1

    assert result.issues[0].issue_type == (
        ContextBuildIssueType.MISSING_SOURCE_FILE_NAME
    )


def test_conflicting_titles_quarantine_group():
    result = build(
        make_row(1),
        make_row(2, patent_title="Başka bir sistem"),
    )

    assert result.context_count == 0
    assert result.definition_count == 0
    assert result.unresolved_row_count == 2

    assert result.issues[0].issue_type == (
        ContextBuildIssueType.CONFLICTING_PATENT_TITLES
    )


def test_missing_title_is_allowed():
    result = build(make_row(patent_title=None))

    assert result.context_count == 1
    assert result.groups[0].context.patent_title is None


def test_known_title_is_preferred():
    result = build(
        make_row(1, patent_title=None),
        make_row(2),
    )

    assert result.context_count == 1
    assert result.groups[0].context.patent_title == (
        "Bir ölçüm sistemi"
    )


def test_equivalent_title_keys():
    result = build(
        make_row(1, patent_title="Bir ölçüm sistemi"),
        make_row(2, patent_title="BİR ÖLÇÜM SİSTEMİ"),
    )

    assert result.context_count == 1
    assert result.issue_count == 0


def test_excluded_rows_are_skipped():
    result = build(
        make_row(1),
        make_row(
            2,
            definition=None,
            status=NormalizationStatus.EXCLUDED,
            exclusion_reasons=(
                NormalizationExclusionReason.MISSING_DEFINITION,
            ),
        ),
    )

    assert result.input_row_count == 2
    assert result.definition_count == 1
    assert result.skipped_row_count == 1


def test_empty_input():
    result = build()

    assert result.input_row_count == 0
    assert result.context_count == 0
    assert result.term_count == 0


def test_complete_row_accounting():
    result = build(
        make_row(1),
        make_row(2, source_file_name=None),
        make_row(
            3,
            definition=None,
            status=NormalizationStatus.EXCLUDED,
            exclusion_reasons=(
                NormalizationExclusionReason.MISSING_DEFINITION,
            ),
        ),
    )

    assert result.input_row_count == 3
    assert result.definition_count == 1
    assert result.unresolved_row_count == 1
    assert result.skipped_row_count == 1


def test_context_term_source_kinds_are_separate():
    result = build(make_row())

    terms = result.groups[0].terms

    sensor_terms = [
        term
        for term in terms
        if term.term_key == "sensör"
    ]

    assert len(sensor_terms) == 2

    assert {term.source_kind for term in sensor_terms} == {
        ContextTermSourceKind.ELEMENT_NAME,
        ContextTermSourceKind.CONTEXT_LIST,
    }


def test_merge_different_context_lists():
    result = build(
        make_row(1, context_elements_text="sensör, gövde"),
        make_row(2, context_elements_text="sensör, işlemci"),
    )

    terms = {
        term.term_key: term
        for term in result.groups[0].terms
        if term.source_kind == ContextTermSourceKind.CONTEXT_LIST
    }

    assert set(terms) == {"sensör", "gövde", "işlemci"}

    assert terms["sensör"].source_row_ids == (1, 2)
    assert terms["gövde"].source_row_ids == (1,)
    assert terms["işlemci"].source_row_ids == (2,)


def test_repeated_terms_are_deduplicated():
    result = build(
        make_row(
            context_elements_text="sensör, Sensör, sensör, ,",
        )
    )

    terms = [
        term
        for term in result.groups[0].terms
        if term.source_kind == ContextTermSourceKind.CONTEXT_LIST
    ]

    assert len(terms) == 1
    assert terms[0].source_row_ids == (1,)


def test_missing_context_list():
    result = build(
        make_row(context_elements_text=None),
    )

    assert result.term_count == 1

    assert result.groups[0].terms[0].source_kind == (
        ContextTermSourceKind.ELEMENT_NAME
    )


def test_element_name_is_not_split():
    result = build(
        make_row(
            element_name="Sensör, bağlantı ünitesi",
            context_elements_text=None,
        )
    )

    assert result.term_count == 1
    assert result.groups[0].terms[0].term == (
        "Sensör, bağlantı ünitesi"
    )


def test_deterministic_input_order():
    rows = (
        make_row(1),
        make_row(2, element_name="Gövde"),
        make_row(3, source_file_name="P0002.xlsx"),
    )

    assert build(*rows) == build(*reversed(rows))


def test_context_hash_changes_with_definition():
    first = build(make_row())
    second = build(
        make_row(definition="Basıncı ölçen sensör."),
    )

    assert first.groups[0].context.context_hash != (
        second.groups[0].context.context_hash
    )


def test_context_hash_changes_with_position():
    first = build(make_row())
    second = build(make_row(position_text="Tavan"))

    assert first.groups[0].context.context_hash != (
        second.groups[0].context.context_hash
    )


def test_context_hash_changes_with_context_terms():
    first = build(make_row())
    second = build(
        make_row(context_elements_text="sensör, işlemci"),
    )

    assert first.groups[0].context.context_hash != (
        second.groups[0].context.context_hash
    )


def test_context_hash_changes_with_import_scope():
    first = build(make_row())

    second = CorporateContextBuilder().build(
        source_import_id=2,
        dataset_type=SourceDatasetType.PRIMARY,
        rows=(make_row(),),
    )

    assert first.groups[0].context.context_hash != (
        second.groups[0].context.context_hash
    )


def test_source_rows_remain_unchanged():
    row = make_row()
    before = row.model_dump()

    build(row)

    assert row.model_dump() == before


def test_definition_preserves_source_fields():
    row = make_row()

    definition = build(row).groups[0].build_definitions(5)[0]

    assert definition.context_id == 5
    assert definition.source_row_id == row.source_row_id
    assert definition.normalized_source_row_id == row.id
    assert definition.element_name == row.element_name
    assert definition.definition == row.definition
    assert definition.reference == row.reference
    assert definition.position_text == row.position_text
    assert definition.content_hash == row.content_hash


@pytest.mark.parametrize(
    "updates",
    [
        {"id": None},
        {"normalization_version": "999"},
        {"quality_rule_version": "999"},
    ],
)
def test_reject_invalid_normalized_rows(updates):
    with pytest.raises(SourceDataIntegrityError):
        build(make_row(**updates))


def test_reject_duplicate_source_identity():
    with pytest.raises(SourceDataIntegrityError):
        build(make_row(1), make_row(1, id=999))


def test_reject_duplicate_normalized_identity():
    with pytest.raises(SourceDataIntegrityError):
        build(make_row(1), make_row(2, id=101))


def test_reject_missing_duplicate_original():
    with pytest.raises(SourceDataIntegrityError):
        build(
            make_row(2, duplicate_of_source_row_id=1),
        )


def test_reject_duplicate_chain():
    with pytest.raises(SourceDataIntegrityError):
        build(
            make_row(1),
            make_row(2, duplicate_of_source_row_id=1),
            make_row(3, duplicate_of_source_row_id=2),
        )


def test_reject_duplicate_from_different_context():
    with pytest.raises(SourceDataIntegrityError):
        build(
            make_row(1),
            make_row(
                2,
                source_file_name="P0002.xlsx",
                duplicate_of_source_row_id=1,
            ),
        )


def test_reject_duplicate_with_different_content():
    with pytest.raises(SourceDataIntegrityError):
        build(
            make_row(1),
            make_row(
                2,
                definition="Farklı bir tanım.",
                duplicate_of_source_row_id=1,
            ),
        )


def test_reject_auxiliary_dataset():
    with pytest.raises(ValueError):
        CorporateContextBuilder().build(
            source_import_id=1,
            dataset_type=SourceDatasetType.AUXILIARY,
            rows=(),
        )


def test_reject_auxiliary_row_in_primary_input():
    row = make_row(
        dataset_type=SourceDatasetType.AUXILIARY,
        status=NormalizationStatus.AUXILIARY_ONLY,
    )

    with pytest.raises(SourceDataIntegrityError):
        build(row)


def test_reject_invalid_import_id():
    with pytest.raises(ValueError):
        CorporateContextBuilder().build(
            source_import_id=0,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=(),
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"source_file_name": "   "},
        {"patent_title_key": None},
        {"context_hash": "invalid"},
        {"source_import_id": 0},
    ],
)
def test_invalid_context_model(updates):
    context = build(make_row()).groups[0].context

    data = context.model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        CorporatePatentContext.model_validate(data)


@pytest.mark.parametrize(
    "updates",
    [
        {"definition": "   "},
        {"element_name": "   "},
        {"element_name_key": "   "},
        {"duplicate_of_source_row_id": 1},
        {"context_id": 0},
        {"normalized_source_row_id": 0},
    ],
)
def test_invalid_definition_model(updates):
    definition = build(make_row()).groups[0].build_definitions(1)[0]

    data = definition.model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        CorporateDefinition.model_validate(data)


@pytest.mark.parametrize(
    "updates",
    [
        {"source_row_ids": ()},
        {"source_row_ids": (1, 1)},
        {"source_row_ids": (2, 1)},
        {"source_row_ids": (0,)},
        {"term": "   "},
        {"term_key": "   "},
    ],
)
def test_invalid_context_term_model(updates):
    term = build(make_row()).groups[0].build_terms(1)[0]

    data = term.model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        CorporateContextTerm.model_validate(data)


def test_dry_run_persistence_result():
    result = CorporateKnowledgePersistenceResult(
        build=build(make_row()),
    )

    assert not result.persisted
    assert result.existing_context_count is None
    assert result.existing_definition_count is None
    assert result.existing_term_count is None


def test_successful_persistence_result():
    result = CorporateKnowledgePersistenceResult(
        build=build(make_row()),
        inserted_context_count=1,
        inserted_definition_count=1,
        inserted_term_count=3,
        persisted=True,
    )

    assert result.existing_context_count == 0
    assert result.existing_definition_count == 0
    assert result.existing_term_count == 0


def test_existing_persistence_result():
    result = CorporateKnowledgePersistenceResult(
        build=build(make_row()),
        persisted=True,
    )

    assert result.existing_context_count == 1
    assert result.existing_definition_count == 1
    assert result.existing_term_count == 3


@pytest.mark.parametrize(
    "updates",
    [
        {"inserted_context_count": -1},
        {"inserted_context_count": 2},
        {"inserted_definition_count": 2},
        {"inserted_term_count": 4},
    ],
)
def test_invalid_persistence_counts(updates):
    with pytest.raises(ValueError):
        CorporateKnowledgePersistenceResult(
            build=build(make_row()),
            persisted=True,
            **updates,
        )


def test_dry_run_cannot_insert():
    with pytest.raises(ValueError):
        CorporateKnowledgePersistenceResult(
            build=build(make_row()),
            inserted_context_count=1,
        )


def test_unresolved_build_cannot_be_persisted():
    with pytest.raises(ValueError):
        CorporateKnowledgePersistenceResult(
            build=build(make_row(source_file_name=None)),
            persisted=True,
        )
