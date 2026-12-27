"""Unit tests for conservative source normalization."""

import pytest
from pydantic import ValidationError

from packages.domain.enums import (
    NormalizationExclusionReason,
    NormalizationStatus,
    SourceDatasetType,
)
from packages.domain.raw_sources import RawCell, SourceRow
from packages.ingestion.data_quality import DataQualityAnalyzer
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
)
from packages.ingestion.hashing import calculate_row_hash
from packages.ingestion.models import NormalizedSourceRow
from packages.ingestion.normalization import (
    NormalizationPersistenceResult,
    SourceNormalizer,
    calculate_normalized_content_hash,
    normalize_reference,
    normalize_search_key,
    normalize_source_file_name,
    normalize_text,
)


def make_row(
    row_id=1,
    *,
    import_id=1,
    excel_row_number=2,
    dataset_type=SourceDatasetType.PRIMARY,
    overrides=None,
):
    headers = PRIMARY_HEADERS

    values = [
        10,
        "Sensör",
        "En az bir sensör (10) sıcaklığı ölçer.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, gövde",
    ]

    if dataset_type == SourceDatasetType.AUXILIARY:
        headers = AUXILIARY_HEADERS

        values.extend(
            [
                "Fiziksel büyüklükleri algılayan unsur.",
                "Sıcaklık ölçümünde kullanılan sensör.",
            ]
        )

    for column, value in (overrides or {}).items():
        values[column - 1] = value

    cells = tuple(
        RawCell(
            column_number=index,
            header=header,
            value=value,
            data_type=(
                "n" if isinstance(value, int) else "s"
            ),
        )
        for index, (header, value) in enumerate(
            zip(headers, values, strict=True),
            start=1,
        )
    )

    return SourceRow(
        id=row_id,
        import_id=import_id,
        sheet_name="Sheet1",
        excel_row_number=excel_row_number,
        cells=cells,
        row_hash=calculate_row_hash(cells),
    )


def normalize_rows(
    rows,
    dataset_type=SourceDatasetType.PRIMARY,
):
    rows = tuple(rows)

    quality = DataQualityAnalyzer().analyze(
        1,
        rows,
    )

    return SourceNormalizer().normalize(
        import_id=1,
        dataset_type=dataset_type,
        rows=rows,
        quality_issues=quality.issues,
    )


# --------------------------------------------------
# Normalization functions
# --------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        (" \t\n ", None),
        ("  Sensör  ", "Sensör"),
        ("Kontrol   ünitesi", "Kontrol ünitesi"),
        ("Sensör\tünitesi\n", "Sensör ünitesi"),
        ("Cafe\u0301", "Café"),
        ("A\u00a0B", "A B"),
    ],
)
def test_normalize_text(value, expected):
    assert normalize_text(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ISI", "ısı"),
        ("IŞIK", "ışık"),
        ("İŞLEMCİ", "işlemci"),
        ("KONTROL ÜNİTESİ", "kontrol ünitesi"),
        ("I\u0307", "i"),
        (None, None),
    ],
)
def test_turkish_search_key(value, expected):
    assert normalize_search_key(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "En az bir sensör (10)",
        "20-30 °C",
        "±0,05 mm",
        "A/B bağlantısı",
        "10²",
        "μm",
        "İsteğe bağlı olarak",
    ],
)
def test_technical_text_preservation(value):
    assert normalize_text(value) == value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (10, "10"),
        (" 10 ", "10"),
        ("001", "001"),
        ("10a", "10a"),
        ("10-15", "10-15"),
        ("10, 11", "10, 11"),
        (None, None),
    ],
)
def test_reference_normalization(value, expected):
    assert normalize_reference(value) == expected


@pytest.mark.parametrize(
    "value",
    [True, False, 10.5],
)
def test_invalid_reference_type(value):
    with pytest.raises(ValueError):
        normalize_reference(value)


def test_file_name_preserves_internal_spaces():
    assert normalize_source_file_name(
        " P0001_Bir  Sistem.xlsx "
    ) == "P0001_Bir  Sistem.xlsx"


@pytest.mark.parametrize(
    "value",
    [
        "  Kontrol   Ünitesi ",
        "Cafe\u0301",
        "En az bir sensör (10)",
    ],
)
def test_text_normalization_is_idempotent(value):
    normalized = normalize_text(value)

    assert normalize_text(normalized) == normalized


def test_content_hash_determinism():
    payload = {
        "element_name": "Sensör",
        "definition": "Sıcaklığı ölçer.",
        "reference": "10",
        "patent_title": "Bir sistem",
        "source_file_name": "P0001.xlsx",
    }

    first = calculate_normalized_content_hash(
        **payload
    )

    second = calculate_normalized_content_hash(
        **payload
    )

    assert first == second
    assert len(first) == 64

    payload["definition"] = "Basıncı ölçer."

    assert calculate_normalized_content_hash(
        **payload
    ) != first


# --------------------------------------------------
# Source normalization algorithm
# --------------------------------------------------


def test_normalize_primary_row():
    result = normalize_rows(
        [
            make_row(
                overrides={
                    2: "  Kontrol   Ünitesi ",
                }
            )
        ]
    )

    row = result.rows[0]

    assert row.is_eligible
    assert row.reference == "10"
    assert row.element_name == "Kontrol Ünitesi"
    assert row.element_name_key == "kontrol ünitesi"
    assert row.content_hash is not None

    assert result.row_count == 1
    assert result.eligible_count == 1
    assert result.unique_eligible_count == 1


def test_normalize_auxiliary_row():
    row = make_row(
        dataset_type=SourceDatasetType.AUXILIARY
    )

    result = normalize_rows(
        [row],
        SourceDatasetType.AUXILIARY,
    )

    normalized = result.rows[0]

    assert normalized.is_auxiliary_only
    assert not normalized.is_eligible
    assert normalized.common_general_knowledge
    assert normalized.case_specific_definition

    assert result.auxiliary_count == 1
    assert result.eligible_count == 0


def test_auxiliary_missing_csd_is_allowed():
    row = make_row(
        dataset_type=SourceDatasetType.AUXILIARY,
        overrides={9: None},
    )

    result = normalize_rows(
        [row],
        SourceDatasetType.AUXILIARY,
    )

    assert result.rows[0].is_auxiliary_only
    assert result.rows[0].case_specific_definition is None


def test_empty_row_is_preserved():
    row = make_row(
        overrides=dict.fromkeys(range(1, 8))
    )

    result = normalize_rows([row])

    normalized = result.rows[0]

    assert result.row_count == 1
    assert result.excluded_count == 1

    assert normalized.is_excluded
    assert normalized.content_hash is None

    assert normalized.exclusion_reasons == (
        NormalizationExclusionReason.EMPTY_ROW,
    )


@pytest.mark.parametrize(
    ("column", "reason"),
    [
        (
            2,
            NormalizationExclusionReason.MISSING_ELEMENT_NAME,
        ),
        (
            3,
            NormalizationExclusionReason.MISSING_DEFINITION,
        ),
    ],
)
def test_missing_required_field(column, reason):
    result = normalize_rows(
        [make_row(overrides={column: None})]
    )

    normalized = result.rows[0]

    assert normalized.is_excluded
    assert reason in normalized.exclusion_reasons
    assert normalized.content_hash is None


def test_missing_reference_does_not_exclude():
    result = normalize_rows(
        [make_row(overrides={1: None})]
    )

    assert result.rows[0].is_eligible
    assert result.rows[0].reference is None


def test_missing_context_does_not_exclude():
    result = normalize_rows(
        [
            make_row(
                overrides={
                    5: None,
                    6: None,
                }
            )
        ]
    )

    assert result.rows[0].is_eligible


def test_invalid_field_type_excludes_row():
    result = normalize_rows(
        [make_row(overrides={3: 123})]
    )

    row = result.rows[0]

    assert row.is_excluded

    assert (
        NormalizationExclusionReason.INVALID_FIELD_TYPE
        in row.exclusion_reasons
    )


def test_exact_duplicate_is_preserved():
    first = make_row(
        1,
        excel_row_number=2,
    )

    second = make_row(
        2,
        excel_row_number=3,
    )

    result = normalize_rows([first, second])

    assert result.row_count == 2
    assert result.eligible_count == 2
    assert result.duplicate_count == 1
    assert result.unique_eligible_count == 1

    assert result.rows[1].is_duplicate

    assert (
        result.rows[1].duplicate_of_source_row_id
        == first.id
    )


def test_same_name_different_definition_is_preserved():
    first = make_row(
        1,
        excel_row_number=2,
    )

    second = make_row(
        2,
        excel_row_number=3,
        overrides={
            3: "Basıncı ölçen sensör.",
        },
    )

    result = normalize_rows([first, second])

    assert result.eligible_count == 2
    assert result.duplicate_count == 0

    assert (
        result.rows[0].content_hash
        != result.rows[1].content_hash
    )


def test_input_order_does_not_change_result():
    rows = [
        make_row(1, excel_row_number=2),
        make_row(2, excel_row_number=3),
        make_row(
            3,
            excel_row_number=4,
            overrides={3: None},
        ),
    ]

    first = normalize_rows(rows)
    second = normalize_rows(reversed(rows))

    assert first == second


def test_raw_data_is_unchanged():
    row = make_row(
        overrides={2: "  Sensör  "}
    )

    before = row.model_dump()

    normalize_rows([row])

    assert row.model_dump() == before


def test_empty_input():
    result = normalize_rows([])

    assert result.row_count == 0
    assert result.eligible_count == 0
    assert result.excluded_count == 0


def test_reject_wrong_dataset_schema():
    row = make_row(
        dataset_type=SourceDatasetType.AUXILIARY
    )

    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[row],
            quality_issues=(),
        )


def test_reject_foreign_import():
    row = make_row(import_id=2)

    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[row],
            quality_issues=(),
        )


def test_reject_unsaved_row():
    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[make_row(None)],
            quality_issues=(),
        )


def test_reject_duplicate_row_identity():
    row = make_row()

    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[row, row],
            quality_issues=(),
        )


def test_reject_wrong_quality_rule_version():
    row = make_row(overrides={3: None})

    quality = DataQualityAnalyzer().analyze(
        1,
        [row],
    )

    issue = quality.issues[0].model_copy(
        update={"rule_version": "999"}
    )

    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[row],
            quality_issues=[issue],
        )


def test_reject_unknown_quality_source():
    row = make_row(overrides={3: None})

    quality = DataQualityAnalyzer().analyze(
        1,
        [row],
    )

    issue = quality.issues[0].model_copy(
        update={"source_row_id": 999}
    )

    with pytest.raises(SourceDataIntegrityError):
        SourceNormalizer().normalize(
            import_id=1,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=[row],
            quality_issues=[issue],
        )


# --------------------------------------------------
# Model validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "updates",
    [
        {"definition": None},
        {"content_hash": None},
        {"element_name_key": None},
        {"patent_title_key": None},
        {"duplicate_of_source_row_id": 1},
        {
            "status": NormalizationStatus.EXCLUDED,
        },
        {
            "status": NormalizationStatus.AUXILIARY_ONLY,
        },
        {
            "common_general_knowledge": "CGK",
        },
        {
            "exclusion_reasons": (
                NormalizationExclusionReason.EMPTY_ROW,
            ),
        },
    ],
)
def test_reject_invalid_normalized_model(updates):
    result = normalize_rows([make_row()])

    data = result.rows[0].model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        NormalizedSourceRow.model_validate(data)


def test_dry_run_result():
    result = normalize_rows([make_row()])

    persistence = NormalizationPersistenceResult(
        normalization=result,
        inserted_count=0,
    )

    assert not persistence.persisted
    assert persistence.existing_count is None


def test_persisted_result():
    result = normalize_rows([make_row()])

    persistence = NormalizationPersistenceResult(
        normalization=result,
        inserted_count=1,
        persisted=True,
    )

    assert persistence.persisted
    assert persistence.existing_count == 0


@pytest.mark.parametrize(
    ("inserted", "persisted"),
    [
        (-1, True),
        (2, True),
        (1, False),
    ],
)
def test_reject_invalid_persistence_result(
    inserted,
    persisted,
):
    result = normalize_rows([make_row()])

    with pytest.raises(ValueError):
        NormalizationPersistenceResult(
            normalization=result,
            inserted_count=inserted,
            persisted=persisted,
        )
