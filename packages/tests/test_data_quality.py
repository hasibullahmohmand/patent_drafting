
"""Unit tests for deterministic source data quality analysis."""

import pytest

from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
)
from packages.domain.raw_sources import RawCell, SourceRow
from packages.ingestion.data_quality import (
    RULE_VERSION,
    DataQualityAnalyzer,
    is_missing,
)
from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.hashing import calculate_row_hash


def make_row(
    row_id=1,
    *,
    import_id=1,
    excel_row_number=2,
    sheet_name="Sheet1",
    overrides=None,
):
    values = [
        10,
        "Sensör",
        "Sıcaklığı ölçen sensör.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, gövde",
    ]

    for column, value in (overrides or {}).items():
        values[column - 1] = value

    cells = tuple(
        RawCell(
            column_number=index,
            header=header,
            value=value,
            data_type="n" if isinstance(value, int) else "s",
        )
        for index, (header, value) in enumerate(
            zip(PRIMARY_HEADERS, values, strict=True),
            start=1,
        )
    )

    return SourceRow(
        id=row_id,
        import_id=import_id,
        sheet_name=sheet_name,
        excel_row_number=excel_row_number,
        cells=cells,
        row_hash=calculate_row_hash(cells),
    )


@pytest.fixture
def analyzer():
    return DataQualityAnalyzer()


@pytest.mark.parametrize(
    "value",
    [None, "", " ", "\t", "\n", " \t\n "],
)
def test_missing_values(value):
    assert is_missing(value)


@pytest.mark.parametrize(
    "value",
    [0, False, 10, "0", "Sensör", " Sensör "],
)
def test_non_missing_values(value):
    assert not is_missing(value)


def test_clean_row(analyzer):
    result = analyzer.analyze(1, [make_row()])

    assert result.rows_analyzed == 1
    assert result.issue_count == 0
    assert result.clean_row_count == 1
    assert result.affected_row_count == 0
    assert result.rule_version == RULE_VERSION


def test_empty_input(analyzer):
    result = analyzer.analyze(1, [])

    assert result.rows_analyzed == 0
    assert result.issue_count == 0
    assert result.counts_by_type == {}
    assert result.counts_by_severity == {}


def test_empty_row_only_produces_one_issue(analyzer):
    row = make_row(
        overrides=dict.fromkeys(range(1, 8))
    )

    result = analyzer.analyze(1, [row])

    assert result.issue_count == 1

    issue = result.issues[0]

    assert issue.issue_type == DataQualityIssueType.EMPTY_ROW
    assert issue.severity == DataQualitySeverity.ERROR
    assert issue.source_row_id == row.id


@pytest.mark.parametrize(
    ("column", "issue_type", "severity"),
    [
        (
            1,
            DataQualityIssueType.MISSING_REFERENCE,
            DataQualitySeverity.WARNING,
        ),
        (
            2,
            DataQualityIssueType.MISSING_ELEMENT_NAME,
            DataQualitySeverity.ERROR,
        ),
        (
            3,
            DataQualityIssueType.MISSING_DEFINITION,
            DataQualitySeverity.ERROR,
        ),
    ],
)
def test_missing_required_fields(
    analyzer,
    column,
    issue_type,
    severity,
):
    row = make_row(overrides={column: None})

    result = analyzer.analyze(1, [row])

    assert result.issue_count == 1

    issue = result.issues[0]

    assert issue.issue_type == issue_type
    assert issue.severity == severity
    assert issue.affected_columns == (column,)


@pytest.mark.parametrize(
    "columns",
    [(5,), (6,), (5, 6)],
)
def test_missing_patent_context(analyzer, columns):
    row = make_row(
        overrides=dict.fromkeys(columns)
    )

    result = analyzer.analyze(1, [row])

    assert result.issue_count == 1

    issue = result.issues[0]

    assert (
        issue.issue_type
        == DataQualityIssueType.MISSING_PATENT_CONTEXT
    )
    assert issue.affected_columns == columns
    assert issue.severity == DataQualitySeverity.WARNING


def test_multiple_issues_in_same_row(analyzer):
    row = make_row(
        overrides={
            1: None,
            2: "",
            3: " ",
        }
    )

    result = analyzer.analyze(1, [row])

    assert result.issue_count == 3
    assert result.affected_row_count == 1
    assert result.clean_row_count == 0

    assert result.counts_by_severity == {
        "error": 2,
        "warning": 1,
    }


def test_exact_duplicate(analyzer):
    first = make_row(1, excel_row_number=2)
    second = make_row(2, excel_row_number=3)

    result = analyzer.analyze(1, [first, second])

    assert result.issue_count == 1

    issue = result.issues[0]

    assert (
        issue.issue_type
        == DataQualityIssueType.EXACT_DUPLICATE
    )
    assert issue.severity == DataQualitySeverity.INFO
    assert issue.source_row_id == 2
    assert issue.related_source_row_ids == (1,)


def test_duplicate_group_uses_first_row(analyzer):
    rows = [
        make_row(3, excel_row_number=4),
        make_row(1, excel_row_number=2),
        make_row(2, excel_row_number=3),
    ]

    result = analyzer.analyze(1, rows)

    assert result.issue_count == 2

    assert all(
        issue.related_source_row_ids == (1,)
        for issue in result.issues
    )


def test_same_name_different_definition(analyzer):
    first = make_row(1, excel_row_number=2)

    second = make_row(
        2,
        excel_row_number=3,
        overrides={3: "Basıncı ölçen sensör."},
    )

    result = analyzer.analyze(1, [first, second])

    assert result.issue_count == 0


def test_deterministic_input_order(analyzer):
    rows = [
        make_row(1, excel_row_number=2),
        make_row(2, excel_row_number=3),
        make_row(
            3,
            excel_row_number=4,
            overrides={3: None},
        ),
    ]

    first = analyzer.analyze(1, rows)
    second = analyzer.analyze(1, reversed(rows))

    assert first == second


def test_analysis_preserves_raw_rows(analyzer):
    row = make_row(overrides={3: "   "})
    before = row.model_dump()

    analyzer.analyze(1, [row])

    assert row.model_dump() == before


def test_reject_unsaved_row(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze(1, [make_row(None)])


def test_reject_other_import(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze(
            1,
            [make_row(import_id=2)],
        )


def test_reject_duplicate_row_id(analyzer):
    first = make_row(1, excel_row_number=2)
    second = make_row(1, excel_row_number=3)

    with pytest.raises(ValueError):
        analyzer.analyze(1, [first, second])


def test_reject_duplicate_excel_location(analyzer):
    first = make_row(1, excel_row_number=2)
    second = make_row(2, excel_row_number=2)

    with pytest.raises(ValueError):
        analyzer.analyze(1, [first, second])


@pytest.mark.parametrize("import_id", [0, -1])
def test_reject_invalid_import_id(analyzer, import_id):
    with pytest.raises(ValueError):
        analyzer.analyze(import_id, [])
