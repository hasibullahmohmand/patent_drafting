
"""Deterministic quality analysis for imported source rows."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
)
from packages.domain.raw_sources import (
    DataQualityIssue,
    RawCellValue,
    SourceRow,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.ports import SourceUnitOfWorkFactory

RULE_VERSION = "1"

ELEMENT_REFERENCE = 1
ELEMENT_NAME = 2
DEFINITION = 3
PATENT_TITLE = 5
PATENT_FILE_NAME = 6


def is_missing(value: RawCellValue) -> bool:
    """Determine whether a value is missing for quality analysis."""

    return value is None or (
        isinstance(value, str) and not value.strip()
    )


@dataclass(frozen=True, slots=True)
class QualityAnalysisResult:
    """Result of analyzing a single source import."""

    import_id: int
    rows_analyzed: int
    issues: tuple[DataQualityIssue, ...]
    rule_version: str = RULE_VERSION

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def affected_row_count(self) -> int:
        return len(
            {
                issue.source_row_id
                for issue in self.issues
            }
        )

    @property
    def clean_row_count(self) -> int:
        return (
            self.rows_analyzed
            - self.affected_row_count
        )

    @property
    def counts_by_type(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    issue.issue_type.value
                    for issue in self.issues
                ).items()
            )
        )

    @property
    def counts_by_severity(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    issue.severity.value
                    for issue in self.issues
                ).items()
            )
        )


class DataQualityAnalyzer:
    """Analyze source rows without modifying raw data."""

    def analyze(
        self,
        import_id: int,
        rows: Iterable[SourceRow],
    ) -> QualityAnalysisResult:
        if import_id < 1:
            raise ValueError(
                "Import ID must be positive."
            )

        ordered_rows = sorted(
            rows,
            key=lambda row: (
                row.sheet_name,
                row.excel_row_number,
                row.id or 0,
            ),
        )

        self._validate_rows(
            import_id,
            ordered_rows,
        )

        issues: list[DataQualityIssue] = []

        seen_hashes: dict[str, int] = {}

        for row in ordered_rows:
            if all(
                is_missing(cell.value)
                for cell in row.cells
            ):
                issues.append(
                    self._make_issue(
                        row,
                        DataQualityIssueType.EMPTY_ROW,
                        DataQualitySeverity.ERROR,
                        "Source row contains no meaningful values.",
                    )
                )
                continue

            issues.extend(
                self._analyze_required_fields(row)
            )

            context_issue = self._analyze_context(row)

            if context_issue is not None:
                issues.append(context_issue)

            first_row_id = seen_hashes.get(
                row.row_hash
            )

            if first_row_id is not None:
                issues.append(
                    self._make_issue(
                        row,
                        DataQualityIssueType.EXACT_DUPLICATE,
                        DataQualitySeverity.INFO,
                        "Source row duplicates an earlier row.",
                        related_row_ids=(first_row_id,),
                    )
                )
            else:
                assert row.id is not None
                seen_hashes[row.row_hash] = row.id

        return QualityAnalysisResult(
            import_id=import_id,
            rows_analyzed=len(ordered_rows),
            issues=tuple(issues),
        )

    @staticmethod
    def _validate_rows(
        import_id: int,
        rows: list[SourceRow],
    ) -> None:
        seen_ids: set[int] = set()
        seen_locations: set[tuple[str, int]] = set()

        for row in rows:
            if row.id is None:
                raise ValueError(
                    "Quality analysis requires persisted rows."
                )

            if row.import_id != import_id:
                raise ValueError(
                    "Rows belong to different source imports."
                )

            if row.id in seen_ids:
                raise ValueError(
                    "Duplicate source row ID in analysis input."
                )

            location = (
                row.sheet_name,
                row.excel_row_number,
            )

            if location in seen_locations:
                raise ValueError(
                    "Duplicate Excel location in analysis input."
                )

            seen_ids.add(row.id)
            seen_locations.add(location)

    @staticmethod
    def _field_is_missing(
        row: SourceRow,
        column_number: int,
) -> bool:
        cell = row.get_cell(column_number)

        return cell is None or is_missing(cell.value)

    def _analyze_required_fields(
        self,
        row: SourceRow,
    ) -> list[DataQualityIssue]:
        issues = []

        rules = (
            (
                ELEMENT_NAME,
                DataQualityIssueType.MISSING_ELEMENT_NAME,
                DataQualitySeverity.ERROR,
                "Element name is missing.",
            ),
            (
                ELEMENT_REFERENCE,
                DataQualityIssueType.MISSING_REFERENCE,
                DataQualitySeverity.WARNING,
                "Element reference is missing.",
            ),
            (
                DEFINITION,
                DataQualityIssueType.MISSING_DEFINITION,
                DataQualitySeverity.ERROR,
                "Element definition is missing.",
            ),
        )

        for header, issue_type, severity, description in rules:
            if self._field_is_missing(row, header):
                issues.append(
                    self._make_issue(
                        row,
                        issue_type,
                        severity,
                        description,
                        affected_columns=(header,),
                    )
                )

        return issues

    def _analyze_context(
        self,
        row: SourceRow,
    ) -> DataQualityIssue | None:
        missing_columns = tuple(
            header
            for header in (
                PATENT_TITLE,
                PATENT_FILE_NAME,
            )
            if self._field_is_missing(row, header)
        )

        if not missing_columns:
            return None

        return self._make_issue(
            row,
            DataQualityIssueType.MISSING_PATENT_CONTEXT,
            DataQualitySeverity.WARNING,
            "Patent context metadata is incomplete.",
            affected_columns=missing_columns,
        )

    @staticmethod
    def _make_issue(
        row: SourceRow,
        issue_type: DataQualityIssueType,
        severity: DataQualitySeverity,
        description: str,
        *,
        affected_columns: tuple[int, ...] = (),
        related_row_ids: tuple[int, ...] = (),
    ) -> DataQualityIssue:
        if row.id is None:
            raise ValueError(
                "Cannot create an issue for an unsaved row."
            )

        return DataQualityIssue(
            source_row_id=row.id,
            issue_type=issue_type,
            severity=severity,
            description=description,
            affected_columns=affected_columns,
            related_source_row_ids=related_row_ids,
            rule_version=RULE_VERSION,
        )


@dataclass(frozen=True, slots=True)
class QualityPersistenceResult:
    analysis: QualityAnalysisResult
    inserted_count: int
    persisted: bool = False

    @property
    def existing_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.analysis.issue_count
            - self.inserted_count
        )


class DataQualityService:
    """Coordinate source quality analysis and persistence."""

    def __init__(
        self,
        unit_of_work_factory: SourceUnitOfWorkFactory,
    ):
        self._unit_of_work_factory = unit_of_work_factory
        self._analyzer = DataQualityAnalyzer()

    def analyze_import(
        self,
        import_id: int,
        *,
        persist: bool = False,
    ) -> QualityPersistenceResult:
        if import_id < 1:
            raise ValueError(
                "Import ID must be positive."
            )

        with self._unit_of_work_factory() as uow:
            repo = uow.repository

            source = repo.get_import(import_id)

            if source is None:
                raise SourceDataIntegrityError(
                    "Source import does not exist."
                )

            rows: list[SourceRow] = []
            after_id = 0

            while True:
                batch = repo.list_rows(
                    import_id,
                    after_id=after_id,
                    limit=1000,
                )

                if not batch:
                    break

                rows.extend(batch)

                last_id = batch[-1].id

                if last_id is None or last_id <= after_id:
                    raise SourceDataIntegrityError(
                        "Invalid source row pagination."
                    )

                after_id = last_id

            if len(rows) != repo.count_rows(import_id):
                raise SourceDataIntegrityError(
                    "Source row count changed during analysis."
                )

            analysis = self._analyzer.analyze(
                import_id,
                rows,
            )

            if not persist:
                return QualityPersistenceResult(
                    analysis=analysis,
                    inserted_count=0,
                )

            inserted = repo.insert_quality_issues(
                import_id,
                analysis.issues,
            )

            stored = repo.list_quality_issues(
                import_id,
                rule_version=analysis.rule_version,
            )

            expected_by_identity = {
                (
                    issue.source_row_id,
                    issue.issue_type,
                ): issue.model_dump(exclude={"id"})
                for issue in analysis.issues
            }

            stored_by_identity = {
                (
                    issue.source_row_id,
                    issue.issue_type,
                ): issue.model_dump(exclude={"id"})
                for issue in stored
            }

            if expected_by_identity != stored_by_identity:
                raise SourceDataIntegrityError(
                    "Stored quality issues differ from analysis."
                )

            uow.commit()

            return QualityPersistenceResult(
                analysis=analysis,
                inserted_count=inserted,
                persisted=True,
         )
