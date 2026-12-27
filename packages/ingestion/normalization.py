"""Conservative normalization utilities for patent source data."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
    NormalizationExclusionReason,
    NormalizationStatus,
    SourceDatasetType,
)
from packages.domain.raw_sources import (
    DataQualityIssue,
    RawCellValue,
    SourceRow,
)
from packages.ingestion.data_quality import (
    RULE_VERSION,
    DataQualityAnalyzer,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
)
from packages.ingestion.models import NormalizedSourceRow
from packages.ingestion.ports import (
    SourceRepository,
    SourceUnitOfWorkFactory,
)

NORMALIZATION_VERSION = "1"

_WHITESPACE_PATTERN = re.compile(r"\s+")

_TURKISH_LOWER_TRANSLATION = str.maketrans(
    {
        "I": "ı",
        "İ": "i",
    }
)


def normalize_text(
    value: str | None,
) -> str | None:
    """Normalize text without changing its technical meaning."""

    if value is None:
        return None

    normalized = unicodedata.normalize("NFC", value)

    normalized = _WHITESPACE_PATTERN.sub(
        " ",
        normalized,
    ).strip()

    return normalized or None


def normalize_search_key(
    value: str | None,
) -> str | None:
    """Create a Turkish-aware case-insensitive search key."""

    normalized = normalize_text(value)

    if normalized is None:
        return None

    normalized = normalized.translate(
        _TURKISH_LOWER_TRANSLATION
    ).lower()

    return unicodedata.normalize(
        "NFC",
        normalized,
    )


def normalize_element_name(
    value: str | None,
) -> str | None:
    """Normalize an element name while preserving its spelling."""

    return normalize_text(value)


def normalize_definition(
    value: str | None,
) -> str | None:
    """Normalize a definition without semantic rewriting."""

    return normalize_text(value)


def normalize_patent_title(
    value: str | None,
) -> str | None:
    """Normalize a patent title."""

    return normalize_text(value)


def normalize_reference(
    value: RawCellValue,
) -> str | None:
    """Normalize a reference without guessing its structure."""

    if value is None:
        return None

    if isinstance(value, bool):
        raise ValueError(
            "Boolean values are not valid element references."
        )

    if isinstance(value, int):
        return str(value)

    if isinstance(value, str):
        return normalize_text(value)

    raise ValueError(
        f"Unsupported element reference type: "
        f"{type(value).__name__}"
    )


def normalize_source_file_name(
    value: str | None,
) -> str | None:
    """Preserve the source file identifier conservatively."""

    if value is None:
        return None

    normalized = unicodedata.normalize(
        "NFC",
        value,
    ).strip()

    return normalized or None


def calculate_normalized_content_hash(
    *,
    element_name: str,
    definition: str,
    reference: str | None,
    patent_title: str | None,
    source_file_name: str | None,
) -> str:
    """Calculate a versioned normalized-content fingerprint."""

    payload = {
        "normalization_version": NORMALIZATION_VERSION,
        "element_name": element_name,
        "definition": definition,
        "reference": reference,
        "patent_title": patent_title,
        "source_file_name": source_file_name,
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Result of normalizing a complete source import."""

    import_id: int
    dataset_type: SourceDatasetType
    rows: tuple[NormalizedSourceRow, ...]

    normalization_version: str = NORMALIZATION_VERSION
    quality_rule_version: str = RULE_VERSION

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def eligible_count(self) -> int:
        return sum(row.is_eligible for row in self.rows)

    @property
    def excluded_count(self) -> int:
        return sum(row.is_excluded for row in self.rows)

    @property
    def auxiliary_count(self) -> int:
        return sum(
            row.is_auxiliary_only for row in self.rows
        )

    @property
    def duplicate_count(self) -> int:
        return sum(row.is_duplicate for row in self.rows)

    @property
    def unique_eligible_count(self) -> int:
        return sum(
            row.is_eligible and not row.is_duplicate
            for row in self.rows
        )

    @property
    def counts_by_status(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    row.status.value for row in self.rows
                ).items()
            )
        )

    @property
    def counts_by_exclusion_reason(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    reason.value
                    for row in self.rows
                    for reason in row.exclusion_reasons
                ).items()
            )
        )


_QUALITY_EXCLUSION_MAP = {
    DataQualityIssueType.EMPTY_ROW:
        NormalizationExclusionReason.EMPTY_ROW,
    DataQualityIssueType.MISSING_ELEMENT_NAME:
        NormalizationExclusionReason.MISSING_ELEMENT_NAME,
    DataQualityIssueType.MISSING_DEFINITION:
        NormalizationExclusionReason.MISSING_DEFINITION,
}


class SourceNormalizer:
    """Deterministically normalize persisted source rows."""

    def normalize(
        self,
        import_id: int,
        dataset_type: SourceDatasetType,
        rows: Iterable[SourceRow],
        quality_issues: Iterable[DataQualityIssue],
    ) -> NormalizationResult:
        if import_id < 1:
            raise ValueError("Import ID must be positive.")

        ordered_rows = tuple(
            sorted(
                rows,
                key=lambda row: (
                    row.sheet_name,
                    row.excel_row_number,
                    row.id or 0,
                ),
            )
        )

        rows_by_id = self._validate_rows(
            import_id,
            dataset_type,
            ordered_rows,
        )

        issues_by_row = self._group_quality_issues(
            rows_by_id,
            quality_issues,
        )

        normalized_rows = tuple(
            self._normalize_row(
                row,
                dataset_type,
                issues_by_row.get(row.id, ()),
            )
            for row in ordered_rows
        )

        return NormalizationResult(
            import_id=import_id,
            dataset_type=dataset_type,
            rows=normalized_rows,
        )

    @staticmethod
    def _validate_rows(
        import_id: int,
        dataset_type: SourceDatasetType,
        rows: tuple[SourceRow, ...],
    ) -> dict[int, SourceRow]:
        if dataset_type == SourceDatasetType.PRIMARY:
            expected_headers = PRIMARY_HEADERS
        elif dataset_type == SourceDatasetType.AUXILIARY:
            expected_headers = AUXILIARY_HEADERS
        else:
            raise ValueError("Unsupported dataset type.")

        rows_by_id: dict[int, SourceRow] = {}
        locations: set[tuple[str, int]] = set()

        for row in rows:
            if row.id is None:
                raise SourceDataIntegrityError(
                    "Normalization requires persisted rows."
                )

            if row.import_id != import_id:
                raise SourceDataIntegrityError(
                    "Source row belongs to another import."
                )

            if row.id in rows_by_id:
                raise SourceDataIntegrityError(
                    "Duplicate source row ID."
                )

            location = (
                row.sheet_name,
                row.excel_row_number,
            )

            if location in locations:
                raise SourceDataIntegrityError(
                    "Duplicate source row location."
                )

            actual_headers = tuple(
                cell.header for cell in row.cells
            )

            actual_positions = tuple(
                cell.column_number for cell in row.cells
            )

            expected_positions = tuple(
                range(1, len(expected_headers) + 1)
            )

            if (
                actual_headers != expected_headers
                or actual_positions != expected_positions
            ):
                raise SourceDataIntegrityError(
                    "Source row does not match the dataset schema."
                )

            rows_by_id[row.id] = row
            locations.add(location)

        return rows_by_id

    @staticmethod
    def _group_quality_issues(
        rows_by_id: dict[int, SourceRow],
        issues: Iterable[DataQualityIssue],
    ) -> dict[int, tuple[DataQualityIssue, ...]]:
        grouped = defaultdict(list)
        identities = set()

        for issue in issues:
            if issue.rule_version != RULE_VERSION:
                raise SourceDataIntegrityError(
                    "Unexpected quality rule version."
                )

            if issue.source_row_id not in rows_by_id:
                raise SourceDataIntegrityError(
                    "Quality issue references an unknown row."
                )

            identity = (
                issue.source_row_id,
                issue.issue_type,
                issue.rule_version,
            )

            if identity in identities:
                raise SourceDataIntegrityError(
                    "Duplicate quality issue identity."
                )

            identities.add(identity)

            source = rows_by_id[issue.source_row_id]

            if any(
                column > len(source.cells)
                for column in issue.affected_columns
            ):
                raise SourceDataIntegrityError(
                    "Invalid affected column."
                )

            for related_id in issue.related_source_row_ids:
                if related_id not in rows_by_id:
                    raise SourceDataIntegrityError(
                        "Unknown related source row."
                    )

                if related_id == issue.source_row_id:
                    raise SourceDataIntegrityError(
                        "Self-referencing quality issue."
                    )

            if (
                issue.issue_type
                == DataQualityIssueType.EXACT_DUPLICATE
            ):
                if len(issue.related_source_row_ids) != 1:
                    raise SourceDataIntegrityError(
                        "Duplicate issue requires one original row."
                    )

                original = rows_by_id[
                    issue.related_source_row_ids[0]
                ]

                if original.row_hash != source.row_hash:
                    raise SourceDataIntegrityError(
                        "Duplicate rows have different hashes."
                    )

                original_location = (
                    original.sheet_name,
                    original.excel_row_number,
                )

                source_location = (
                    source.sheet_name,
                    source.excel_row_number,
                )

                if original_location >= source_location:
                    raise SourceDataIntegrityError(
                        "Duplicate must reference an earlier row."
                    )

            grouped[issue.source_row_id].append(issue)

        return {
            row_id: tuple(
                sorted(
                    row_issues,
                    key=lambda issue: issue.issue_type.value,
                )
            )
            for row_id, row_issues in grouped.items()
        }

    @staticmethod
    def _get_value(
        row: SourceRow,
        column: int,
    ) -> RawCellValue:
        cell = row.get_cell(column)
        return None if cell is None else cell.value

    @classmethod
    def _read_text(
        cls,
        row: SourceRow,
        column: int,
        reasons: set[NormalizationExclusionReason],
        *,
        preserve_file_name: bool = False,
    ) -> str | None:
        value = cls._get_value(row, column)

        if value is None:
            return None

        if not isinstance(value, str):
            reasons.add(
                NormalizationExclusionReason.INVALID_FIELD_TYPE
            )
            return None

        if preserve_file_name:
            return normalize_source_file_name(value)

        return normalize_text(value)

    def _normalize_row(
        self,
        row: SourceRow,
        dataset_type: SourceDatasetType,
        issues: tuple[DataQualityIssue, ...],
    ) -> NormalizedSourceRow:
        if row.id is None:
            raise SourceDataIntegrityError(
                "Source row ID is required."
            )

        reasons: set[NormalizationExclusionReason] = set()

        duplicate_of = None

        for issue in issues:
            if issue.severity == DataQualitySeverity.ERROR:
                reasons.add(
                    _QUALITY_EXCLUSION_MAP.get(
                        issue.issue_type,
                        NormalizationExclusionReason.QUALITY_ERROR,
                    )
                )

            if (
                issue.issue_type
                == DataQualityIssueType.EXACT_DUPLICATE
            ):
                duplicate_of = issue.related_source_row_ids[0]

        try:
            reference = normalize_reference(
                self._get_value(row, 1)
            )
        except ValueError:
            reference = None

            reasons.add(
                NormalizationExclusionReason.INVALID_FIELD_TYPE
            )

        element_name = self._read_text(row, 2, reasons)
        definition = self._read_text(row, 3, reasons)
        position_text = self._read_text(row, 4, reasons)
        patent_title = self._read_text(row, 5, reasons)

        source_file_name = self._read_text(
            row,
            6,
            reasons,
            preserve_file_name=True,
        )

        context_elements_text = self._read_text(
            row,
            7,
            reasons,
        )

        common_general_knowledge = None
        case_specific_definition = None

        if dataset_type == SourceDatasetType.AUXILIARY:
            common_general_knowledge = self._read_text(
                row, 8, reasons
            )

            case_specific_definition = self._read_text(
                row, 9, reasons
            )

        # Defensive validation independent of quality findings.
        if all(
            cell.value is None
            or (
                isinstance(cell.value, str)
                and not cell.value.strip()
            )
            for cell in row.cells
        ):
            reasons.add(
                NormalizationExclusionReason.EMPTY_ROW
            )

        if (
            NormalizationExclusionReason.EMPTY_ROW
            not in reasons
        ):
            if element_name is None:
                reasons.add(
                    NormalizationExclusionReason.MISSING_ELEMENT_NAME
                )

            if definition is None:
                reasons.add(
                    NormalizationExclusionReason.MISSING_DEFINITION
                )

        content_hash = None

        if reasons:
            status = NormalizationStatus.EXCLUDED

        else:
            if (
                element_name is None
                or definition is None
            ):
                raise SourceDataIntegrityError(
                    "Required normalized content is missing."
                )

            if dataset_type == SourceDatasetType.PRIMARY:
                status = NormalizationStatus.ELIGIBLE
            else:
                status = NormalizationStatus.AUXILIARY_ONLY

            content_hash = calculate_normalized_content_hash(
                element_name=element_name,
                definition=definition,
                reference=reference,
                patent_title=patent_title,
                source_file_name=source_file_name,
            )

        return NormalizedSourceRow(
            source_row_id=row.id,
            dataset_type=dataset_type,
            normalization_version=NORMALIZATION_VERSION,
            quality_rule_version=RULE_VERSION,
            reference=reference,
            element_name=element_name,
            element_name_key=normalize_search_key(element_name),
            definition=definition,
            patent_title=patent_title,
            patent_title_key=normalize_search_key(patent_title),
            source_file_name=source_file_name,
            position_text=position_text,
            context_elements_text=context_elements_text,
            common_general_knowledge=common_general_knowledge,
            case_specific_definition=case_specific_definition,
            status=status,
            exclusion_reasons=tuple(
                sorted(
                    reasons,
                    key=lambda reason: reason.value,
                )
            ),
            duplicate_of_source_row_id=duplicate_of,
            content_hash=content_hash,
        )


@dataclass(frozen=True, slots=True)
class NormalizationPersistenceResult:
    """Result of normalization and optional persistence."""

    normalization: NormalizationResult
    inserted_count: int
    persisted: bool = False

    def __post_init__(self) -> None:
        if not (
            0 <= self.inserted_count
            <= self.normalization.row_count
        ):
            raise ValueError(
                "Invalid inserted normalized row count."
            )

        if not self.persisted and self.inserted_count != 0:
            raise ValueError(
                "Dry run cannot insert normalized rows."
            )

    @property
    def existing_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.normalization.row_count
            - self.inserted_count
        )


class NormalizationService:
    """Coordinate source normalization and persistence."""

    def __init__(
        self,
        unit_of_work_factory: SourceUnitOfWorkFactory,
    ) -> None:
        self._unit_of_work_factory = unit_of_work_factory
        self._quality_analyzer = DataQualityAnalyzer()
        self._normalizer = SourceNormalizer()

    def normalize_import(
        self,
        import_id: int,
        *,
        persist: bool = False,
        batch_size: int = 500,
    ) -> NormalizationPersistenceResult:
        if import_id < 1:
            raise ValueError(
                "Import ID must be positive."
            )

        if not 1 <= batch_size <= 10000:
            raise ValueError(
                "Batch size must be between 1 and 10000."
            )

        with self._unit_of_work_factory() as uow:
            repo = uow.repository

            source = repo.get_import(import_id)

            if source is None:
                raise SourceDataIntegrityError(
                    "Source import does not exist."
                )

            rows = self._load_source_rows(
                repo,
                import_id,
            )

            quality_issues = self._verify_quality_issues(
                repo,
                import_id,
                rows,
            )

            result = self._normalizer.normalize(
                import_id=import_id,
                dataset_type=source.dataset_type,
                rows=rows,
                quality_issues=quality_issues,
            )

            if result.row_count != len(rows):
                raise SourceDataIntegrityError(
                    "Normalization output count mismatch."
                )

            if not persist:
                return NormalizationPersistenceResult(
                    normalization=result,
                    inserted_count=0,
                )

            inserted_count = 0

            for start in range(
                0,
                result.row_count,
                batch_size,
            ):
                batch = result.rows[
                    start:start + batch_size
                ]

                inserted = repo.insert_normalized_rows(
                    import_id,
                    batch,
                )

                if not 0 <= inserted <= len(batch):
                    raise SourceDataIntegrityError(
                        "Invalid normalized batch insert count."
                    )

                inserted_count += inserted

            self._verify_persisted_rows(
                repo,
                result,
            )

            persistence_result = (
                NormalizationPersistenceResult(
                    normalization=result,
                    inserted_count=inserted_count,
                    persisted=True,
                )
            )

            uow.commit()

            return persistence_result

    @staticmethod
    def _load_source_rows(
        repo: SourceRepository,
        import_id: int,
    ) -> tuple[SourceRow, ...]:
        expected_count = repo.count_rows(import_id)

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

            for row in batch:
                if row.id is None or row.id <= after_id:
                    raise SourceDataIntegrityError(
                        "Invalid source row pagination."
                    )

                if row.import_id != import_id:
                    raise SourceDataIntegrityError(
                        "Source row belongs to another import."
                    )

                rows.append(row)
                after_id = row.id

            if len(rows) > expected_count:
                raise SourceDataIntegrityError(
                    "Source row count changed during loading."
                )

        if (
            len(rows) != expected_count
            or repo.count_rows(import_id) != expected_count
        ):
            raise SourceDataIntegrityError(
                "Source row count mismatch."
            )

        return tuple(rows)

    def _verify_quality_issues(
        self,
        repo: SourceRepository,
        import_id: int,
        rows: tuple[SourceRow, ...],
    ) -> tuple[DataQualityIssue, ...]:
        calculated = self._quality_analyzer.analyze(
            import_id,
            rows,
        )

        stored = repo.list_quality_issues(
            import_id,
            rule_version=RULE_VERSION,
        )

        expected_by_identity = {
            (
                issue.source_row_id,
                issue.issue_type,
                issue.rule_version,
            ): issue.model_dump(exclude={"id"})
            for issue in calculated.issues
        }

        stored_by_identity = {
            (
                issue.source_row_id,
                issue.issue_type,
                issue.rule_version,
            ): issue.model_dump(exclude={"id"})
            for issue in stored
        }

        if (
            len(expected_by_identity)
            != len(calculated.issues)
            or len(stored_by_identity) != len(stored)
        ):
            raise SourceDataIntegrityError(
                "Duplicate quality issue identity."
            )

        if expected_by_identity != stored_by_identity:
            raise SourceDataIntegrityError(
                "Stored quality issues do not match "
                "the current quality analysis. "
                "Run data quality analysis before normalization."
            )

        return calculated.issues

    @staticmethod
    def _verify_persisted_rows(
        repo: SourceRepository,
        result: NormalizationResult,
    ) -> None:
        stored_count = repo.count_normalized_rows(
            result.import_id,
            normalization_version=(
                result.normalization_version
            ),
            quality_rule_version=(
                result.quality_rule_version
            ),
        )

        if stored_count != result.row_count:
            raise SourceDataIntegrityError(
                "Persisted normalized row count mismatch."
            )

        expected = {
            row.source_row_id:
                row.model_dump(exclude={"id"})
            for row in result.rows
        }

        if len(expected) != result.row_count:
            raise SourceDataIntegrityError(
                "Duplicate normalized source row identity."
            )

        after_id = 0
        verified_count = 0

        while True:
            batch = repo.list_normalized_rows(
                result.import_id,
                normalization_version=(
                    result.normalization_version
                ),
                quality_rule_version=(
                    result.quality_rule_version
                ),
                after_id=after_id,
                limit=1000,
            )

            if not batch:
                break

            for row in batch:
                if row.id is None or row.id <= after_id:
                    raise SourceDataIntegrityError(
                        "Invalid normalized row pagination."
                    )

                expected_data = expected.pop(
                    row.source_row_id,
                    None,
                )

                if expected_data is None:
                    raise SourceDataIntegrityError(
                        "Unexpected persisted normalized row."
                    )

                actual_data = row.model_dump(
                    exclude={"id"}
                )

                if actual_data != expected_data:
                    raise SourceDataIntegrityError(
                        "Persisted normalized content mismatch."
                    )

                verified_count += 1
                after_id = row.id

        if expected or verified_count != result.row_count:
            raise SourceDataIntegrityError(
                "Incomplete normalized row verification."
            )
