
"""Expected spreadsheet schemas for corporate source datasets."""

from packages.domain.enums import SourceDatasetType

PRIMARY_HEADERS = (
    "Unsur Referansı",
    "Unsur İsmi",
    "Tanım",
    "Konum",
    "Tarifname Başlığı",
    "File Name",
    "Tarifnamede Geçen Tüm Unsurlar",
)

AUXILIARY_HEADERS = (
    *PRIMARY_HEADERS,
    "Common General Knowledge",
    "Case Specific Definition",
)


class DatasetSchemaError(ValueError):
    """Raised when a spreadsheet does not match its dataset schema."""


def get_expected_headers(
    dataset_type: SourceDatasetType,
) -> tuple[str, ...]:
    """Return the expected headers for a dataset type."""

    if dataset_type == SourceDatasetType.PRIMARY:
        return PRIMARY_HEADERS

    if dataset_type == SourceDatasetType.AUXILIARY:
        return AUXILIARY_HEADERS

    raise DatasetSchemaError("Unsupported dataset type.")


def validate_headers(
    headers: tuple[str | None, ...],
    dataset_type: SourceDatasetType,
) -> None:
    """Require the expected source schema without modifying headers."""

    expected = get_expected_headers(dataset_type)

    if headers != expected:
        raise DatasetSchemaError(
            f"Invalid headers for {dataset_type.value} dataset. "
            f"Expected: {expected!r}. "
            f"Received: {headers!r}."
        )
