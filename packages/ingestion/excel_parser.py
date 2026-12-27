"""Read and validate corporate Excel datasets."""

from pathlib import Path

from openpyxl import load_workbook

from packages.domain.enums import SourceDatasetType
from packages.domain.raw_sources import RawCell
from packages.ingestion.hashing import calculate_file_sha256, calculate_row_hash
from packages.ingestion.models import ParsedRow, ParsedWorkbook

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


class ExcelParserError(RuntimeError):
    """Raised when a source workbook cannot be parsed."""


def parse_excel(
    path: Path,
    dataset_type: SourceDatasetType,
) -> ParsedWorkbook:
    """Parse a workbook without normalizing original cell values."""

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix.lower() != ".xlsx":
        raise ExcelParserError("Only .xlsx files are supported.")

    initial_hash = calculate_file_sha256(path)
    file_size = path.stat().st_size

    parsed_rows: list[ParsedRow] = []

    try:
        workbook = load_workbook(
            filename=path,
            read_only=True,
            data_only=False,
            keep_links=False,
        )
    except Exception as exc:
        raise ExcelParserError(
            "Unable to open source workbook."
        ) from exc

    try:
        sheet_names = tuple(workbook.sheetnames)

        if not sheet_names:
            raise ExcelParserError(
                "Workbook contains no worksheets."
            )

        for worksheet in workbook.worksheets:
            row_iterator = worksheet.iter_rows()

            header_row = next(row_iterator, None)

            if header_row is None:
                raise DatasetSchemaError(
                    f"Worksheet {worksheet.title!r} has no headers."
                )

            headers = tuple(
                cell.value
                for cell in header_row
            )

            validate_headers(headers, dataset_type)

            for row_number, row in enumerate(
                row_iterator,
                start=2,
            ):
                cells = tuple(
                    RawCell(
                        column_number=column_number,
                        header=headers[column_number - 1],
                        value=cell.value,
                        data_type=cell.data_type,
                    )
                    for column_number, cell in enumerate(
                        row,
                        start=1,
                    )
                )

                parsed_rows.append(
                    ParsedRow(
                        sheet_name=worksheet.title,
                        excel_row_number=row_number,
                        cells=cells,
                        row_hash=calculate_row_hash(cells),
                    )
                )

    finally:
        workbook.close()

    if calculate_file_sha256(path) != initial_hash:
        raise ExcelParserError(
            "Source file changed during parsing."
        )

    return ParsedWorkbook(
        file_name=path.name,
        sha256=initial_hash,
        dataset_type=dataset_type,
        file_size_bytes=file_size,
        sheet_names=sheet_names,
        rows=tuple(parsed_rows),
    )
