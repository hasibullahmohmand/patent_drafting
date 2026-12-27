
"""Command-line interface for corporate dataset imports."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from packages.domain.enums import SourceDatasetType
from packages.ingestion.errors import (
    ImportAuditError,
    ImportPreflightError,
)
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest
from patent_api.config import load_database_settings
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import a corporate Excel dataset.",
    )

    parser.add_argument(
        "file_path",
        type=Path,
        help="Path to the XLSX source file.",
    )

    parser.add_argument(
        "--dataset-type",
        required=True,
        choices=[
            item.value for item in SourceDatasetType
        ],
        help="Corporate dataset classification.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Rows per batch (default: 500).",
    )

    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Database environment configuration.",
    )

    return parser


def write_error(
    error_code: str,
    message: str,
) -> None:
    print(
        json.dumps(
            {
                "status": "error",
                "error_code": error_code,
                "message": message,
            },
            ensure_ascii=False,
            indent=2,
        ),
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        request = ImportRequest(
            file_path=args.file_path,
            dataset_type=SourceDatasetType(
                args.dataset_type
            ),
            batch_size=args.batch_size,
        )

    except ValidationError:
        write_error(
            "INVALID_REQUEST",
            "Import request validation failed.",
        )
        return 2

    try:
        settings = load_database_settings(
            args.env_file
        )

    except (ValueError, OSError):
        write_error(
            "CONFIGURATION_ERROR",
            "Database configuration could not be loaded.",
        )
        return 2

    factory = PostgresSourceUnitOfWorkFactory(
        settings
    )

    service = ImportService(factory)

    try:
        result = service.import_file(request)

    except ImportPreflightError as exc:
        write_error(
            exc.error_code,
            str(exc),
        )
        return 2

    except ImportAuditError:
        write_error(
            "IMPORT_AUDIT_ERROR",
            "Import outcome could not be confirmed. "
            "Inspect the database before retrying.",
        )
        return 3

    except Exception:
        write_error(
            "UNEXPECTED_ERROR",
            "An unexpected import error occurred.",
        )
        return 3

    print(
        result.model_dump_json(indent=2)
    )

    if result.failed:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
