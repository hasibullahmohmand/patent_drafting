"""Profile token lengths without exporting corporate source text."""

import argparse
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path

from patent_api.config import load_database_settings
from patent_api.embedding_cli import DEFAULT_EMBEDDING_MODEL, create_embedding_provider
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)

from packages.domain.enums import SearchRepresentationType

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "storage/models/profiles"

PAGE_SIZE = 256

TOKEN_LIMITS = (
    32,
    64,
    128,
    256,
    512,
    768,
    1024,
    2048,
    4096,
    8192,
)


def percentile(values, fraction):
    ordered = sorted(values)

    index = max(
        0,
        math.ceil(len(ordered) * fraction) - 1,
    )

    return ordered[index]


def summarize(lengths):
    if not lengths:
        raise RuntimeError("No representations found.")

    return {
        "count": len(lengths),
        "minimum": min(lengths),
        "maximum": max(lengths),
        "mean": statistics.mean(lengths),
        "median": statistics.median(lengths),
        "p90": percentile(lengths, 0.90),
        "p95": percentile(lengths, 0.95),
        "p99": percentile(lengths, 0.99),
        "above_limits": {
            str(limit): sum(length > limit for length in lengths) for limit in TOKEN_LIMITS
        },
    }


def profile_representation_type(
    repository,
    provider,
    import_id,
    representation_type,
):
    expected_count = repository.count_search_representations(
        import_id,
        representation_type=representation_type,
    )

    after_id = 0
    lengths = []

    while True:
        rows = repository.list_search_representations(
            import_id,
            representation_type=representation_type,
            after_id=after_id,
            limit=PAGE_SIZE,
        )

        if not rows:
            break

        texts = tuple(row.search_text for row in rows)

        counts = provider.count_tokens(
            texts,
            purpose="document",
        )

        lengths.extend(counts)

        last_id = rows[-1].id

        if last_id is None or last_id <= after_id:
            raise RuntimeError("Invalid pagination cursor.")

        after_id = last_id

    if len(lengths) != expected_count:
        raise RuntimeError("Representation coverage mismatch.")

    return lengths


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--import-id",
        type=int,
        required=True,
    )

    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)

    args = parser.parse_args()

    if args.import_id <= 0:
        parser.error("Import ID must be positive.")

    provider = create_embedding_provider(model=args.model)
    config = provider.config

    settings = load_database_settings(ROOT / ".env")

    factory = PostgresSourceUnitOfWorkFactory(settings)

    results = {}
    all_lengths = []

    with factory.snapshot() as uow:
        repository = uow.corporate_repository

        for representation_type in SearchRepresentationType:
            lengths = profile_representation_type(
                repository,
                provider,
                args.import_id,
                representation_type,
            )

            summary = summarize(lengths)

            results[representation_type.value] = summary

            all_lengths.extend(lengths)

            print(
                f"Representation {representation_type.value}: "
                f"count={summary['count']}, "
                f"mean={summary['mean']:.2f}, "
                f"p95={summary['p95']}, "
                f"p99={summary['p99']}, "
                f"max={summary['maximum']}, "
                f"above512={summary['above_limits']['512']}",
                flush=True,
            )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_import_id": args.import_id,
        "representation_version": "1",
        "normalization_version": "1",
        "quality_rule_version": "1",
        "context_version": "1",
        "model_id": config.model_id,
        "config_fingerprint": config.fingerprint,
        "artifact_fingerprint": provider.artifact_fingerprint,
        "representations": results,
        "combined": summarize(all_lengths),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    output_path = OUTPUT_DIR / f"corpus_tokens_{timestamp}.json"

    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nCombined statistics:")

    print(
        json.dumps(
            report["combined"],
            indent=2,
        )
    )

    print("\nReport:", output_path)
    print("CORPUS TOKEN PROFILE COMPLETED")


if __name__ == "__main__":
    main()
