"""Data quality report for the ingested patent knowledge base.

Why this module exists
----------------------
Researchers need evidence of what the cleaning did: how many rows were dropped and why,
how many distinct definitions each element has, and whether every input row is accounted
for. The report is computed only from the written outputs plus the input description
(``DatasetSource``), so it can be regenerated and audited independently of the pipeline.

The report contains no timestamps or absolute paths, so it is reproducible byte for byte.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from domain.patent import KNOWLEDGE_BASE_SCHEMA_VERSION, ElementDefinition, PatentDocument, PatentElement
from domain.provenance import DatasetSource, ExcludedRecord, ExclusionStatus
from evaluation.integrity import check_referential_integrity

QUALITY_REPORT_FILE = "data_quality_report.json"
REPORT_VERSION = "1.0"
MAX_LISTED = 50

ModelT = TypeVar("ModelT", bound=BaseModel)


def _read_jsonl(path: Path, model: type[ModelT]) -> list[ModelT]:
    with path.open("r", encoding="utf-8") as handle:
        return [model.model_validate_json(line) for line in handle if line.strip()]


def load_outputs(
    output_dir: Path,
) -> tuple[list[PatentDocument], list[PatentElement], list[ElementDefinition], list[ExcludedRecord]]:
    """Load and schema-validate the four JSONL output files."""
    output_dir = Path(output_dir)
    return (
        _read_jsonl(output_dir / "patents.jsonl", PatentDocument),
        _read_jsonl(output_dir / "elements.jsonl", PatentElement),
        _read_jsonl(output_dir / "definitions.jsonl", ElementDefinition),
        _read_jsonl(output_dir / "excluded_records.jsonl", ExcludedRecord),
    )


def _record_accounting(
    source: DatasetSource, definitions: Sequence[ElementDefinition], excluded: Sequence[ExcludedRecord]
) -> dict[str, Any]:
    by_status = defaultdict(list)
    for record in excluded:
        by_status[record.status].append(record)
    first_row = source.header_row_number + 1
    expected_rows = set(range(first_row, first_row + source.total_data_rows))
    accepted_rows = [d.provenance.row_number for d in definitions]
    excluded_rows = [r.row_number for r in excluded]
    seen = accepted_rows + excluded_rows
    accounted = len(seen) == len(set(seen)) and set(seen) == expected_rows

    empty = by_status[ExclusionStatus.EMPTY]
    invalid = by_status[ExclusionStatus.INVALID]
    duplicate = by_status[ExclusionStatus.DUPLICATE]
    return {
        "total_data_rows": source.total_data_rows,
        "empty_rows": len(empty),
        "non_empty_rows": source.total_data_rows - len(empty),
        "valid_rows": len(definitions) + len(duplicate),
        "invalid_rows": len(invalid),
        "duplicate_rows_excluded": len(duplicate),
        "accepted_definitions": len(definitions),
        "all_records_accounted_for": accounted,
        "accounting_formula": "total_data_rows = accepted_definitions + duplicate_rows_excluded"
        " + invalid_rows + empty_rows",
        "missing_row_numbers": sorted(expected_rows - set(seen))[:MAX_LISTED],
        "empty_row_numbers": sorted(r.row_number for r in empty)[:MAX_LISTED],
        "invalid_records": [
            {"row_number": r.row_number, "reasons": list(r.reasons), "raw_values": r.raw_values}
            for r in sorted(invalid, key=lambda r: r.row_number)
        ][:MAX_LISTED],
    }


def _missing_fields(definitions: Sequence[ElementDefinition], excluded: Sequence[ExcludedRecord]) -> dict[str, Any]:
    required = Counter(
        reason.split(":", 1)[1]
        for r in excluded
        if r.status is ExclusionStatus.INVALID
        for reason in r.reasons
        if reason.startswith("missing_required_field:")
    )
    optional = Counter(
        flag.split(":", 1)[1]
        for d in definitions
        for flag in d.quality_flags
        if flag.startswith("missing_optional_field:")
    )
    return {
        "missing_definitions": required.get("definition", 0),
        "missing_required_fields_in_invalid_rows": dict(sorted(required.items())),
        "missing_optional_fields_in_accepted_rows": dict(sorted(optional.items())),
    }


def _duplicates(definitions: Sequence[ElementDefinition], excluded: Sequence[ExcludedRecord]) -> dict[str, Any]:
    groups = [d for d in definitions if d.provenance.duplicate_row_numbers]
    invalid_dups = [r for r in excluded if r.status is ExclusionStatus.INVALID and r.duplicate_of_row]
    excluded_dups = sum(len(d.provenance.duplicate_row_numbers) for d in groups)
    return {
        "exact_duplicate_rows_excluded": excluded_dups,
        "exact_duplicate_rows_among_invalid_rows": len(invalid_dups),
        "exact_duplicate_rows_total": excluded_dups + len(invalid_dups),
        "definitions_with_duplicates": len(groups),
        "max_copies_of_one_row": max((1 + len(d.provenance.duplicate_row_numbers) for d in groups), default=0),
        "duplicate_groups": [
            {
                "definition_id": d.definition_id,
                "kept_row": d.provenance.row_number,
                "duplicate_rows": list(d.provenance.duplicate_row_numbers),
            }
            for d in groups
        ][:MAX_LISTED],
    }


def _entities(
    documents: Sequence[PatentDocument],
    elements: Sequence[PatentElement],
    definitions: Sequence[ElementDefinition],
) -> dict[str, Any]:
    codes = Counter(d.parent_project_code for d in documents if d.parent_project_code)
    titles = Counter(d.title for d in documents if d.title)
    docs_per_name: dict[str, set[str]] = defaultdict(set)
    for e in elements:
        docs_per_name[e.name_normalized].add(e.document_id)
    distinct_counts = Counter(e.distinct_definition_count for e in elements)
    return {
        "unique_source_documents": len(documents),
        "unique_parent_project_codes": len(codes),
        "documents_without_parent_project_code": sorted(
            d.source_file_name for d in documents if not d.parent_project_code
        ),
        "documents_with_project_code_suffix": sorted(
            d.source_file_name for d in documents if d.project_code_suffix
        ),
        "parent_project_codes_with_multiple_documents": dict(
            sorted((c, n) for c, n in codes.items() if n > 1)
        ),
        "unique_patent_titles": len(titles),
        "patent_titles_shared_by_multiple_documents": sum(1 for n in titles.values() if n > 1),
        "unique_raw_element_names": len({d.element_name_raw for d in definitions}),
        "unique_normalized_element_names": len({d.element_name_normalized for d in definitions}),
        "unique_document_element_groups": len(elements),
        "normalized_element_names_in_multiple_documents": sum(1 for s in docs_per_name.values() if len(s) > 1),
        "elements_with_multiple_definition_rows": sum(1 for e in elements if len(e.definition_ids) > 1),
        "elements_with_multiple_distinct_definitions": sum(1 for e in elements if e.distinct_definition_count > 1),
        "max_distinct_definitions_per_element": max(distinct_counts, default=0),
        "distinct_definitions_per_element_distribution": {
            str(k): distinct_counts[k] for k in sorted(distinct_counts)
        },
        "reference_kinds": dict(sorted(Counter(e.reference_kind for e in elements).items())),
    }


def _identity_diagnostics(
    documents: Sequence[PatentDocument],
    elements: Sequence[PatentElement],
    definitions: Sequence[ElementDefinition],
) -> dict[str, Any]:
    """Situations that are kept as-is (never auto-merged) but deserve expert attention."""
    file_by_doc = {d.document_id: d.source_file_name for d in documents}
    names_by_ref: dict[tuple[str, str], set[str]] = defaultdict(set)
    refs_by_name: dict[tuple[str, str], set[str]] = defaultdict(set)
    for e in elements:
        names_by_ref[(e.document_id, e.reference)].add(e.name_normalized)
        refs_by_name[(e.document_id, e.name_normalized)].add(e.reference)

    texts_by_element: dict[str, set[str]] = defaultdict(set)
    normalized_by_element: dict[str, set[str]] = defaultdict(set)
    for d in definitions:
        texts_by_element[d.element_id].add(d.definition_text)
        normalized_by_element[d.element_id].add(d.definition_text_normalized)

    return {
        "same_reference_with_multiple_names_in_document": [
            {"source_file_name": file_by_doc[doc], "reference": ref, "names": sorted(names)}
            for (doc, ref), names in sorted(names_by_ref.items())
            if len(names) > 1
        ],
        "same_name_with_multiple_references_in_document": [
            {"source_file_name": file_by_doc[doc], "name": name, "references": sorted(refs)}
            for (doc, name), refs in sorted(refs_by_name.items())
            if len(refs) > 1
        ],
        "elements_with_multiple_raw_name_spellings": sum(1 for e in elements if len(e.name_variants_raw) > 1),
        "elements_with_definitions_differing_only_in_whitespace": sum(
            1 for eid, texts in texts_by_element.items() if len(normalized_by_element[eid]) < len(texts)
        ),
        "documents_with_multiple_cooccurrence_lists": sorted(
            d.source_file_name for d in documents if d.cooccurring_list_variant_count > 1
        ),
        "documents_with_multiple_titles": sorted(d.source_file_name for d in documents if len(d.title_variants) > 1),
    }


def build_quality_report(
    source: DatasetSource,
    documents: Sequence[PatentDocument],
    elements: Sequence[PatentElement],
    definitions: Sequence[ElementDefinition],
    excluded: Sequence[ExcludedRecord],
) -> dict[str, Any]:
    return {
        "report_version": REPORT_VERSION,
        "knowledge_base_schema_version": KNOWLEDGE_BASE_SCHEMA_VERSION,
        "input": source.model_dump(mode="json"),
        "record_accounting": _record_accounting(source, definitions, excluded),
        "missing_fields": _missing_fields(definitions, excluded),
        "exact_duplicates": _duplicates(definitions, excluded),
        "entities": _entities(documents, elements, definitions),
        "quality_flags": dict(sorted(Counter(f for d in definitions for f in d.quality_flags).items())),
        "identity_diagnostics": _identity_diagnostics(documents, elements, definitions),
        "referential_integrity": check_referential_integrity(documents, elements, definitions, excluded),
    }
