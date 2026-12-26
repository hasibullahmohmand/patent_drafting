"""Referential-integrity checks for the knowledge base.

Why this module exists
----------------------
contextual_rag will retrieve definitions and then expand them with element- and patent-level
context. That only works if every foreign key resolves and every back-reference agrees.
These checks run on the models re-loaded from the written JSONL files, so they validate
what is actually on disk. Each check reports a violation count and a few examples.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from domain.patent import ElementDefinition, PatentDocument, PatentElement
from domain.provenance import ExcludedRecord, ExclusionStatus

MAX_EXAMPLES = 10


class _Checks:
    def __init__(self) -> None:
        self.results: dict[str, dict[str, Any]] = {}

    def add(self, name: str, violations: Iterable[Any]) -> None:
        items = list(violations)
        self.results[name] = {"violations": len(items), "examples": items[:MAX_EXAMPLES]}


def _duplicated(ids: Iterable[str]) -> list[str]:
    return sorted(i for i, n in Counter(ids).items() if n > 1)


def check_referential_integrity(
    documents: Sequence[PatentDocument],
    elements: Sequence[PatentElement],
    definitions: Sequence[ElementDefinition],
    excluded: Sequence[ExcludedRecord] = (),
) -> dict[str, Any]:
    checks = _Checks()
    doc_by_id = {d.document_id: d for d in documents}
    el_by_id = {e.element_id: e for e in elements}
    def_by_id = {d.definition_id: d for d in definitions}

    checks.add("unique_document_ids", _duplicated(d.document_id for d in documents))
    checks.add("unique_element_ids", _duplicated(e.element_id for e in elements))
    checks.add("unique_definition_ids", _duplicated(d.definition_id for d in definitions))

    checks.add(
        "definition_document_exists",
        [d.definition_id for d in definitions if d.document_id not in doc_by_id],
    )
    checks.add(
        "definition_element_exists",
        [d.definition_id for d in definitions if d.element_id not in el_by_id],
    )
    checks.add(
        "definition_element_same_document",
        [
            d.definition_id
            for d in definitions
            if d.element_id in el_by_id and el_by_id[d.element_id].document_id != d.document_id
        ],
    )
    checks.add(
        "definition_matches_element_key",
        [
            d.definition_id
            for d in definitions
            if d.element_id in el_by_id
            and (
                el_by_id[d.element_id].reference != d.element_reference
                or el_by_id[d.element_id].name_normalized != d.element_name_normalized
            )
        ],
    )
    checks.add(
        "definition_matches_document_metadata",
        [
            d.definition_id
            for d in definitions
            if d.document_id in doc_by_id
            and (
                doc_by_id[d.document_id].source_file_name != d.source_file_name
                or doc_by_id[d.document_id].parent_project_code != d.parent_project_code
            )
        ],
    )
    checks.add(
        "element_document_exists",
        [e.element_id for e in elements if e.document_id not in doc_by_id],
    )

    defs_by_element: dict[str, list[str]] = {}
    for d in definitions:
        defs_by_element.setdefault(d.element_id, []).append(d.definition_id)
    checks.add(
        "element_definition_ids_consistent",
        [
            e.element_id
            for e in elements
            if sorted(e.definition_ids) != sorted(defs_by_element.get(e.element_id, []))
        ],
    )
    checks.add("element_has_definition", [e.element_id for e in elements if not e.definition_ids])

    elements_by_doc: dict[str, list[str]] = {}
    for e in elements:
        elements_by_doc.setdefault(e.document_id, []).append(e.element_id)
    defs_per_doc = Counter(d.document_id for d in definitions)
    checks.add(
        "document_element_ids_consistent",
        [
            doc.document_id
            for doc in documents
            if sorted(doc.element_ids) != sorted(elements_by_doc.get(doc.document_id, []))
        ],
    )
    checks.add(
        "document_definition_count_consistent",
        [doc.document_id for doc in documents if doc.definition_count != defs_per_doc[doc.document_id]],
    )
    checks.add("document_has_element", [doc.document_id for doc in documents if not doc.element_ids])

    duplicates = [r for r in excluded if r.status is ExclusionStatus.DUPLICATE]
    checks.add(
        "duplicate_points_to_existing_definition",
        [r.row_number for r in duplicates if r.duplicate_of_definition_id not in def_by_id],
    )
    expected_dup_rows: dict[str, list[int]] = {}
    for r in duplicates:
        if r.duplicate_of_definition_id:
            expected_dup_rows.setdefault(r.duplicate_of_definition_id, []).append(r.row_number)
    checks.add(
        "duplicate_provenance_consistent",
        [
            d.definition_id
            for d in definitions
            if sorted(d.provenance.duplicate_row_numbers) != sorted(expected_dup_rows.get(d.definition_id, []))
        ],
    )

    total = sum(c["violations"] for c in checks.results.values())
    return {"passed": total == 0, "total_violations": total, "checks": checks.results}
