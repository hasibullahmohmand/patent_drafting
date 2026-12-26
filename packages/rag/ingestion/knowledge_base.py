"""Assemble documents, elements and definitions from classified rows.

Why this module exists
----------------------
This is where flat spreadsheet rows become the linked knowledge-base structure that
contextual_rag will retrieve from:

    PatentDocument 1 ── * PatentElement 1 ── * ElementDefinition

Grouping uses deterministic identifiers only (see ``domain.identifiers``). Entities are never
merged by matching names, titles or reference numbers alone: an element is scoped to a
document *and* requires the same normalized reference *and* normalized name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from domain.identifiers import (
    canonical_source_file_name,
    make_definition_id,
    make_document_id,
    make_element_id,
    parse_source_file_name,
)
from domain.normalization import (
    is_blank,
    normalize_element_name,
    normalize_reference,
    normalize_text,
    parse_position_components,
    split_cooccurring_elements,
)
from domain.patent import (
    CellValue,
    ElementDefinition,
    PatentDocument,
    PatentElement,
    SourcePosition,
    SourceRowProvenance,
)
from domain.provenance import DatasetSource, ExcludedRecord, ExclusionStatus
from rag.ingestion.excel_reader import WorkbookContent
from rag.ingestion.preprocessing import ClassifiedRow, RowStatus


@dataclass(frozen=True)
class KnowledgeBase:
    source: DatasetSource
    documents: tuple[PatentDocument, ...]
    elements: tuple[PatentElement, ...]
    definitions: tuple[ElementDefinition, ...]
    excluded: tuple[ExcludedRecord, ...]


@dataclass
class _ElementAccumulator:
    element_id: str
    document_id: str
    parent_project_code: str | None
    reference: str
    reference_kind: Any
    name_normalized: str
    reference_raw_values: list[CellValue] = field(default_factory=list)
    name_variants: list[str] = field(default_factory=list)
    definition_ids: list[str] = field(default_factory=list)
    definition_texts: set[str] = field(default_factory=set)
    rows: list[int] = field(default_factory=list)


@dataclass
class _DocumentAccumulator:
    document_id: str
    source_file_name: str
    titles: list[str] = field(default_factory=list)
    element_ids: list[str] = field(default_factory=list)
    definition_count: int = 0
    cooccurring: dict[str, None] = field(default_factory=dict)
    cooccurring_lists: set[str | None] = field(default_factory=set)
    rows: list[int] = field(default_factory=list)


def _append_unique(items: list, value: Any) -> None:
    if value not in items:
        items.append(value)


def _json_cell(value: Any) -> CellValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)  # e.g. datetime cells; kept as text rather than dropped


def build_knowledge_base(workbook: WorkbookContent, classified: list[ClassifiedRow]) -> KnowledgeBase:
    definition_id_by_row: dict[int, str] = {}
    duplicates_by_row: dict[int, list[int]] = {}
    for item in classified:
        if item.status is RowStatus.DUPLICATE and item.duplicate_of_row is not None:
            duplicates_by_row.setdefault(item.duplicate_of_row, []).append(item.row.row_number)

    documents: dict[str, _DocumentAccumulator] = {}
    elements: dict[str, _ElementAccumulator] = {}
    definitions: list[ElementDefinition] = []

    for item in classified:
        if item.status is not RowStatus.ACCEPTED:
            continue
        values = item.row.values
        row_number = item.row.row_number

        source_file_name = canonical_source_file_name(str(values["source_file_name"]))
        file_parts = parse_source_file_name(source_file_name)
        document_id = make_document_id(source_file_name)
        reference = normalize_reference(values["reference"])
        name_raw = str(values["element_name"])
        name_normalized = normalize_element_name(name_raw)
        element_id = make_element_id(document_id, reference.value, name_normalized)
        definition_id = make_definition_id(item.content_key)
        definition_id_by_row[row_number] = definition_id

        title_raw = None if is_blank(values["patent_title"]) else str(values["patent_title"])
        position_raw = None if is_blank(values["source_position"]) else str(values["source_position"])
        cooc_raw = None if is_blank(values["cooccurring_elements"]) else str(values["cooccurring_elements"])
        cooc_items = split_cooccurring_elements(cooc_raw) if cooc_raw else ()
        definition_text = str(values["definition"])

        definitions.append(
            ElementDefinition(
                definition_id=definition_id,
                document_id=document_id,
                element_id=element_id,
                source_file_name=source_file_name,
                parent_project_code=file_parts.parent_project_code,
                patent_title=title_raw,
                element_reference_raw=_json_cell(values["reference"]),
                element_reference=reference.value,
                element_name_raw=name_raw,
                element_name_normalized=name_normalized,
                definition_text=definition_text,
                definition_text_normalized=normalize_text(definition_text),
                source_position=(
                    SourcePosition(raw=position_raw, components=parse_position_components(position_raw))
                    if position_raw is not None
                    else None
                ),
                cooccurring_elements_raw=cooc_raw,
                cooccurring_elements=cooc_items,
                quality_flags=item.flags,
                provenance=SourceRowProvenance(
                    workbook=workbook.workbook_file_name,
                    sheet=workbook.sheet_name,
                    row_number=row_number,
                    duplicate_row_numbers=tuple(duplicates_by_row.get(row_number, ())),
                ),
            )
        )

        document = documents.setdefault(
            document_id, _DocumentAccumulator(document_id, source_file_name)
        )
        if title_raw is not None:
            _append_unique(document.titles, title_raw)
        _append_unique(document.element_ids, element_id)
        document.definition_count += 1
        document.cooccurring.update(dict.fromkeys(cooc_items))
        document.cooccurring_lists.add(cooc_raw)
        document.rows.append(row_number)

        element = elements.setdefault(
            element_id,
            _ElementAccumulator(
                element_id=element_id,
                document_id=document_id,
                parent_project_code=file_parts.parent_project_code,
                reference=reference.value,
                reference_kind=reference.kind,
                name_normalized=name_normalized,
            ),
        )
        _append_unique(element.reference_raw_values, _json_cell(values["reference"]))
        _append_unique(element.name_variants, name_raw)
        element.definition_ids.append(definition_id)
        element.definition_texts.add(definition_text)
        element.rows.append(row_number)

    document_models = []
    for acc in documents.values():
        parts = parse_source_file_name(acc.source_file_name)
        title = acc.titles[0] if acc.titles else None
        document_models.append(
            PatentDocument(
                document_id=acc.document_id,
                source_file_name=acc.source_file_name,
                source_file_stem=parts.stem,
                parent_project_code=parts.parent_project_code,
                project_code_suffix=parts.project_code_suffix,
                document_part=parts.document_part,
                title=title,
                title_variants=tuple(acc.titles),
                title_normalized=normalize_element_name(title) if title else None,
                element_ids=tuple(acc.element_ids),
                definition_count=acc.definition_count,
                cooccurring_elements=tuple(acc.cooccurring),
                cooccurring_list_variant_count=len(acc.cooccurring_lists - {None}),
                source_workbook=workbook.workbook_file_name,
                source_row_numbers=tuple(acc.rows),
            )
        )

    element_models = [
        PatentElement(
            element_id=acc.element_id,
            document_id=acc.document_id,
            parent_project_code=acc.parent_project_code,
            reference=acc.reference,
            reference_kind=acc.reference_kind,
            reference_raw_values=tuple(acc.reference_raw_values),
            name=acc.name_variants[0],
            name_variants_raw=tuple(acc.name_variants),
            name_normalized=acc.name_normalized,
            definition_ids=tuple(acc.definition_ids),
            distinct_definition_count=len(acc.definition_texts),
            source_row_numbers=tuple(acc.rows),
        )
        for acc in elements.values()
    ]

    header = workbook.mapping.header
    excluded = []
    for item in classified:
        if item.status is RowStatus.ACCEPTED:
            continue
        raw_values = {
            header[workbook.mapping.index_by_key[key]]: _json_cell(value)
            for key, value in item.row.values.items()
        }
        raw_values.update({name: _json_cell(v) for name, v in item.row.extra_values.items()})
        excluded.append(
            ExcludedRecord(
                row_number=item.row.row_number,
                status=ExclusionStatus(item.status.value),
                reasons=item.errors or (("empty_row",) if item.status is RowStatus.EMPTY else ()),
                duplicate_of_row=item.duplicate_of_row,
                duplicate_of_definition_id=(
                    definition_id_by_row.get(item.duplicate_of_row)
                    if item.status is RowStatus.DUPLICATE and item.duplicate_of_row is not None
                    else None
                ),
                raw_values=raw_values,
            )
        )

    source = DatasetSource(
        workbook_file_name=workbook.workbook_file_name,
        workbook_sha256=workbook.sha256,
        sheet_name=workbook.sheet_name,
        header_row_number=workbook.header_row_number,
        header=header,
        unexpected_columns=tuple(workbook.mapping.unexpected_columns.values()),
        total_data_rows=len(workbook.rows),
    )
    return KnowledgeBase(
        source=source,
        documents=tuple(document_models),
        elements=tuple(element_models),
        definitions=tuple(definitions),
        excluded=tuple(excluded),
    )
