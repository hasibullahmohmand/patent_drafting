# Phase 1: Data Preparation and Knowledge Base Foundation

Phase 1 turns the corporate element-definition spreadsheet into clean, linked JSONL records.
These records are what the future `contextual_rag` step of the drafting workflow will
retrieve from:

```
document_intake → invention_analysis → suggest_elements → review_elements → contextual_rag → …
```

Phase 1 does **not** include retrieval indexes, embeddings, LLMs or workflows.

## 1. Architecture and design decisions

| Package | Module | Why it exists |
| --- | --- | --- |
| `packages/domain` | `normalization.py` | Defines one shared, conservative way to normalize Turkish text and references, so that ingestion and later research-report analysis compare names the same way. |
| | `identifiers.py` | Builds deterministic SHA-256 identifiers and parses source file names into parent project codes. The same input always produces the same IDs. |
| | `patent.py` | Holds the typed, immutable Pydantic models `PatentDocument`, `PatentElement` and `ElementDefinition`, plus `SourcePosition` and `SourceRowProvenance`. These models are the contract for every later phase. |
| | `provenance.py` | Holds `ExcludedRecord` and `DatasetSource`, which prove that no input row was silently dropped. |
| `packages/rag/ingestion` | `schema.py` | Defines the expected column contract and validates the header by column name, not by position. |
| | `excel_reader.py` | Loads the XLSX read-only with openpyxl and records the input file's SHA-256. |
| | `preprocessing.py` | Applies the cleaning rules (empty, invalid, duplicate, accepted) and attaches quality flags. |
| | `knowledge_base.py` | Assembles rows into the linked document → element → definition structure. |
| | `jsonl_io.py` | Writes deterministic UTF-8 JSONL. Each file is written to a temporary path and then renamed. |
| | `pipeline.py` | Programmatic entry point that runs the steps in order: read → classify → build → write. |
| | `cli.py`, `__main__.py` | Command-line entry point (`python -m rag.ingestion`). This is the only place where ingestion and evaluation are wired together. |
| `packages/evaluation` | `integrity.py` | Checks referential integrity: every foreign key and back-reference must agree. |
| | `data_quality.py` | Builds the JSON quality report from the written outputs. |

Key decisions:

- **Dependency direction.** `rag` and `evaluation` both depend on `domain`, and `evaluation` does not import `rag`. The quality report is computed by re-reading the JSONL files from disk, so it audits what was actually written.
- **Dependencies.** Only `openpyxl` (XLSX reading) and `pydantic` (typed validation, already the natural choice for the planned FastAPI API) are needed. `pytest` is a dev dependency.
- **Python packages.** The existing `packages/` layout is kept. `domain`, `rag` and `evaluation` are top-level import packages, declared in `packages/pyproject.toml` as the distribution `patent-core`.

## 2. Domain model

```
PatentDocument (1) ──< PatentElement (1) ──< ElementDefinition
   one File Name        document-local          one accepted row
```

- **PatentDocument** is one value of `File Name`; its ID is a hash of that exact name. It stores `parent_project_code` (`P9002`), `project_code_suffix` (`A2` in `P9004A2_1_…`) and `document_part` (`1`). Several documents can share one parent project code, so the code is metadata and is never used as identity.
- **PatentElement** is identified by document + normalized reference + normalized name. References are local to their document, and the same name can mean different things in different patents, so elements are never shared across documents. Raw spellings (`gövde`, `Gövde`) and raw reference values (`"10"`, `10`) are kept as variants.
- **ElementDefinition** is the retrieval unit. Its ID is a hash of the row's full raw cell text, so exact duplicate rows get the same ID and any difference produces a distinct definition. Every definition carries its patent- and element-level context directly, so it can be indexed without joins.

## 3. Input schema

The input is the first sheet (or the sheet given with `--sheet`), with the header in row 1. Columns are matched by name; matching ignores Unicode form, whitespace and Turkish case.

| Column | Key | Blank value |
| --- | --- | --- |
| Unsur Referansı | `reference` | row is invalid |
| Unsur İsmi | `element_name` | row is invalid |
| Tanım | `definition` | row is invalid |
| Konum | `source_position` | row accepted, flagged |
| Tarifname Başlığı | `patent_title` | row accepted, flagged |
| File Name | `source_file_name` | row is invalid |
| Tarifnamede Geçen Tüm Unsurlar | `cooccurring_elements` | row accepted, flagged |

If a column is missing or duplicated, the run fails with exit code 2. Extra columns are reported, and their values are kept in the row content.

## 4. Output schema (`data/processed/`)

| File | One line per | Main fields |
| --- | --- | --- |
| `patents.jsonl` | source document | `document_id`, `source_file_name`, `source_file_stem`, `parent_project_code`, `project_code_suffix`, `document_part`, `title`, `title_variants`, `title_normalized`, `element_ids`, `definition_count`, `cooccurring_elements` (union in first-seen order), `cooccurring_list_variant_count`, `source_workbook`, `source_row_numbers` |
| `elements.jsonl` | document-local element | `element_id`, `document_id`, `parent_project_code`, `reference`, `reference_kind`, `reference_raw_values`, `name`, `name_variants_raw`, `name_normalized`, `definition_ids`, `distinct_definition_count`, `source_row_numbers` |
| `definitions.jsonl` | accepted row | `definition_id`, `document_id`, `element_id`, `source_file_name`, `parent_project_code`, `patent_title`, `element_reference_raw`, `element_reference`, `element_name_raw`, `element_name_normalized`, `definition_text` (original), `definition_text_normalized`, `source_position {raw, components}`, `cooccurring_elements_raw`, `cooccurring_elements`, `quality_flags`, `provenance {workbook, sheet, row_number, duplicate_row_numbers}` |
| `excluded_records.jsonl` | row not ingested | `row_number`, `status` (`empty`/`invalid`/`duplicate`), `reasons`, `duplicate_of_row`, `duplicate_of_definition_id`, `raw_values` |
| `data_quality_report.json` | — | record accounting, missing fields, duplicates, entity statistics, quality flags, identity diagnostics, referential integrity |

Every record carries `schema_version` (currently `1.0`). The models reject unknown fields, so a future field such as an embedding ID or research-report link must be added deliberately, with a version bump.

## 5. Data cleaning rules

Each row gets exactly one status, assigned in this order:

1. `empty`: every cell is blank.
2. `invalid`: a required value (reference, element name, definition or file name) is blank or whitespace-only.
3. `duplicate`: the row has the same cell text as an earlier accepted row. A number stored as a number (`10`) counts as equal to the same number stored as text (`"10"`); nothing else is normalized for this comparison.
4. `accepted`: the row becomes an `ElementDefinition`.

Normalization is always stored next to the raw value, never instead of it:

- **Element names:** NFC, whitespace collapsed, then Turkish lower-case (`I→ı`, `İ→i`).
- **References:** integers become decimal strings, and integral floats become integers (flagged). Text is NFC- and whitespace-normalized. Case (`Vc` ≠ `VC`) and leading zeros are kept.
- **Definitions:** `definition_text` is byte-for-byte the cell text. `definition_text_normalized` only applies NFC and whitespace normalization.
- **Konum:** kept verbatim. `"(6, 0)"` is parsed into opaque indices `[6, 0]`. These are positions inside the source document, **not** spatial or 3D coordinates.
- **Co-occurring elements:** the comma-separated list is kept raw, and also split into a list in its original order. These are elements mentioned in the same document, not necessarily direct technical relationships.
- **File names:** only NFC normalization and an outer trim are applied. Internal spacing is part of the identity.

Never done: fuzzy merging, semantic de-duplication, paraphrasing, or merging entities by name, title or reference number alone. Cases that need an expert's attention are listed under `identity_diagnostics` in the report and left unchanged.

## 6. Provenance

- `DatasetSource` records the workbook file name, SHA-256, sheet, header and row count. No local paths are stored.
- Each definition records its workbook, sheet and Excel row number. It also lists the rows of any duplicates that were collapsed into it.
- Each excluded row keeps its raw values and the reason it was excluded.
- The report checks that accepted rows plus excluded rows equal all data rows, with no overlaps and no gaps.
- Outputs contain no timestamps, so repeated runs over the same input are byte-identical.

## 7. Running

From PowerShell in the repository root (Python 3.11 or later):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".\packages[dev]"
.\.venv\Scripts\python -m rag.ingestion --input "data\raw\<workbook>.xlsx" --output-dir data\processed
```

Optional arguments: `--sheet NAME` and `--report PATH`. The exit code is 0 on success, 1 if accounting or integrity fails, and 2 if the input is missing or the schema is invalid.

## 8. Tests

```powershell
.\.venv\Scripts\python -m pytest packages
```

The tests in `packages/tests/` build synthetic Turkish workbooks at test time; no real data is used. They cover:

- schema validation (missing, duplicated, reordered and extra columns);
- Turkish I/İ handling and Unicode normalization;
- numeric and textual references;
- multiple definitions per element;
- identical names in different patents;
- exact duplicates and their provenance;
- missing and empty values;
- deterministic IDs and preservation of original text;
- JSONL and UTF-8 validity;
- referential integrity, including detection of a deliberately broken record;
- byte-identical repeated runs, an unmodified input file, and the CLI.

## 9. Verification results (real dataset, 2026-12-26)

Input: 1 sheet, 9,134 data rows, header exactly as expected, no extra columns.

| Metric | Value |
| --- | --- |
| Total data rows | 9,134 |
| Empty rows | 1 |
| Non-empty rows | 9,133 |
| Invalid rows (missing definition) | 2 |
| Exact duplicate rows excluded | 97 (97 groups, at most 2 copies each) |
| Accepted definitions | 9,034 |
| All rows accounted for | yes |
| Source documents | 340 |
| Parent project codes | 318 (7 documents carry a suffix such as `A`/`A2`) |
| Unique patent titles | 281 (38 titles shared by several documents) |
| Unique raw / normalized element names | 2,493 / 2,450 |
| Document-element groups | 5,687 |
| Elements with more than one distinct definition | 1,749 (maximum 15) |
| Normalized names occurring in more than one document | 592 |
| Referential integrity | passed (0 violations across 16 checks) |

The earlier preliminary figures (about 9,133 non-empty records, 340 documents, 318 parent codes, duplicates and missing definitions) are confirmed. Additional findings, kept as-is and reported for expert review:

- In one document, one reference has two different names.
- In three documents, one name has two references.
- Five documents have more than one co-occurrence list.
- Sixteen definitions and four names contain irregular whitespace.
- Twenty-one rows belong to a file name containing an internal double space. It is preserved verbatim.

Two further checks were run: every accepted definition was compared against its source cells (0 mismatches), and the input file's SHA-256 was the same before and after ingestion.

## 10. Limitations and assumptions

- The parent project code is assumed to be the leading letters plus digits (`P9004` in the synthetic example `P9004A2_1_…`). The letter suffix (`A2`) is kept separately, because it may also denote a distinct project; an expert should confirm this.
- Turkish lower-casing is applied to every name, so Latin acronyms are lower-cased the Turkish way (`IMU → ımu`). This only affects lookup keys, never stored raw text.
- An element whose name or reference differs between rows becomes a separate element. This is deliberate, because such differences are not reconciled automatically.
- Only `.xlsx`/`.xlsm` input is supported (openpyxl). The header must be in row 1.

## 11. Future integration with contextual_rag

- `definitions.jsonl` is the retrieval corpus. The text to index can be composed from `element_name_raw`, `definition_text`, `patent_title` and `cooccurring_elements`, with `document_id`, `element_id` and `parent_project_code` used as filters and grouping keys.
- Deterministic IDs let embeddings, BM25 indexes and relevance labels be stored separately and joined back, which supports comparisons between embedding models and ablation studies.
- `PatentElement.definition_ids` and `PatentDocument.element_ids` allow a retrieved definition to be expanded to its element and patent context.
- The quality flags and identity diagnostics can be used to exclude or weight records during retrieval evaluation.
