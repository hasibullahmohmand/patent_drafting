"""End-to-end ingestion: workbook -> classified rows -> knowledge base -> JSONL files.

Why this module exists
----------------------
It is the single programmatic entry point that later phases (and tests) call, independent of
the command line. It performs no retrieval indexing; it only produces clean, linked records.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.ingestion.excel_reader import read_workbook
from rag.ingestion.jsonl_io import write_jsonl
from rag.ingestion.knowledge_base import KnowledgeBase, build_knowledge_base
from rag.ingestion.preprocessing import classify_rows

PATENTS_FILE = "patents.jsonl"
ELEMENTS_FILE = "elements.jsonl"
DEFINITIONS_FILE = "definitions.jsonl"
EXCLUDED_FILE = "excluded_records.jsonl"


@dataclass(frozen=True)
class IngestionResult:
    knowledge_base: KnowledgeBase
    output_files: dict[str, Path]


def ingest_workbook(input_path: Path, sheet_name: str | None = None) -> KnowledgeBase:
    workbook = read_workbook(Path(input_path), sheet_name=sheet_name)
    return build_knowledge_base(workbook, classify_rows(workbook.rows))


def write_knowledge_base(kb: KnowledgeBase, output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "patents": output_dir / PATENTS_FILE,
        "elements": output_dir / ELEMENTS_FILE,
        "definitions": output_dir / DEFINITIONS_FILE,
        "excluded_records": output_dir / EXCLUDED_FILE,
    }
    write_jsonl(files["patents"], kb.documents)
    write_jsonl(files["elements"], kb.elements)
    write_jsonl(files["definitions"], kb.definitions)
    write_jsonl(files["excluded_records"], kb.excluded)
    return files


def run_ingestion(input_path: Path, output_dir: Path, sheet_name: str | None = None) -> IngestionResult:
    kb = ingest_workbook(input_path, sheet_name)
    return IngestionResult(kb, write_knowledge_base(kb, output_dir))
