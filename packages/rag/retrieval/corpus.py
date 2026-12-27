"""Retrieval corpus built from the Phase 1 knowledge base (definitions.jsonl).

Why this module exists
----------------------
Every retrieval method must index *the same* content so that method and query-variant
comparisons are fair. This module defines that content once. Original definition text is never
modified; the indexed string is composed from it and stored separately.

Indexed content (``INDEX_FIELDS_VERSION``): ``"<element name>: <definition text>"``. Patent titles
and co-occurrence lists are deliberately *not* indexed, so that adding them to a query (ablation
variants B and E) measures query-side context only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

INDEX_FIELDS_VERSION = "name+definition.v1"
_BASE_CODE = re.compile(r"P\d{4}")


@dataclass(frozen=True)
class CorpusEntry:
    definition_id: str
    element_id: str
    document_id: str
    parent_project_code: str | None
    family_key: str | None
    element_name: str
    element_name_normalized: str
    definition_text: str
    definition_text_normalized: str
    patent_title: str | None
    cooccurring_elements: tuple[str, ...]

    @property
    def index_text(self) -> str:
        return f"{self.element_name}: {self.definition_text}"


def family_key(project_code: str | None) -> str | None:
    """Patent-family proxy: the numeric project code without suffix/part (P9224A2 -> P9224)."""
    if not project_code:
        return None
    match = _BASE_CODE.match(project_code)
    return match.group(0) if match else project_code


def load_corpus(definitions_path: Path) -> list[CorpusEntry]:
    entries = []
    with Path(definitions_path).open(encoding="utf-8") as handle:
        for line in handle:
            d = json.loads(line)
            entries.append(
                CorpusEntry(
                    definition_id=d["definition_id"],
                    element_id=d["element_id"],
                    document_id=d["document_id"],
                    parent_project_code=d["parent_project_code"],
                    family_key=family_key(d["parent_project_code"]),
                    element_name=d["element_name_raw"],
                    element_name_normalized=d["element_name_normalized"],
                    definition_text=d["definition_text"],
                    definition_text_normalized=d["definition_text_normalized"],
                    patent_title=d["patent_title"],
                    cooccurring_elements=tuple(d["cooccurring_elements"]),
                )
            )
    return entries
