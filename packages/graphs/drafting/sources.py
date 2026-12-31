"""Case input sources for ``document_intake``: local sanitized model inputs or synthetic cases.

Only invention disclosure forms and research reports can enter the graph. Local corporate cases
are always classified ``corporate_confidential`` so external model adapters refuse them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from models.base import DataClassification
from rag.retrieval.corpus import CorpusEntry, family_key

ALLOWED_INPUT_ROLES = ("invention_disclosure_form", "research_report")
_TITLE_FIELD = re.compile(r"Buluş\s+Başlığı\s*[:|]\s*(.+)", re.IGNORECASE)


@dataclass
class CaseInput:
    case_id: str
    data_classification: DataClassification
    family_key: str | None
    documents: list[dict]  # model-input payloads: {"document_id", "role", "text", "images": [...]}
    invention_title: str | None = None
    held_out_texts: frozenset = frozenset()
    image_root: Path | None = None
    metadata: dict = field(default_factory=dict)
    leakage: dict = field(default_factory=dict)  # LeakagePolicy.to_state(): held-out families, near-duplicate IDs, audit


class CaseSource(Protocol):
    def load(self, case_id: str) -> CaseInput: ...


def _title_from_text(text: str) -> str | None:
    match = _TITLE_FIELD.search(text)
    return " ".join(match.group(1).split())[:200] if match else None


def held_out_for_family(corpus: list[CorpusEntry], fam: str | None) -> frozenset:
    return frozenset(e.definition_text_normalized for e in corpus if fam is not None and e.family_key == fam)


class LocalModelInputSource:
    """Reads ``data/processed/cases/model_inputs/<collection>_<code>/<role>__<doc>.json`` (local only)."""

    def __init__(self, cases_dir: Path, corpus: list[CorpusEntry]):
        self.cases_dir = Path(cases_dir)
        self.corpus = corpus

    def load(self, case_id: str) -> CaseInput:
        folder = self.cases_dir / "model_inputs" / case_id.replace(":", "_")
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
        fam = family_key(case_id.split(":", 1)[1])
        title = next((t for d in docs if d["role"] == "invention_disclosure_form" for t in [_title_from_text(d["text"])] if t), None)
        return CaseInput(case_id, DataClassification.CORPORATE_CONFIDENTIAL, fam, docs, title, held_out_for_family(self.corpus, fam),
                         image_root=self.cases_dir)


class InMemoryCaseSource:
    """Synthetic or explicitly authorized public cases supplied in memory."""

    def __init__(self, cases: dict[str, CaseInput]):
        self.cases = cases

    def load(self, case_id: str) -> CaseInput:
        return self.cases[case_id]
