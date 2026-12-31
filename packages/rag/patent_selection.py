"""First search stage: which corporate patents resemble the whole invention?

The approved element list is compared with the element lists of the patents. On our 17 reports
the first ten patents then hold 72% of the elements that the filed patent needed and the corpus
has, the first five 58%; with title and summary in the query it was 65% and 54%.
BM25 is used alone because dense search did not improve this stage in our own measurement.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

import bm25s

from packages.ingestion.normalization import normalize_search_key
from packages.rag.tokenizer import tokenize

SELECTED_PATENTS = 10
# Enough for the expert to choose from.
LISTED_PATENTS = 20
# An underscore usually follows the code in file names, so a plain word boundary misses it.
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])P\d{4}(?!\d)", re.IGNORECASE)
_SAME_PATENT_OVERLAP = 0.5
_DISTINCTIVE_TITLE_WORDS = 3


@dataclass(slots=True)
class CorporatePatent:
    file_name: str
    title: str
    element_names: dict[str, None] = field(default_factory=dict)
    definitions: set[str] = field(default_factory=set)

    @property
    def code(self) -> str:
        found = _CODE_RE.search(self.file_name)
        return found.group(0).upper() if found else PurePath(self.file_name).stem.upper()


@dataclass(frozen=True, slots=True)
class SelectedPatent:
    file_name: str
    title: str
    rank: int
    score: float
    element_names: tuple[str, ...] = ()


class PatentIndex:
    """The corporate patents as whole documents: title and element names."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        by_file: dict[str, CorporatePatent] = {}
        for row in rows:
            name = str(row["source_file_name"])
            patent = by_file.setdefault(
                name, CorporatePatent(name, str(row["patent_title"] or "").strip())
            )
            patent.element_names[str(row["element_name"])] = None
            patent.definitions.add(normalize_search_key(str(row["definition"])) or "")
        self.patents = tuple(by_file.values())
        self._engine = bm25s.BM25(method="lucene", idf_method="lucene", backend="numpy")
        if self.patents:
            documents = [list(tokenize(", ".join(p.element_names))) or ["-"] for p in self.patents]
            self._engine.index(documents, show_progress=False)

    def same_invention(
        self, *, title: str, references: Iterable[str] = (), known_patent: str = ""
    ) -> frozenset[str]:
        """Files that describe this very invention, including copies under another name.

        An invention that is already in the corpus would find its own finished definitions,
        so a test on it would only measure copying.
        """
        codes = {m.upper() for text in references for m in _CODE_RE.findall(text)}
        wanted = known_patent.strip().upper()
        if wanted:
            codes |= {m.upper() for m in _CODE_RE.findall(wanted)} or {PurePath(wanted).stem}
        title_key = normalize_search_key(title) or ""
        distinctive = len(title_key.split()) >= _DISTINCTIVE_TITLE_WORDS
        own = [
            p
            for p in self.patents
            if p.code in codes
            or (distinctive and (normalize_search_key(p.title) or "") == title_key)
        ]
        found = {p.file_name for p in own}
        for patent in self.patents:
            if patent.file_name not in found and any(
                len(patent.definitions & o.definitions)
                >= _SAME_PATENT_OVERLAP * min(len(patent.definitions), len(o.definitions))
                for o in own
            ):
                found.add(patent.file_name)
        return frozenset(found)

    def select(
        self, query: str, *, exclude: frozenset[str] = frozenset(), count: int = SELECTED_PATENTS
    ) -> tuple[SelectedPatent, ...]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self.patents:
            return ()
        scores = self._engine.get_scores(terms)
        ranked = sorted(
            (
                (float(score), patent)
                for score, patent in zip(scores, self.patents, strict=True)
                if score > 0 and patent.file_name not in exclude
            ),
            key=lambda item: (-item[0], item[1].file_name),
        )
        return tuple(
            SelectedPatent(p.file_name, p.title, rank, round(score, 4), tuple(p.element_names))
            for rank, (score, p) in enumerate(ranked[:count], start=1)
        )
