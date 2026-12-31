"""Search corporate records by the name of the element.

A part is found by what it is called: the whole description of the invention in the query made
every element find the same unrelated records. Names are compared by word stems, because Turkish
inflects them ("kanatçık", "kanatçığın").
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from os.path import commonprefix
from typing import Any

import bm25s

from packages.rag.tokenizer import tokenize

_STEM_LENGTH = 5


def name_stems(name: str) -> tuple[str, ...]:
    """Words cut to their first letters; numerals in brackets do not belong to the name."""
    return tuple(w[:_STEM_LENGTH] for w in tokenize(name) if not w.isdigit())


def same_kind(a: str, b: str) -> bool:
    """Whether two names end in the same noun: "döner kanatçık" and "sabit kanatçık"."""
    first = [w for w in tokenize(a) if not w.isdigit()]
    second = [w for w in tokenize(b) if not w.isdigit()]
    if not first or not second or first[-1][:_STEM_LENGTH] != second[-1][:_STEM_LENGTH]:
        return False
    # An ending changes at most the last two letters of a noun ("kapak", "kapağı"); long words
    # that part earlier are other words: "transmisyon" and "transistör".
    shorter = min(len(first[-1]), len(second[-1]))
    return len(commonprefix([first[-1], second[-1]])) >= shorter - 2


_ORDINALS = frozenset({"birinci", "ikinci", "üçüncü", "dördüncü", "beşinci"})
_STATES = frozenset({"konum", "durum"})


def usual_names(rows: Iterable[tuple[str, str]], *, minimum: int = 5) -> list[str]:
    """Names that several patents use for a part, the most usual first.

    ``rows`` are pairs of element name and patent file. Ordinals and states ("birinci yuva",
    "açık konum") say nothing about how a part is called.
    """
    patents: dict[str, set[str]] = {}
    for name, file_name in rows:
        words = [w for w in tokenize(name) if not w.isdigit()]
        if words and words[0] not in _ORDINALS and words[-1] not in _STATES:
            patents.setdefault(" ".join(words), set()).add(file_name)
    usual = [(-len(files), name) for name, files in patents.items() if len(files) >= minimum]
    return [name for _, name in sorted(usual)]


@dataclass(frozen=True, slots=True)
class NamedRecord:
    definition_id: int
    representation_id: int
    element_name: str
    file_name: str


class NameIndex:
    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        self._records = tuple(
            NamedRecord(
                int(r["definition_id"]),
                int(r["representation_id"]),
                str(r["element_name"]),
                str(r["source_file_name"]),
            )
            for r in rows
        )
        self._engine = bm25s.BM25(method="lucene", idf_method="lucene", backend="numpy")
        if self._records:
            self._engine.index(
                [list(name_stems(r.element_name)) or ["-"] for r in self._records],
                show_progress=False,
            )

    def search(
        self,
        name: str,
        *,
        limit: int,
        exclude: Collection[str] = (),
        only: Collection[str] | None = None,
    ) -> list[tuple[NamedRecord, float]]:
        """Best records first; hidden patents never use up a place."""
        stems = list(dict.fromkeys(name_stems(name)))
        if not stems or not self._records:
            return []
        scores = self._engine.get_scores(stems)
        found = [
            (record, float(score))
            for record, score in zip(self._records, scores, strict=True)
            if score > 0
            and record.file_name not in exclude
            and (only is None or record.file_name in only)
        ]
        found.sort(key=lambda item: (-item[1], item[0].definition_id))
        return found[:limit]
