"""The documents of an invention as one readable text for a model.

A model understands connected paragraphs better than a pile of separately wrapped sentences, and
it copies "P12" without mistakes, which it does not do with a long internal id.
"""

import re
from collections.abc import Iterable
from itertools import groupby

from packages.documents.parsing import SourceSpan
from packages.governance.security import wrap_untrusted_source_text

_SENTENCE_SUFFIX_RE = re.compile(r":s\d+$")
_NUMBER_RE = re.compile(r"\[?\b(P\d+)\b\]?")


class NumberedText:
    """Sentences with short numbers, paragraph by paragraph and document by document."""

    def __init__(self, spans: Iterable[SourceSpan]) -> None:
        self.spans = tuple(spans)
        self._id_of = {f"P{n}": s.span_id for n, s in enumerate(self.spans, start=1)}
        self._paragraph_of = {f"P{n}": s.paragraph_number for n, s in enumerate(self.spans, 1)}
        numbered = list(zip(self._id_of, self.spans, strict=True))
        blocks: list[str] = []
        for source_id, of_source in groupby(numbered, key=lambda p: p[1].source_id):
            paragraphs = [
                "\n".join(f"[{number}] {span.text}" for number, span in group)
                for _, group in groupby(
                    of_source, key=lambda p: _SENTENCE_SUFFIX_RE.sub("", p[1].span_id)
                )
            ]
            blocks.append(
                wrap_untrusted_source_text("\n\n".join(paragraphs), source_label=source_id)
            )
        self.text = "\n\n".join(blocks)

    def ids(self, numbers: Iterable[str]) -> tuple[str, ...]:
        """Internal ids of the cited sentences; a number that does not exist is left as it is."""
        found = (n.strip().strip("[]") for n in numbers)
        return tuple(dict.fromkeys(self._id_of.get(n, n) for n in found))

    def for_reader(self, text: str) -> str:
        """The numbers only serve the model; a person knows the paragraph of the document.

        A number that belongs to no sentence may be a part or patent number and stays.
        """

        def place(match: re.Match[str]) -> str:
            if match[1] not in self._id_of:
                return match[0]
            paragraph = self._paragraph_of[match[1]]
            return f"paragraf {paragraph}" if paragraph else "kaynak metin"

        return _NUMBER_RE.sub(place, text)
