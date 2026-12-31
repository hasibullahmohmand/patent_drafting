"""Reference numerals: a patent gives every part a number, a research report only some."""

import re
from collections.abc import Mapping

from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)

_NUMERAL_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]{1,6}['’]?")
_IN_TEXT_RE = re.compile(r"\((\d{1,4})[a-z]?\)")


def with_numerals(
    snapshot: TechnicalKnowledgeSnapshot,
    *,
    chosen: Mapping[str, str] | None = None,
    source_text: str = "",
) -> TechnicalKnowledgeSnapshot:
    """Apply the numbers the expert typed, then give the next free ones to the other parts.

    A number that the documents use for something else is skipped, and an element that has a
    number keeps it. An empty choice removes the number, so that the program gives one.
    """
    chosen = chosen or {}
    numbers: dict[str, tuple[str, ...]] = {}
    for element in snapshot.elements:
        wanted = chosen.get(element.element_id)
        if wanted is None:
            numbers[element.element_id] = element.reference_numbers
            continue
        wanted = wanted.strip().strip("()").strip()
        if wanted and not _NUMERAL_RE.fullmatch(wanted):
            raise ValueError(
                f"“{wanted}” referans numarası olamaz. Rakam veya kısa bir harf yazın: 15, 1a, M."
            )
        numbers[element.element_id] = (wanted,) if wanted else ()
    names = {e.element_id: e.canonical_name for e in snapshot.elements}
    for element_id in chosen:
        for number in numbers.get(element_id, ()):
            other = next((i for i, n in numbers.items() if i != element_id and number in n), None)
            if other is not None:
                raise ValueError(
                    f"{number} numarası zaten “{names[other]}” için kullanılıyor; başka bir "
                    "numara yazın."
                )

    used = {n for own in numbers.values() for n in own}
    used |= set(_IN_TEXT_RE.findall(source_text))
    counts = [int(m[0]) for own in numbers.values() for n in own if (m := re.match(r"\d+", n))]
    following = max(counts, default=0) + 1
    elements: list[UniversalElement] = []
    for element in snapshot.elements:
        own = numbers[element.element_id]
        if not own and element.status == EpistemicStatus.VERIFIED:
            while str(following) in used:
                following += 1
            own = (str(following),)
            used.add(own[0])
        elements.append(
            element
            if own == element.reference_numbers
            else element.model_copy(update={"reference_numbers": own})
        )
    return snapshot.model_copy(update={"elements": tuple(elements)})
