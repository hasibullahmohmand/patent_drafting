"""Expert-facing quality measures agreed with the industry advisor."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def _low(text: str) -> str:
    return " ".join(text.translate(_TR_LOWER).lower().split())


@dataclass(frozen=True, slots=True)
class Ratio:
    """A rate that always carries its denominator; ``value`` is None when undefined."""

    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return round(self.numerator / self.denominator, 4) if self.denominator else None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "value": self.value}


def acceptance_rate(selections: Iterable[Mapping[str, Any]]) -> Ratio:
    """Share of system suggestions the expert accepted without changing them."""
    rows = [s for s in selections if s.get("suggestion_shown")]
    return Ratio(sum(1 for s in rows if s.get("accepted_as_is")), len(rows))


def term_consistency(
    texts: Iterable[str],
    *,
    approved_terms: Mapping[str, str],
    competing_names: Mapping[str, Iterable[str]],
) -> tuple[Ratio, tuple[str, ...]]:
    """"Elmaya elma" rule: every mention of an element must use its approved term."""
    blob = _low("\n".join(texts))
    good = bad = 0
    violations: list[str] = []
    for element_id, term in approved_terms.items():
        approved = _low(term)
        good += len(re.findall(rf"\b{re.escape(approved)}", blob))
        without_term = re.sub(rf"\b{re.escape(approved)}", " ", blob)
        for name in {_low(n) for n in competing_names.get(element_id, ())} - {approved, ""}:
            count = len(re.findall(rf"\b{re.escape(name)}", without_term))
            if count:
                bad += count
                violations.append(f"{element_id}: '{name}' yerine '{term}' kullanılmalı ({count})")
    return Ratio(good, good + bad), tuple(violations)


def part_function_accuracy(
    predicted: Mapping[str, tuple[str, frozenset[str]]],
    gold: Mapping[str, tuple[str, frozenset[str]]],
) -> Ratio:
    """Share of gold parts matched with both the right function and the right connections.

    Keys are element names; values are (function, connected element names). Gold labels must
    come from an expert, so this is never computed from the system's own output.
    """
    predictions = {_low(k): v for k, v in predicted.items()}
    correct = 0
    for name, (function, connections) in gold.items():
        found = predictions.get(_low(name))
        if found is None:
            continue
        same_function = _low(found[0]) == _low(function)
        same_links = {_low(c) for c in found[1]} == {_low(c) for c in connections}
        correct += int(same_function and same_links)
    return Ratio(correct, len(gold))
