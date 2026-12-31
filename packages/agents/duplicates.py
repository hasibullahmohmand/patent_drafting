"""One part, one row: reports call the same part 'bucket', 'kova' and 'bucket (kova) yapısı'.

Only clear cases are joined, by code. The other names are shown to the expert, who can add them again.
"""

import re
from difflib import SequenceMatcher

from packages.agents.invention_analysis import find_name, is_form_of, words
from packages.agents.questions import VEHICLES, says_nothing
from packages.agents.report_roles import STRONGEST
from packages.domain.schemas import TechnicalElement
from packages.rag.corporate_search import normalize

# 'kanatçık yapısı', 'pencere şeklindeki açıklık' and 'pencere gibi bir açıklık' are no other parts
SAME_THING = {"yapısı", "yapı", "kısmı", "elemanı", "şeklinde", "şeklindeki", "gibi", "formunda", "formundaki", "tipi"}
ALMOST_EQUAL = 0.8  # 'dönel' and 'döner' transmisyon elemanı


def same_first_word(one: str, other: str) -> bool:
    """Only the first words are compared: 'birinci bağlayıcı' and 'ikinci bağlayıcı' look alike, but are two parts."""
    if any(re.search(r"nc[iıuü]$", word) for word in (one, other)):
        return False
    return min(len(one), len(other)) >= 5 and SequenceMatcher(None, one, other).ratio() >= ALMOST_EQUAL


def bracket_groups(text: str, names: list[str]) -> list[tuple[str, set[str]]]:
    """[(name, words that explain it)]: 'bucket (kova)' -> ('bucket', {'bucket', 'kova'})."""
    groups = []
    for found in re.finditer(r"([^().;:\n]*)\(([^()\d]{3,40})\)", text):
        if re.search(r"\b(veya|ve|ya da)\b", found[2]):  # "(kova, düz levha veya kanatçık)" lists different parts
            continue
        before = words(found[1])
        last = [n for n in names if find_name(before, n)[-1:] == [len(before) - len(words(n))]]
        if last:
            name = max(last, key=len)
            groups.append((name, {*words(name), *words(found[2])}))
    return groups


def same_as(name: str, others: list[TechnicalElement], part: TechnicalElement, groups: list[tuple[str, set[str]]]) -> str:
    """The other name of this part, or an empty string."""
    mine = words(name)
    for main, explained in groups:
        if name != main and all(w in explained or w in SAME_THING for w in mine) and not set(mine) <= SAME_THING:
            return main
    for other in others:
        base = words(other.name)
        if len(mine) > len(base) and mine[: len(base)] == base and mine[len(base)] in SAME_THING:
            return other.name
        if len(mine) == len(base) > 1 and mine[1:] == base[1:] and name > other.name and same_first_word(mine[0], base[0]):
            return other.name
        # 'taban' next to 'cluster casing tabanı', both found in the same sentence
        if len(mine) == 1 < len(base) and is_form_of(mine[0], base[-1]) and part.evidence == other.evidence and not part.report_numbers:
            return other.name
    return ""


def join_duplicates(parts: list[TechnicalElement], text: str) -> tuple[list[TechnicalElement], list[str]]:
    """(parts, names that were joined with another part or are the vehicle itself)."""
    vehicles = [part.name for part in parts if normalize(part.name) in VEHICLES]
    kept = {part.name: part for part in parts if part.name not in vehicles}
    groups = bracket_groups(text, list(kept))
    joined = []
    for name in list(kept):
        part = kept[name]
        main = same_as(name, [p for p in kept.values() if p.name != name], part, groups)
        if not main or main not in kept:
            continue
        into = kept[main]
        kept[main] = into.model_copy(update={
            "function": part.function if says_nothing(into.function) else into.function,
            "relations": list(dict.fromkeys([*into.relations, *part.relations])),
            "report_numbers": sorted({*into.report_numbers, *part.report_numbers}),
            "role": next((role for role in STRONGEST if role in (into.role, part.role)), "")})
        del kept[name]
        joined.append(name)
    return list(kept.values()), vehicles + joined
