"""Checks of the relations between two parts. All the words can be right and the relation still wrong."""

import re

from packages.agents.invention_analysis import mentions, split_sentences
from packages.rag.corporate_search import normalize

PLACES = "üzerinde|üstünde|içinde|içerisinde|altında|arkasında|önünde|etrafında|çevresinde"


def places(text: str, names: list[str]) -> list[tuple[str, str, str]]:
    """(part, place, sentence) for 'gövdenin üzerinde': the part directly before a place word."""
    found = []
    for sentence in split_sentences(text):
        for match in re.finditer(rf"((?:\w+ )?\w+) ({PLACES})(?:ki)?\b", normalize(sentence)):
            before = match[1]
            fitting = [n for n in names if mentions(before.split()[-1], n) or (" " in n and mentions(before, n))]
            found += [(name, match[2], sentence) for name in fitting[:1]]
    return found


def reversed_places(definition: str, name: str, names: list[str], invention: str) -> list[str]:
    """'kapak üzerinde bulunan gövde', but the inventor wrote 'Gövdenin üzerinde bir kapak var.'"""
    known, warnings = places(invention, [name, *names]), []
    for other, place, _ in places(definition, [n for n in names if n != name]):
        same = [s for part, where, s in known if part == other and where == place and mentions(s, name)]
        opposite = [s for part, where, s in known if part == name and where == place and mentions(s, other)]
        if opposite and not same:
            warnings.append(f"Yer ilişkisi ters olabilir. Metinde şöyle yazıyor: “{opposite[0]}”")
    return warnings


def missing_suffixes(definition: str, names: list[str]) -> list[str]:
    """'kol pime bağlı mil': two parts side by side, so the first one needs an ending."""
    text, joined = normalize(definition), {normalize(n) for n in names}
    single = [re.escape(n) for n in joined if " " not in n]
    pairs = re.findall(rf"\b(({'|'.join(single)}) ({'|'.join(single)})(?:y?[ea]|d[ea]n?|t[ea]n?))\b", text) if single else []
    return [f"“{pair[0]}”: “{pair[1]}” sözcüğünün eki eksik olabilir." for pair in pairs if f"{pair[1]} {pair[2]}" not in joined]
