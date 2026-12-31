"""Turkish-aware text helpers shared by retrieval and scoring."""

import re

WORD = re.compile(r"[0-9a-zçğıöşü]+")
NUMERAL = re.compile(r"\((?:[0-9]{1,4}[a-zA-Z’']{0,2}|[A-Z]{1,2}[0-9’']{0,2})\)")


def low(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def words(text: str) -> list[str]:
    return WORD.findall(low(text))


def stem(word: str) -> str:
    """First five letters: 'basıncı' and 'basınç' meet, short words stay exact."""
    return word[:5]


def stems(text: str) -> set[str]:
    return {stem(w) for w in words(text)}


def strip_numerals(text: str) -> str:
    """'sensör (14)' -> 'sensör'."""
    return re.sub(r"\s+", " ", NUMERAL.sub("", text)).strip()


def name_key(name: str) -> str:
    return " ".join(words(name))


def mentioned(name: str, text_stems: set[str]) -> bool:
    """Every word of the name occurs in the text, tolerating Turkish suffixes."""
    parts = stems(name)
    return bool(parts) and parts <= text_stems


def name_similarity(a: str, b: str) -> float:
    """Dice overlap of word stems; 1.0 means the same words."""
    left, right = stems(a), stems(b)
    if not left or not right:
        return 0.0
    return 2 * len(left & right) / (len(left) + len(right))
