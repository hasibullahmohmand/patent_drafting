"""Parse the reference-numeral list of a Turkish patent specification.

Why this module exists
----------------------
Turkish specifications list their drawing reference numerals after a sentence such as
"Şekillerdeki parçalar tek tek numaralandırılmış olup bu numaraların karşılıkları aşağıda
verilmiştir." followed by lines like ``1. Taşıyıcı gövde`` or ``201. Birinci mahfaza``.
This list is the most direct source evidence for the elements of a final patent and is used to
draft (unverified) pilot reference element lists.

Two layouts occur: the numeral first (``1. Taşıyıcı gövde``) and the name first with the
numeral in parentheses (``Birincil ayna (1)``). In PDF text the parenthesised numeral of the second
layout is often on its own line after the name, separated by whitespace-only lines.

PDF text contains margin line numbers ("5", "10", "15") and page headers ("9999/TR") between
entries; these are skipped. Parsing stops at the first prose line after entries were found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from domain.normalization import normalize_text, turkish_lower

_START_MARKERS = ("numaralandırılmış", "karşılıkları aşağıda", "referans numaraları", "parça listesi")
_REF = r"\d{1,4}[a-zA-Z]?|[A-Z]{1,3}\d{0,2}|[IVX]{1,4}"
_ENTRY = re.compile(rf"^\s*({_REF})\s*[.)\-–:]\s*(\S.{{0,118}})$")
_TRAILING_ENTRY = re.compile(rf"^(\S.{{0,118}}?)\s*\(\s*({_REF})\s*\)$")
_REF_ONLY = re.compile(rf"^\(\s*({_REF})\s*\)$")
_NOISE = re.compile(r"^\s*(\d{1,3}|\d+/[A-Z]{2}|[-–]?\s*\d+\s*[-–]?)\s*$")
_MAX_GAP_LINES = 6


@dataclass(frozen=True)
class ReferenceListEntry:
    reference: str
    name: str
    line_index: int


def parse_reference_list(text: str) -> list[ReferenceListEntry]:
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        lowered = turkish_lower(line)
        if any(marker in lowered for marker in _START_MARKERS):
            start = i + 1
            break
    if start is None:
        return []

    entries: list[ReferenceListEntry] = []
    pending_name: str | None = None  # name line waiting for a "(ref)" line (name-first layout)
    gap = 0
    for i in range(start, len(lines)):
        line = lines[i].strip()
        if not line or _NOISE.match(line) or "verilmiştir" in turkish_lower(line):
            continue
        ref_only = _REF_ONLY.match(line)
        if ref_only:
            if pending_name:
                entries.append(ReferenceListEntry(ref_only.group(1), pending_name, i))
                pending_name, gap = None, 0
            continue
        match = _ENTRY.match(line)
        if match and _is_name(match.group(2)):
            entries.append(ReferenceListEntry(match.group(1), _clean(match.group(2)), i))
            pending_name, gap = None, 0
            continue
        trailing = _TRAILING_ENTRY.match(line)
        if trailing and _is_name(trailing.group(1)):
            entries.append(ReferenceListEntry(trailing.group(2), _clean(trailing.group(1)), i))
            pending_name, gap = None, 0
            continue
        pending_name = _clean(line) if _is_name(line) and len(line) <= 90 else None
        gap += 1
        if entries and (gap > _MAX_GAP_LINES or len(line) > 90):
            break
    return entries


def _is_name(text: str) -> bool:
    text = text.strip()
    return bool(text) and not text.endswith((",", ";")) and len(text.split()) <= 10


def _clean(text: str) -> str:
    return normalize_text(text).rstrip(".").strip()
