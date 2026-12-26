"""Text and identifier normalization shared by every component that handles patent text.

Why this module exists
----------------------
The corporate knowledge base and (later) uploaded research reports both contain
Turkish technical text. To compare element names reliably we need *one* canonical
normalization, used everywhere, so that "Gövde", " gövde " and "GÖVDE" map to the same
lookup key while the original spelling is kept untouched elsewhere.

Rules (deliberately conservative, no fuzzy logic):

* Unicode NFC composition (e.g. ``I`` + combining dot -> ``İ``).
* Whitespace normalization: leading/trailing whitespace removed, every run of Unicode
  whitespace (including non-breaking spaces and newlines) collapsed to one space.
* Turkish-aware lower-casing: ``I -> ı`` and ``İ -> i`` before ``str.lower()``, because
  Python's default lower-casing maps ``I -> i`` and ``İ -> i̇`` (with a stray combining dot).

Normalized values are always stored *next to* raw values, never instead of them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

ReferenceKind = Literal["numeric", "alphabetic", "alphanumeric", "other"]

_TURKISH_UPPER_TO_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_POSITION_PATTERN = re.compile(r"^\(\s*(-?\d+)\s*(?:,\s*(-?\d+)\s*)*\)$")
_INTEGER_PATTERN = re.compile(r"-?\d+")


def is_blank(value: Any) -> bool:
    """Return True for ``None`` and for strings that contain only whitespace."""
    if value is None:
        return True
    return isinstance(value, str) and value.strip() == ""


def normalize_unicode(text: str) -> str:
    """Compose characters into Unicode NFC form."""
    return unicodedata.normalize("NFC", text)


def normalize_whitespace(text: str) -> str:
    """Strip and collapse every run of Unicode whitespace into a single space."""
    return " ".join(text.split())


def turkish_lower(text: str) -> str:
    """Lower-case text using Turkish dotted/dotless I rules."""
    return normalize_unicode(text).translate(_TURKISH_UPPER_TO_LOWER).lower()


def normalize_text(text: str) -> str:
    """NFC + whitespace normalization; case and wording are preserved."""
    return normalize_whitespace(normalize_unicode(text))


def normalize_element_name(text: str) -> str:
    """Canonical lookup key for an element name (NFC, whitespace, Turkish lower-case)."""
    return turkish_lower(normalize_text(text))


def cell_to_text(value: Any) -> str | None:
    """Exact textual form of a spreadsheet cell, used for exact-duplicate detection.

    No trimming or case changes are applied: two rows are exact duplicates only if
    every cell has the same text. The single equivalence introduced is that a number
    stored as a number (``10``) equals the same number stored as text (``"10"``), because
    that difference is a spreadsheet storage artifact rather than a content difference.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@dataclass(frozen=True)
class NormalizedReference:
    """A document-local element reference such as ``10``, ``B``, ``II`` or ``4a``."""

    value: str
    kind: ReferenceKind
    coerced_from_float: bool = False


def normalize_reference(value: Any) -> NormalizedReference:
    """Normalize an element reference without discarding meaningful information.

    * Integers become their decimal string (``10 -> "10"``).
    * Integral floats (an Excel artifact) become integers and are flagged.
    * Strings are NFC- and whitespace-normalized; case is preserved because references
      such as ``Vc`` and ``VC`` may denote different elements, and leading zeros are kept.
    """
    if is_blank(value):
        raise ValueError("reference is blank")
    coerced = False
    if isinstance(value, bool):
        text = str(value)
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        if value.is_integer():
            text, coerced = str(int(value)), True
        else:
            text = repr(value)
    else:
        text = normalize_text(str(value))
    return NormalizedReference(value=text, kind=_reference_kind(text), coerced_from_float=coerced)


def _reference_kind(text: str) -> ReferenceKind:
    if text.isdigit():
        return "numeric"
    if text.isalpha():
        return "alphabetic"
    if text.isalnum():
        return "alphanumeric"
    return "other"


def parse_position_components(raw: str) -> tuple[int, ...] | None:
    """Parse a source-position string such as ``"(6, 0)"`` into ``(6, 0)``.

    The components are treated as opaque location indices inside the source document.
    They are *not* spatial or 3D coordinates. Returns ``None`` when the format is unknown.
    """
    text = normalize_text(raw)
    if not _POSITION_PATTERN.match(text):
        return None
    return tuple(int(part) for part in _INTEGER_PATTERN.findall(text))


def split_cooccurring_elements(raw: str) -> tuple[str, ...]:
    """Split the comma-separated co-occurring element list, keeping order and spelling.

    Items are whitespace-normalized; empty items (e.g. from ``"a,, b"``) are dropped.
    No de-duplication is applied so the list stays faithful to the source.
    """
    items = (normalize_text(item) for item in normalize_unicode(raw).split(","))
    return tuple(item for item in items if item)
