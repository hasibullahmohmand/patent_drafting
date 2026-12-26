"""Deterministic identifiers and source-file-name parsing.

Why this module exists
----------------------
Later phases (embeddings, retrieval evaluation, expert review) must be able to refer to
the same document, element or definition across repeated ingestion runs. Identifiers are
therefore derived from content with SHA-256, never from random UUIDs or run order.

Identity rules:

* Document  = the exact source file name (``File Name`` column, NFC + outer trim only).
* Element   = document + normalized reference + normalized element name. References are
  local to a document, and the same name can mean different things in different patents,
  so an element is never shared across documents.
* Definition = the full raw content of its source row. Rows with identical content get the
  same identifier (exact duplicates); any difference yields a distinct definition.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass

from domain.normalization import normalize_text, normalize_unicode

ID_HEX_LENGTH = 16
_SEPARATOR = "\x1f"  # ASCII unit separator: cannot appear in normal spreadsheet text
_NONE_MARKER = "\x00"

_KNOWN_EXTENSIONS = re.compile(r"\.(xlsx|xlsm|xls|docx|doc|pdf)$", re.IGNORECASE)
# <code>[<suffix>][<sep><part>][<sep><title>]; separators observed in the data: "_", "-", " ".
# Synthetic examples: P9001_Title, P9002_1_Title, P9003A_Title, P9004A2_1_Title, P9005-Title,
# P9006 Title.
_FILE_NAME_PATTERN = re.compile(
    r"^(?P<code>[A-Za-z]+\d+)(?P<suffix>[A-Za-z]+\d*)?"
    r"(?:[_\- ]+(?P<part>\d+)(?=[_\- ]|$))?"
    r"(?:[_\- ]+(?P<rest>.*))?$"
)


def stable_id(prefix: str, parts: Iterable[str | None]) -> str:
    """Hash the given parts into ``<prefix>_<16 hex chars>``."""
    payload = _SEPARATOR.join(_NONE_MARKER if part is None else part for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:ID_HEX_LENGTH]}"


def canonical_source_file_name(raw: str) -> str:
    """NFC + outer trim only. Internal spacing is kept, so ``"Bir  Üretim"`` (two spaces) stays
    a distinct, verbatim identity rather than being merged with ``"Bir Üretim"``."""
    return normalize_unicode(raw).strip()


def make_document_id(source_file_name: str) -> str:
    return stable_id("doc", ["document", canonical_source_file_name(source_file_name)])


def make_element_id(document_id: str, normalized_reference: str, normalized_name: str) -> str:
    return stable_id("el", ["element", document_id, normalized_reference, normalized_name])


def make_definition_id(row_content_key: Iterable[str | None]) -> str:
    return stable_id("def", ["definition", *row_content_key])


@dataclass(frozen=True)
class SourceFileNameParts:
    """Components recovered from a name such as ``P9002_1_Örnek Ayar Sistemi.xlsx``."""

    stem: str
    parent_project_code: str | None
    project_code_suffix: str | None
    document_part: str | None
    title_hint: str | None


def parse_source_file_name(raw: str) -> SourceFileNameParts:
    """Extract the parent project code (``P9002``), code suffix (``A2``) and part (``1``).

    Several source documents can share one parent project code (``P9002_1``, ``P9002_2``),
    so the code is metadata only; the document identity remains the full file name. A letter
    suffix directly after the digits (``P9003A``) is kept separately and not discarded.
    """
    stem = _KNOWN_EXTENSIONS.sub("", canonical_source_file_name(raw))
    match = _FILE_NAME_PATTERN.match(stem)
    if not match:
        return SourceFileNameParts(stem, None, None, None, None)
    rest = match.group("rest")
    return SourceFileNameParts(
        stem=stem,
        parent_project_code=match.group("code").upper(),
        project_code_suffix=match.group("suffix"),
        document_part=match.group("part"),
        title_hint=normalize_text(rest) if rest else None,
    )
