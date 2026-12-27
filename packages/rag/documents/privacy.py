"""Personal and administrative information handling for case documents.

Why this module exists
----------------------
Disclosure forms and filed applications contain inventor names, national ID numbers, e-mail
addresses, phone numbers, bank and invoice data. None of this is technical content and it must
never reach model inputs or exported experiment files. Two mechanisms are used:

* pattern redaction of inline identifiers (e-mail, Turkish national ID, phone, IBAN), and
* whole-block / whole-page exclusion when administrative markers are present (e.g. the inventor
  table of the disclosure form, filing-fee and bank pages of an application).

This is rule-based and conservative; it is not a guarantee of anonymisation. Inventor Q&A and
meeting notes are additionally excluded from model inputs by document role.
"""

from __future__ import annotations

import re

from domain.normalization import turkish_lower

REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("IBAN", re.compile(r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{0,2}\b", re.IGNORECASE)),
    # Identifiers glued to letters (e.g. publication numbers such as US2099123456A1) are kept.
    ("NATIONAL_ID", re.compile(r"(?<![\w/.-])[1-9]\d{10}(?![\w/.-])")),
    (
        "PHONE",
        re.compile(r"(?<![\w/.-])(?:\+90\s?|0)?\(?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?![\w/.-])"),
    ),
)

# Lower-cased (Turkish rules) markers of personal / administrative content.
_ADMIN_MARKERS = (
    "tc kimlik",
    "t.c. kimlik",
    "e-posta",
    "adı soyadı",
    "ad soyad",
    "iban",
    "dekont",
    "tahakkuk no",
    "fatura",
    "vergi no",
    "vergi kimlik",
    "vergi dairesi",
    "vekil bilgisi",
    "başvuru sahipleri",
    "buluş sahipleri",
    "hesap numarası",
    "imza",
    "sicil no",
)


def redact(text: str) -> tuple[str, int]:
    """Replace inline personal identifiers with ``[REDACTED_<TYPE>]``; return text and count."""
    count = 0
    for name, pattern in REDACTION_PATTERNS:
        text, n = pattern.subn(f"[REDACTED_{name}]", text)
        count += n
    return text, count


def admin_marker_hits(text: str) -> int:
    lowered = turkish_lower(text)
    return sum(1 for marker in _ADMIN_MARKERS if marker in lowered)


def is_administrative_block(text: str) -> bool:
    """A table or paragraph is administrative if it carries personal-data field labels.

    Short blocks with a single marker (e.g. a signature line) are also administrative.
    """
    hits = admin_marker_hits(text)
    return hits >= 1 and (any(p.search(text) for _, p in REDACTION_PATTERNS) or hits >= 2 or len(text) < 200)


_NAME_TOKEN = r"[A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü'.-]+"
_NAME_FIELD = re.compile(
    r"Ad[ıi]?\s*/?\s*Soyad[ıi]?(?:\s*/\s*Unvan[ıi]?)?\s*[|:\n]\s*(" + _NAME_TOKEN + r"(?:[ \t]+" + _NAME_TOKEN + r"){1,3})"
)
_ORGANISATION_WORDS = ("şirket", "a.ş", "ltd", "şti", "danışmanlık", "sanayi", "patent", "marka", "vekil", "temsilcilik", "müdürlüğ", "unvan", "buluş")


def extract_person_names(administrative_texts: list[str]) -> set[str]:
    """Collect person names written in name fields of administrative blocks (forms, filings)."""
    names = set()
    for text in administrative_texts:
        for match in _NAME_FIELD.finditer(text):
            candidate = " ".join(match.group(1).split())
            lowered = turkish_lower(candidate)
            if not any(word in lowered for word in _ORGANISATION_WORDS):
                names.add(candidate)
    return names


def redact_names(text: str, names: set[str]) -> tuple[str, int]:
    """Replace whole-name occurrences (case-insensitive, flexible whitespace)."""
    count = 0
    for name in sorted(names, key=len, reverse=True):
        pattern = re.compile(r"\b" + r"\s+".join(re.escape(t) for t in name.split()) + r"\b", re.IGNORECASE)
        text, n = pattern.subn("[REDACTED_PERSON]", text)
        if n == 0:  # Python's case folding does not handle dotted/dotless I; try Turkish casing
            upper = name.replace("i", "İ").replace("ı", "I").upper()
            pattern = re.compile(r"\b" + r"\s+".join(re.escape(t) for t in upper.split()) + r"\b")
            text, n = pattern.subn("[REDACTED_PERSON]", text)
        count += n
    return text, count


def is_administrative_page(text: str) -> bool:
    """Filing-form, fee, bank-receipt and verification pages of a filed application."""
    lowered = turkish_lower(text)
    if "okutarak kontrol edebilirsiniz" in lowered and len(text.strip()) < 400:
        return True
    return admin_marker_hits(text) >= 3
