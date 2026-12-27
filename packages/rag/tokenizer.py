"""Deterministic tokenizer for Turkish technical retrieval."""

import re
import unicodedata

from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.ingestion.normalization import (
    normalize_search_key,
    normalize_text,
)

TOKENIZER_VERSION = "1"

TURKISH_CASE_MAP = str.maketrans({
    "I": "ı",
    "İ": "i",
})

TOKEN_PATTERN = re.compile(
    r"[^\W_]+"
    r"(?:[.,](?<=\d[.,])\d+|-[^\W_]+)*"
    r"(?:\+\+|#)?",
    flags=re.UNICODE,
)

REPRESENTATION_LABEL_PATTERN = re.compile(
    r"^(?:Unsur|Tanım|Patent başlığı|Bağlam unsurları):[ \t]*",
    flags=re.MULTILINE,
)


def normalize_lexical_text(text: str) -> str:
    """Normalize Unicode and Turkish letter casing."""

    normalized = unicodedata.normalize("NFC", text)

    normalized = normalized.translate(
        TURKISH_CASE_MAP
    ).lower()

    return unicodedata.normalize(
        "NFC",
        normalized,
    )


def tokenize(text: str) -> tuple[str, ...]:
    """Convert technical text into ordered lexical tokens."""

    normalized = normalize_lexical_text(text)

    return tuple(
        TOKEN_PATTERN.findall(normalized)
    )


def prepare_query_context_terms(
    query: SearchQuery,
) -> tuple[str, ...]:
    """Normalize and deduplicate query context terms."""

    own_key = (
        normalize_search_key(query.element_name)
        if query.element_name is not None
        else None
    )

    labels: dict[str, set[str]] = {}

    for raw_term in query.context_terms:
        term = normalize_text(raw_term)

        if term is None:
            continue

        key = normalize_search_key(term)

        if key is None or key == own_key:
            continue

        labels.setdefault(key, set()).add(term)

    return tuple(
        min(labels[key])
        for key in sorted(labels)
    )


def build_query_text(query: SearchQuery) -> str:
    """Build query text matching its representation type."""

    description = normalize_text(
        query.technical_description
    )

    if description is None:
        raise ValueError(
            "Technical description cannot be empty."
        )

    if (
        query.representation_type
        == SearchRepresentationType.DEFINITION_ONLY
    ):
        return description

    element_name = normalize_text(
        query.element_name
    )

    if element_name is None:
        raise ValueError(
            "Element name is required for B and C queries."
        )

    parts = [
        f"Unsur: {element_name}",
        f"Tanım: {description}",
    ]

    if (
        query.representation_type
        == SearchRepresentationType.NAME_DEFINITION
    ):
        return "\n".join(parts)

    if (
        query.representation_type
        == SearchRepresentationType.CONTEXTUAL
    ):
        patent_title = normalize_text(
            query.patent_title
        )

        if patent_title is not None:
            parts.append(
                f"Patent başlığı: {patent_title}"
            )

        context_terms = prepare_query_context_terms(
            query
        )

        if context_terms:
            parts.append(
                "Bağlam unsurları: "
                + ", ".join(context_terms)
            )

        return "\n".join(parts)

    raise ValueError(
        "Unsupported query representation type."
    )


def tokenize_representation(
    text: str,
    representation_type: SearchRepresentationType,
) -> tuple[str, ...]:
    """Tokenize search text without structural labels."""

    if (
        representation_type
        != SearchRepresentationType.DEFINITION_ONLY
    ):
        text = REPRESENTATION_LABEL_PATTERN.sub(
            "",
            text,
        )

    return tokenize(text)


def tokenize_query(
    query: SearchQuery,
) -> tuple[str, ...]:
    """Tokenize a query using document tokenization rules."""

    return tokenize_representation(
        build_query_text(query),
        query.representation_type,
    )
