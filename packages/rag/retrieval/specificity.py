"""Flags for invention-specific content inside retrieved historical definitions.

Why this module exists
----------------------
A historical definition is general technical knowledge *plus* restrictions of the old invention
(placement relative to other elements, dimensions, materials, reference numerals). Such details
must never be copied automatically into a new invention. This module does not rewrite anything:
it marks markers of old-invention specificity so an expert (or a later generation step) can see
which retrieved texts are potentially reusable as general expressions.

``potentially_reusable_general`` is True only when no marker is found. It is a heuristic hint,
not a claim that general-definition extraction is solved.
"""

from __future__ import annotations

import re

from domain.normalization import turkish_lower

_REFERENCE_NUMERAL = re.compile(r"\((\d{1,4}[a-z]?|[A-Z]{1,3})\)")
_DIMENSION = re.compile(r"\d+(?:[.,]\d+)?\s*(?:mm|cm|m|°|derece|kg|g|bar|mpa|n|nm|%)\b", re.IGNORECASE)
_PLACEMENT = (
    "üzerinde", "içerisinde", "içinde", "arasında", "altında", "üstünde", "yanında", "karşısında",
    "çevresinde", "ucunda", "ucuna", "bağlı", "bağlanan", "konumlandırılan", "yerleştirilen", "uzanan",
)
_MATERIAL = (
    "alüminyum", "çelik", "titanyum", "kompozit", "karbon fiber", "polimer", "kauçuk", "plastik",
    "bakır", "seramik", "paslanmaz",
)


def specificity_flags(definition_text: str, own_reference: str | None = None) -> dict:
    lowered = turkish_lower(definition_text)
    refs = [r for r in _REFERENCE_NUMERAL.findall(definition_text) if r != own_reference]
    markers = []
    if refs:
        markers.append("refers_to_other_elements")
    if _DIMENSION.search(definition_text):
        markers.append("dimension_or_quantity")
    if any(re.search(rf"\b{p}\b", lowered) for p in _PLACEMENT):
        markers.append("placement_or_connection")
    if any(m in lowered for m in _MATERIAL):
        markers.append("material")
    return {
        "specificity_markers": markers,
        "other_reference_numerals": refs[:10],
        "potentially_reusable_general": not markers,
    }
