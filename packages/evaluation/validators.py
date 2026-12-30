"""Deterministic validators for each agent's output (no model involved).

Why this module exists
----------------------
LLM outputs must be checked against hard, reproducible rules before anyone looks at quality scores:
evidence must be verbatim, reference numbers must be explicit, the retrieval step must not leak the
case's own patent family, and the two definition branches must not leak into each other
(historical patents' specifics into the case-specific branch, current-invention details into the
general branch). Each check returns a ``ValidationResult``; nodes also emit it as a local trace
event (``validator_result``) so failures appear under the node that caused them.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from domain.normalization import normalize_element_name, turkish_lower
from rag.documents.privacy import REDACTION_PATTERNS
from rag.retrieval.specificity import specificity_flags

SHINGLE = 8  # words; overlap of this length counts as copying between branches


@dataclass
class ValidationResult:
    name: str
    node: str
    passed: bool
    severity: str = "error"  # error | warning
    message: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _norm(text: str) -> str:
    return " ".join(turkish_lower(text or "").replace("\u00a0", " ").split())


def _shingles(text: str, n: int = SHINGLE) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", turkish_lower(text or ""))
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _is_verbatim(quote: str, source_norm: str) -> bool:
    q = _norm(quote).strip(" .,;:\"'“”")
    return bool(q) and q in source_norm


# ---------------------------------------------------------------- document_intake
def validate_intake(text: str, role: str, allowed_roles: tuple[str, ...]) -> list[ValidationResult]:
    pii = {name: len(p.findall(text)) for name, p in REDACTION_PATTERNS if p.findall(text)}
    return [
        ValidationResult("input_role_allowed", "document_intake", role in allowed_roles, message=f"role={role}"),
        ValidationResult("no_unredacted_pii_patterns", "document_intake", not pii, details={"hits": pii}),
        ValidationResult("input_not_empty", "document_intake", bool(text.strip())),
    ]


# ---------------------------------------------------------------- suggest_elements
def validate_extraction(elements: list[dict], excluded_prior_art: list[dict], input_text: str) -> list[ValidationResult]:
    source = _norm(input_text)
    not_verbatim = [e["name"] for e in elements if (e.get("evidence_quote") or "").strip().lower() not in ("image", "") and not _is_verbatim(e["evidence_quote"], source)]
    missing_evidence = [e["name"] for e in elements if not (e.get("evidence_quote") or "").strip()]
    implicit_refs = []
    for e in elements:
        ref = e.get("source_local_reference")
        if ref and not re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", (e.get("evidence_quote") or "") + " " + _window(input_text, e["name"])):
            implicit_refs.append(f"{e['name']} ({ref})")
    names = [normalize_element_name(e["name"]) for e in elements]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    prior = {normalize_element_name(p.get("name", "")) for p in excluded_prior_art if isinstance(p, dict)}
    overlap = sorted(set(names) & prior)
    return [
        ValidationResult("elements_not_empty", "suggest_elements", bool(elements), severity="warning"),
        ValidationResult("evidence_present", "suggest_elements", not missing_evidence, details={"elements": missing_evidence}),
        ValidationResult("evidence_verbatim", "suggest_elements", not not_verbatim, details={"elements": not_verbatim, "checked": len(elements)}),
        ValidationResult("reference_numbers_explicit", "suggest_elements", not implicit_refs, details={"elements": implicit_refs}),
        ValidationResult("no_duplicate_elements", "suggest_elements", not duplicates, severity="warning", details={"names": duplicates}),
        ValidationResult("no_prior_art_overlap", "suggest_elements", not overlap, details={"names": overlap}),
    ]


def _window(text: str, name: str, width: int = 60) -> str:
    low, key = turkish_lower(text), turkish_lower(name)
    i = low.find(key)
    return text[i : i + len(name) + width] if i >= 0 else ""


# ---------------------------------------------------------------- contextual_rag
def validate_retrieval(candidates: list[dict], family_key: str | None, held_out_texts: frozenset | set, k: int) -> list[ValidationResult]:
    own = [c["definition_id"] for c in candidates if family_key is not None and c.get("family_key") == family_key]
    dup = [c["definition_id"] for c in candidates if _norm(c.get("text", "")) in held_out_texts]
    return [
        ValidationResult("no_own_family_candidates", "contextual_rag", not own, details={"definition_ids": own}),
        ValidationResult("no_held_out_duplicates", "contextual_rag", not dup, details={"definition_ids": dup}),
        ValidationResult("within_k", "contextual_rag", len(candidates) <= k, details={"returned": len(candidates), "k": k}),
    ]


# ---------------------------------------------------------------- element_definitions
def validate_general_definition(result: dict, candidate_ids: list[str], case_passages: str) -> list[ValidationResult]:
    text = result.get("general_definition") or ""
    cited = [str(x) for x in (result.get("source_definition_ids") or [])]
    unknown = [c for c in cited if c not in set(candidate_ids)]
    no_cand = bool(result.get("no_suitable_candidate"))
    flags = specificity_flags(text) if text else {"specificity_markers": []}
    transfer = [m for m in flags["specificity_markers"] if m in ("refers_to_other_elements", "dimension_or_quantity")]
    leak = len(_shingles(text) & _shingles(case_passages)) if text else 0
    return [
        ValidationResult("general_cites_only_retrieved_candidates", "element_definitions", not unknown, details={"unknown_ids": unknown}),
        ValidationResult("general_has_source_or_declares_none", "element_definitions", (bool(text) and bool(cited)) or (no_cand and not text),
                         details={"cited": len(cited), "no_suitable_candidate": no_cand, "has_text": bool(text)}),
        ValidationResult("general_no_specific_transfer", "element_definitions", not transfer, severity="warning", details={"markers": transfer}),
        ValidationResult("general_no_case_specific_leak", "element_definitions", leak == 0, details={"shared_8gram_count": leak}),
    ]


def validate_case_specific(result: dict, passages: str, extraction_evidence: str, candidate_texts: list[str]) -> list[ValidationResult]:
    text = result.get("case_specific_description") or ""
    quotes = [str(q) for q in (result.get("evidence_quotes") or [])]
    source = _norm(passages + "\n" + (extraction_evidence or ""))
    not_verbatim = [q for q in quotes if not _is_verbatim(q, source)]
    insufficient = bool(result.get("insufficient_evidence"))
    historical = set().union(*(_shingles(t) for t in candidate_texts)) if candidate_texts else set()
    leak = len(_shingles(text) & historical) if text else 0
    return [
        ValidationResult("case_specific_quotes_verbatim", "element_definitions", not not_verbatim, details={"not_verbatim": not_verbatim[:5], "quotes": len(quotes)}),
        ValidationResult("case_specific_has_evidence_or_declares_insufficient", "element_definitions",
                         (bool(text) and bool(quotes)) or (insufficient and not text), details={"quotes": len(quotes), "insufficient": insufficient}),
        ValidationResult("case_specific_no_historical_leak", "element_definitions", leak == 0, details={"shared_8gram_count": leak}),
    ]


def summarise(results: list[dict]) -> dict:
    by_name: dict[str, dict] = {}
    for r in results:
        s = by_name.setdefault(r["name"], {"node": r["node"], "checks": 0, "passed": 0, "severity": r["severity"]})
        s["checks"] += 1
        s["passed"] += int(bool(r["passed"]))
    for s in by_name.values():
        s["pass_rate"] = round(s["passed"] / s["checks"], 4) if s["checks"] else None
    return by_name
