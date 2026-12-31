"""Deterministic checks of the production drafting steps (claims, specification, sections).

These run inside the workflow after each generation step and feed the critic. They are structural
and lexical checks, not quality scores: passing them does not mean a draft is good.
"""

from __future__ import annotations

import re

from agents.specification import SECTIONS

_REF = re.compile(r"\((\d+[a-zA-Z]?)\)")
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_PRIOR_HEADERS = ("tekniğin bilinen", "bilinen durum", "en yakın patent", "mevcut patent", "mevcut sistem", "önceki teknik")
_ADV_HEADERS = ("avantaj",)


def tr_lower(text: str) -> str:
    return (text or "").translate(_TR_LOWER).lower()


def stem_in(term: str, text: str, n: int = 5) -> bool:
    """Every token of ``term`` occurs in ``text`` by its first ``n`` letters (Turkish suffixes vary)."""
    low = tr_lower(text)
    return all(tok[:n] in low for tok in tr_lower(term).split())


def phrase_in(phrase: str, text: str, n: int = 5) -> bool:
    """``phrase`` occurs as a contiguous word sequence (each word matched by its first ``n`` letters, any Turkish suffix)."""
    toks = [re.escape(t[:n]) for t in tr_lower(phrase).split()]
    if not toks:
        return False
    return re.search(r"(?<!\w)" + r"\w*\s+".join(toks) + r"\w*", tr_lower(text)) is not None


def sections(text: str) -> list[tuple[str, str]]:
    out, head, buf = [], "", []
    for line in (text or "").splitlines():
        if line.startswith("#"):
            if buf:
                out.append((head, "\n".join(buf).strip()))
            head, buf = line.lstrip("# ").strip(), []
        else:
            buf.append(line)
    if buf:
        out.append((head, "\n".join(buf).strip()))
    return out


def prior_art_text(text: str) -> str:
    return "\n".join(b for h, b in sections(text) if any(k in tr_lower(h) for k in _PRIOR_HEADERS) and "farklı" not in tr_lower(h))


def invention_text(text: str) -> str:
    """The current invention's own description: the input without prior-art and advantages sections (support source)."""
    keep = [b for h, b in sections(text) if not (any(k in tr_lower(h) for k in _PRIOR_HEADERS) and "farklı" not in tr_lower(h))
            and not any(k in tr_lower(h) for k in _ADV_HEADERS)]
    return "\n".join(b for b in keep if b)


def advantages_text(text: str) -> str:
    return "\n".join(b for h, b in sections(text) if any(k in tr_lower(h) for k in _ADV_HEADERS))


def _r(name: str, passed: bool, details=None) -> dict:
    return {"name": name, "passed": bool(passed), "details": details if details is not None else {}}


def check_claims(claims: list[dict], approved: list[dict], prior_art: list[str]) -> list[dict]:
    out = [_r("claims_nonempty", bool(claims))]
    if not claims:
        return out
    nos = [c.get("no") for c in claims]
    out.append(_r("claim_numbering_sequential", nos == list(range(1, len(claims) + 1)), {"numbers": nos}))
    first = claims[0]
    out.append(_r("claim1_independent", first.get("type") == "independent" and first.get("depends_on") in (None, 0)))
    bad_deps = [c.get("no") for c in claims[1:] if not isinstance(c.get("depends_on"), int) or not 1 <= c["depends_on"] < c.get("no", 0)]
    out.append(_r("dependent_claims_refer_backwards", not bad_deps, {"invalid": bad_deps}))
    out.append(_r("claim1_turkish_characterising_form", "özelliği" in tr_lower(first.get("text", ""))))
    all_text = " ".join(c.get("text", "") for c in claims)
    missing = [e["term"] for e in approved if e.get("kind", "physical") == "physical" and not stem_in(e["term"], all_text)]
    out.append(_r("approved_physical_elements_claimed", not missing, {"missing": missing}))
    refs = {str(e["ref"]) for e in approved if e.get("ref")}
    used = set(_REF.findall(all_text))
    out.append(_r("claim_reference_numerals_known", used <= refs, {"unknown": sorted(used - refs)}))
    no_ref = [e["term"] for e in approved if e.get("ref") and f"({e['ref']})" not in all_text]
    out.append(_r("approved_reference_numerals_used", not no_ref, {"missing": no_ref}))
    leaked = [p for p in prior_art if p and phrase_in(p, all_text)]
    out.append(_r("prior_art_absent_from_claims", not leaked, {"found": leaked}))
    multi = [c.get("no") for c in claims if re.search(r"\.\s+\S", c.get("text", "").strip().rstrip("."))]
    out.append(_r("each_claim_single_sentence", not multi, {"claims": multi}))
    bad_form = [c.get("no") for c in claims[1:] if "özelliği" not in tr_lower(c.get("text", ""))]
    out.append(_r("dependent_claims_turkish_form", not bad_form, {"invalid": bad_form}))
    suffix = [c.get("no") for c in claims if re.search(r"\)\s*'", c.get("text", ""))]
    out.append(_r("no_suffix_after_reference_numeral", not suffix, {"claims": suffix}))
    return out


def check_specification(spec: dict, claims: list[dict], approved: list[dict], prior_art: list[str] = ()) -> list[dict]:
    empty = [k for k in SECTIONS if k != "sekillerin_aciklamasi" and not spec.get(k)]
    out = [_r("required_sections_present", not empty, {"empty_or_missing": empty})]
    listed = {str(r.get("ref")) for r in spec.get("referans_numaralari") or [] if isinstance(r, dict)}
    claim_refs = set(_REF.findall(" ".join(c.get("text", "") for c in claims)))
    out.append(_r("reference_list_covers_claims", claim_refs <= listed, {"missing": sorted(claim_refs - listed)}))
    detail = spec.get("detayli_aciklama") or ""
    missing = [e["term"] for e in approved if not stem_in(e["term"], detail)]
    out.append(_r("approved_terms_described", not missing, {"missing": missing}))
    known = {str(e["ref"]) for e in approved if e.get("ref")}
    body = " ".join(str(v) for k, v in spec.items() if k != "referans_numaralari")
    unknown = sorted(set(_REF.findall(body)) - known)
    out.append(_r("spec_reference_numerals_known", not unknown, {"unknown": unknown}))
    # Mentions can be legitimate (e.g. "mekanik göstergeye ihtiyaç duyulmadan"); this flags them for the critic/reviewer.
    leaked = [p for p in prior_art if p and phrase_in(p, detail + " " + (spec.get("kisa_aciklama") or ""))]
    out.append(_r("prior_art_not_mentioned_in_invention_description", not leaked, {"found": leaked}))
    return out


def summary(checks: list[dict]) -> dict:
    return {"passed": sum(c["passed"] for c in checks), "total": len(checks), "failed": [c["name"] for c in checks if not c["passed"]]}
