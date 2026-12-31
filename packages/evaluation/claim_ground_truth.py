"""Phase 5.7 — Reproducible Ground Truth İSTEMLER extraction from application_as_filed.pdf.

Strictly evaluation-only: ground truth claims are NEVER loaded into generation agents,
prompts, or generation caches. Preserves raw extracted text separately from normalized
evaluation text and flags anomalies without silently mutating the original PDF content.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

from packages.domain.claims import (
    ClaimStyle,
    ClaimType,
    DependencyMode,
    parse_turkish_claim_dependencies,
)
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

DEV_GROUND_TRUTH_SPECS: dict[str, dict[str, Any]] = {
    "P0257": {"page_range": (14, 16), "expected_count": 15, "pdf_name": "application_as_filed.pdf"},
    "P0271": {"page_range": (10, 10), "expected_count": 4, "pdf_name": "application_as_filed.pdf"},
    "P0485": {"page_range": (11, 12), "expected_count": 10, "pdf_name": "application_as_filed.pdf"},
    "P0209": {"page_range": (14, 17), "expected_count": 15, "pdf_name": "application_as_filed.pdf"},
    "P0262": {"page_range": (17, 20), "expected_count": 15, "pdf_name": "application_as_filed.pdf"},
}

HOLDOUT_GROUND_TRUTH_SPECS: dict[str, dict[str, Any]] = {
    "P0400": {"page_range": (10, 12), "expected_count": 12, "pdf_name": "application_as_filed-P0400.pdf"},
}

ALL_GROUND_TRUTH_SPECS: dict[str, dict[str, Any]] = {
    **DEV_GROUND_TRUTH_SPECS,
    **HOLDOUT_GROUND_TRUTH_SPECS,
}


class GroundTruthAnomaly(BaseModel):
    """Flagged anomaly (reference mismatch, typo, ambiguous dep) without mutating raw text."""

    model_config = ConfigDict(extra="forbid")

    anomaly_type: Literal["reference_inconsistency", "dependency_warning", "style_variant", "extraction_note"]
    claim_number: int | None = None
    description: str


class GroundTruthClaim(BaseModel):
    """Single extracted ground truth patent claim."""

    model_config = ConfigDict(extra="forbid")

    claim_number: int
    claim_type: ClaimType
    depends_on_numbers: list[int] = Field(default_factory=list)
    dependency_mode: DependencyMode | None = None
    dependency_phrase: str | None = None
    claim_style: ClaimStyle | Literal["other"] = "ile_karakterize_edilen"
    raw_text: str
    normalized_text: str
    reference_identifiers: list[str] = Field(default_factory=list)
    term_ref_pairs: list[tuple[str, str]] = Field(default_factory=list)


class PatentGroundTruthClaims(BaseModel):
    """Complete extracted ground truth İSTEMLER for one patent."""

    model_config = ConfigDict(extra="forbid")

    patent_id: str
    source_pdf_path: str
    pdf_sha256: str
    page_range: tuple[int, int]
    expected_claim_count: int | None = None
    extracted_claim_count: int = 0
    independent_count: int = 0
    dependent_count: int = 0
    primary_style: ClaimStyle | Literal["other"] = "ile_karakterize_edilen"
    claims: list[GroundTruthClaim] = Field(default_factory=list)
    anomalies: list[GroundTruthAnomaly] = Field(default_factory=list)
    is_holdout: bool = False


_HEADER_CODE_RE = re.compile(r"^\s*\d{3,6}\s*/\s*TR\s*$", re.IGNORECASE)
_PAGE_NUM_RE = re.compile(r"^\s*\d{1,3}\s*$")
_STOP_SECTION_RE = re.compile(r"^\s*(?:ÖZET|OZET|ŞEKİLLER|SEKILLER|ABSTRACT)\s*$", re.IGNORECASE)
_CLAIM_START_RE = re.compile(r"^\s*(\d{1,2})\.\s+(.*)$")
_RIGHT_MARGIN_NUM_RE = re.compile(r"\s+(?:5|10|15|20|25|30|35|40)\s*$")
_TERM_REF_RE = re.compile(r"([a-zçğıöşüA-ZÇĞİÖŞÜ]+(?:\s+[a-zçğıöşüA-ZÇĞİÖŞÜ]+){0,2})\s*\(([0-9]+[a-zA-Z]?|[A-Z]{1,2}'?|θ|β|α)\)")
_REF_ID_RE = re.compile(r"\(([0-9]+[a-zA-Z]?|[A-Z]{1,2}'?|θ|β|α)\)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_claim_text_for_eval(text: str) -> str:
    """Create normalized comparison representation (lowercase Turkish, no punctuation/extra space)."""
    s = normalize_turkish(text or "")
    s = re.sub(r"[^\wçğıöşü\s]", " ", s)
    return collapse_whitespace(s).lower()


def _clean_page_lines(raw_page_text: str) -> list[str]:
    """Strip PDF headers, page numbers, and embedded right-margin 5-line counters."""
    cleaned: list[str] = []
    for raw_line in (raw_page_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _HEADER_CODE_RE.match(line):
            continue
        if _PAGE_NUM_RE.match(line):
            continue
        # Remove right-margin Turkish Patent Office line numbers (5, 10, 15, 20, ...)
        line = _RIGHT_MARGIN_NUM_RE.sub("", line).strip()
        if not line:
            continue
        if _PAGE_NUM_RE.match(line):
            continue
        cleaned.append(line)
    return cleaned


def _parse_claims_from_lines(lines: Sequence[str]) -> list[tuple[int, str]]:
    """Split cleaned lines from the İSTEMLER section into (claim_number, raw_text) pairs."""
    started = False
    claims: list[tuple[int, list[str]]] = []
    expected_next = 1

    for line in lines:
        if not started:
            if re.match(r"^\s*İSTEMLER\s*$", line, re.IGNORECASE) or re.match(r"^\s*ISTEMLER\s*$", line, re.IGNORECASE):
                started = True
                continue
            # Also tolerate starting directly with "1. " on the known claim page
            m1 = _CLAIM_START_RE.match(line)
            if m1 and int(m1.group(1)) == 1:
                started = True
            else:
                continue

        if _STOP_SECTION_RE.match(line):
            break

        m = _CLAIM_START_RE.match(line)
        if m:
            num = int(m.group(1))
            rest = m.group(2).strip()
            # Ensure we only start a new claim when number matches expected_next (prevents bullets/numbers inside claim text)
            if num == expected_next and rest:
                claims.append((num, [rest]))
                expected_next += 1
                continue

        if claims:
            claims[-1][1].append(line)

    out: list[tuple[int, str]] = []
    for num, parts in claims:
        # Join wrapped lines; fix hyphenated line breaks cleanly
        joined = ""
        for p in parts:
            if not joined:
                joined = p
            elif joined.endswith("-") and len(joined) >= 2 and joined[-2].isalpha():
                joined = joined[:-1] + p
            else:
                joined = f"{joined} {p}"
        joined = collapse_whitespace(joined)
        out.append((num, joined))
    return out


def _detect_claim_style(text: str) -> ClaimStyle | Literal["other"]:
    norm = normalize_turkish(text)
    if "ile karakterize edilen" in norm or "karakterize edilir" in norm:
        return "ile_karakterize_edilen"
    if "olup ozelligi" in norm or "olup özelliği" in text.lower():
        return "olup_ozelligi"
    return "other"


def _detect_anomalies(claims: Sequence[GroundTruthClaim]) -> list[GroundTruthAnomaly]:
    anomalies: list[GroundTruthAnomaly] = []
    term_to_refs: dict[str, set[str]] = defaultdict(set)
    term_to_claims: dict[str, list[tuple[int, str]]] = defaultdict(list)

    for c in claims:
        if c.claim_style == "olup_ozelligi":
            anomalies.append(
                GroundTruthAnomaly(
                    anomaly_type="style_variant",
                    claim_number=c.claim_number,
                    description="Uses alternative 'olup özelliği' construction instead of default 'ile karakterize edilen'.",
                )
            )
        if "yukardaki" in c.raw_text.lower():
            anomalies.append(
                GroundTruthAnomaly(
                    anomaly_type="dependency_warning",
                    claim_number=c.claim_number,
                    description="Contains spelling variant 'yukardaki' in ground truth dependency wording.",
                )
            )
        for dep in c.depends_on_numbers:
            if dep >= c.claim_number:
                anomalies.append(
                    GroundTruthAnomaly(
                        anomaly_type="dependency_warning",
                        claim_number=c.claim_number,
                        description=f"Ground truth references non-preceding claim {dep}.",
                    )
                )
        for term, ref in c.term_ref_pairs:
            # Skip generic short particles
            last_word = normalize_turkish(term.split()[-1])
            if len(last_word) < 3:
                continue
            # Use last single noun token only for conservative mismatch flagging
            if last_word in {"bir", "olan", "ile", "icin", "için", "veya", "uzere", "üzere"}:
                continue
            term_to_refs[last_word].add(ref)
            term_to_claims[last_word].append((c.claim_number, ref))

    # Flag obvious conflicting reference identifiers for the same standalone element word
    for word, refs in sorted(term_to_refs.items()):
        if len(refs) > 1 and word in {"eyleyici", "eyleyiciye", "goruntu", "görüntü", "grubu"}:
            pairs = sorted(set(term_to_claims[word]))
            anomalies.append(
                GroundTruthAnomaly(
                    anomaly_type="reference_inconsistency",
                    claim_number=pairs[0][0] if pairs else None,
                    description=f"Potential GT reference inconsistency for term {word!r}: refs={sorted(refs)} seen at {pairs}.",
                )
            )
    return anomalies


def _find_patent_pdf(patent_id: str, eval_root: Path, pdf_name: str | None = None) -> Path:
    code = patent_id.strip().upper()
    if not eval_root.is_dir():
        raise FileNotFoundError(f"Evaluation root directory not found: {eval_root}")
    for child in sorted(eval_root.iterdir()):
        if not child.is_dir() or child.name.lower() == "prepared":
            continue
        if code in child.name.upper():
            if pdf_name:
                cand = child / pdf_name
                if cand.is_file():
                    return cand
            for fallback in ("application_as_filed.pdf", f"application_as_filed-{code}.pdf"):
                cand = child / fallback
                if cand.is_file():
                    return cand
            matches = sorted(child.glob("*application_as_filed*.pdf"))
            if matches:
                return matches[0]
    # Also check direct file under eval_root
    if pdf_name and (eval_root / pdf_name).is_file():
        return eval_root / pdf_name
    raise FileNotFoundError(f"Ground truth PDF for {code!r} not found under {eval_root}.")


def extract_patent_ground_truth_claims(
    patent_id: str,
    *,
    eval_root: Path | str = Path("data/evaluation"),
    pdf_path: Path | str | None = None,
    page_range: tuple[int, int] | None = None,
    expected_claim_count: int | None = None,
) -> PatentGroundTruthClaims:
    """Extract only the İSTEMLER section from a patent's application_as_filed.pdf."""
    code = patent_id.strip().upper()
    spec = ALL_GROUND_TRUTH_SPECS.get(code, {})
    eff_pages = page_range or spec.get("page_range")
    eff_expected = expected_claim_count if expected_claim_count is not None else spec.get("expected_count")
    resolved_pdf = (
        Path(pdf_path)
        if pdf_path is not None
        else _find_patent_pdf(code, Path(eval_root), spec.get("pdf_name"))
    )
    if not resolved_pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {resolved_pdf}")

    reader = PdfReader(str(resolved_pdf))
    total_pages = len(reader.pages)
    if eff_pages is not None:
        start_p = max(1, int(eff_pages[0]))
        end_p = min(total_pages, int(eff_pages[1]))
    else:
        start_p, end_p = 1, total_pages

    all_lines: list[str] = []
    for p_idx in range(start_p - 1, end_p):
        page_text = reader.pages[p_idx].extract_text() or ""
        all_lines.extend(_clean_page_lines(page_text))

    parsed_pairs = _parse_claims_from_lines(all_lines)
    claims: list[GroundTruthClaim] = []
    style_counts: dict[str, int] = defaultdict(int)

    for num, raw_text in parsed_pairs:
        deps, dep_mode, matched_phrases = parse_turkish_claim_dependencies(raw_text, num)
        # Filter out self/future noise only if matched phrase clearly failed; keep raw intact
        if num == 1:
            c_type: ClaimType = "independent"
            deps = []
            dep_mode = None
            dep_phrase = None
        else:
            c_type = "dependent" if deps else "independent"
            dep_phrase = matched_phrases[0] if matched_phrases else None

        style = _detect_claim_style(raw_text)
        style_counts[style] += 1
        refs = sorted(set(_REF_ID_RE.findall(raw_text)))
        term_refs = [(m.group(1).strip(), m.group(2).strip()) for m in _TERM_REF_RE.finditer(raw_text)]
        claims.append(
            GroundTruthClaim(
                claim_number=num,
                claim_type=c_type,
                depends_on_numbers=deps,
                dependency_mode=dep_mode,
                dependency_phrase=dep_phrase,
                claim_style=style,
                raw_text=raw_text,
                normalized_text=normalize_claim_text_for_eval(raw_text),
                reference_identifiers=refs,
                term_ref_pairs=term_refs,
            )
        )

    anomalies = _detect_anomalies(claims)
    primary_style: ClaimStyle | Literal["other"] = "ile_karakterize_edilen"
    if style_counts:
        primary_style = max(style_counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[assignment]

    ind_cnt = sum(1 for c in claims if c.claim_type == "independent")
    dep_cnt = sum(1 for c in claims if c.claim_type == "dependent")

    return PatentGroundTruthClaims(
        patent_id=code,
        source_pdf_path=str(resolved_pdf).replace("\\", "/"),
        pdf_sha256=_sha256_file(resolved_pdf),
        page_range=(start_p, end_p),
        expected_claim_count=eff_expected,
        extracted_claim_count=len(claims),
        independent_count=ind_cnt,
        dependent_count=dep_cnt,
        primary_style=primary_style,
        claims=claims,
        anomalies=anomalies,
        is_holdout=(code in HOLDOUT_GROUND_TRUTH_SPECS),
    )


def extract_all_dev_ground_truth_claims(
    *,
    eval_root: Path | str = Path("data/evaluation"),
) -> tuple[dict[str, PatentGroundTruthClaims], list[str]]:
    """Extract all 5 development ground truth patents with SHA-256 duplicate detection."""
    results: dict[str, PatentGroundTruthClaims] = {}
    seen_hashes: dict[str, str] = {}
    warnings: list[str] = []

    for code in DEV_GROUND_TRUTH_SPECS:
        gt = extract_patent_ground_truth_claims(code, eval_root=eval_root)
        if gt.pdf_sha256 in seen_hashes:
            warnings.append(
                f"Duplicate PDF detected: {code} shares SHA-256 {gt.pdf_sha256[:12]} with {seen_hashes[gt.pdf_sha256]}; skipped."
            )
            continue
        seen_hashes[gt.pdf_sha256] = code
        results[code] = gt
    return results, warnings


def verify_dev_ground_truth_counts(
    extracted: Mapping[str, PatentGroundTruthClaims],
) -> dict[str, Any]:
    """Verify extracted counts against known expert counts (eval verification ONLY)."""
    checks: dict[str, dict[str, Any]] = {}
    total_actual = 0
    total_ind = 0
    total_dep = 0
    all_ok = True

    for code, spec in DEV_GROUND_TRUTH_SPECS.items():
        expected = int(spec["expected_count"])
        gt = extracted.get(code)
        actual = gt.extracted_claim_count if gt else 0
        ok = actual == expected
        if not ok:
            all_ok = False
        total_actual += actual
        if gt:
            total_ind += gt.independent_count
            total_dep += gt.dependent_count
        checks[code] = {
            "expected": expected,
            "actual": actual,
            "independent": gt.independent_count if gt else 0,
            "dependent": gt.dependent_count if gt else 0,
            "passed": ok,
        }

    return {
        "all_passed": all_ok and total_actual == 59 and total_ind == 5 and total_dep == 54,
        "total_extracted": total_actual,
        "expected_total": 59,
        "total_independent": total_ind,
        "total_dependent": total_dep,
        "per_patent": checks,
    }
