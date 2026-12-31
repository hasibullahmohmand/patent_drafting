"""Prior-art & search report comparison analysis strictly separated from corporate RAG (Paket 6).

Never issues patentability, novelty, or inventive-step legal rulings; all distinguishing
feature candidates remain advisory until explicitly approved by the patent expert.
"""

import math
import re
from collections.abc import Callable
from typing import Literal

from pydantic import Field

from packages.documents.parsing import SourceSpan
from packages.domain.base import DomainModel
from packages.drafting.claims import ProtectionTarget
from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
)

_TOKEN_RE = re.compile(r"[a-zçğıöşüA-ZÇĞİÖŞÜ0-9]{3,}")
_TR_FOLD = str.maketrans("çğıöşü", "cgiosu")

_NEGATION_PATTERNS = (
    re.compile(r"\b\w+(?:mez|maz)\b"),
    re.compile(
        r"\b(?:yoktur|degildir|bulunmaz|icermez|olmadan|haricinde|absent|lacks|"
        r"without|not\s+present|does\s+not|do\s+not|no\s+\w+)\b"
    ),
)

_CONCEPT_CANONICAL: dict[str, str] = {
    "isi": "sicaklik",
    "termal": "sicaklik",
    "sicakligi": "sicaklik",
    "sicakligini": "sicaklik",
    "algilayici": "sensor",
    "algilayicisi": "sensor",
    "sensoru": "sensor",
    "tespit": "olcum",
    "olcer": "olcum",
    "olcen": "olcum",
    "olcumu": "olcum",
    "basinci": "basinc",
    "basincini": "basinc",
    "degerini": "deger",
}


def _fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().translate(_TR_FOLD)


def _has_negation(text: str) -> bool:
    folded = _fold(text)
    return any(p.search(folded) is not None for p in _NEGATION_PATTERNS)


def _norm_tokens(text: str) -> set[str]:
    folded = _fold(text)
    out: set[str] = set()
    for m in _TOKEN_RE.finditer(folded):
        tok = m.group(0)
        out.add(_CONCEPT_CANONICAL.get(tok, tok))
    return out


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


_CLAUSE_SPLIT_RE = re.compile(
    r"[.;!?]+|\s+(?:ve|fakat|ancak|ama|oysa|but|whereas|while)\s+|,\s+",
    re.IGNORECASE,
)


def _split_clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]


class PriorArtElement(DomainModel):
    """Structured technical feature extracted from an external prior-art clause."""

    prior_element_id: str = Field(min_length=1)
    reference_doc_label: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    polarity: Literal["positive", "negative"] = "positive"
    source_span_id: str = Field(min_length=1)
    is_current_invention_fact: Literal[False] = False


class FeatureComparisonRow(DomainModel):
    """Feature-by-feature comparison between current invention and a prior-art document."""

    row_id: str = Field(min_length=1)
    invention_element_id: str = Field(min_length=1)
    invention_feature: str = Field(min_length=1)
    prior_art_excerpt: str | None = None
    prior_art_span_id: str | None = None
    comparison_status: Literal["similar", "different", "uncertain", "unproven"]
    rationale: str = Field(min_length=1)
    overlap_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class DistinguishingFeatureCandidate(DomainModel):
    """Candidate distinguishing feature backed by current-invention source evidence."""

    candidate_id: str = Field(min_length=1)
    element_id: str = Field(min_length=1)
    feature_summary: str = Field(min_length=1)
    evidence_source_ids: tuple[str, ...] = Field(min_length=1)
    rationale: str = Field(min_length=1)
    requires_expert_approval: Literal[True] = True


class PriorArtComparisonReport(DomainModel):
    """Versioned prior-art comparison strictly separated from corporate terminology RAG."""

    project_key: str = Field(min_length=1)
    analysis_version: int = Field(ge=1)
    reference_doc_label: str = Field(min_length=1)
    prior_elements: tuple[PriorArtElement, ...] = ()
    comparison_matrix: tuple[FeatureComparisonRow, ...] = ()
    distinguishing_candidates: tuple[DistinguishingFeatureCandidate, ...] = ()
    status: Literal["in_review", "approved", "stale"] = "in_review"
    approved_by: str | None = None
    version_number: int = Field(default=1, ge=1)
    legal_disclaimer: str = (
        "Bu karşılaştırma yalnızca teknik özellik fark adaylarını sunar; kesin yenilik, "
        "buluş basamağı veya patentlenebilirlik kararı patent uzmanına aittir."
    )

    def approve(self, *, expert_id: str) -> "PriorArtComparisonReport":
        if not expert_id.strip():
            raise ValueError("expert_id is required to approve prior-art comparison.")
        if self.status == "stale":
            raise ValueError(
                "Cannot approve a stale prior-art comparison report; rerun against "
                "the current analysis version first."
            )
        return PriorArtComparisonReport.model_validate(
            {
                **self.model_dump(mode="python"),
                "status": "approved",
                "approved_by": expert_id.strip(),
                "version_number": self.version_number + 1,
            }
        )

    def to_protection_targets(self) -> tuple[ProtectionTarget, ...]:
        """Convert approved distinguishing candidates into draft protection strategy targets."""
        if self.status != "approved" or self.approved_by is None:
            raise ValueError(
                "Prior-art comparison must be approved by an expert before transferring "
                "distinguishing features to protection strategy."
            )
        targets: list[ProtectionTarget] = []
        for idx, cand in enumerate(self.distinguishing_candidates, start=1):
            targets.append(
                ProtectionTarget(
                    target_id=f"pa-target-{idx}",
                    title=cand.feature_summary[:120],
                    priority="essential" if idx == 1 else "preferred",
                    element_ids=(cand.element_id,),
                    rationale=f"Prior-art ({self.reference_doc_label}): {cand.rationale}",
                )
            )
        return tuple(targets)


class PriorArtAnalysisService:
    """Compare verified invention features against prior-art clauses with clause-scoped negation."""

    def analyze(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        reference_doc_label: str,
        prior_art_spans: tuple[SourceSpan, ...],
        embed_fn: Callable[[tuple[str, ...]], tuple[tuple[float, ...], ...]] | None = None,
    ) -> PriorArtComparisonReport:
        if not prior_art_spans:
            raise ValueError("At least one parsed prior-art span is required.")

        # Extract clause-level prior-art features (never treat a whole paragraph as one element,
        # and scope negation strictly to the clause where it occurs!).
        prior_elements: list[PriorArtElement] = []
        clause_entries: list[tuple[SourceSpan, str, set[str], bool]] = []
        el_counter = 0
        for sp in prior_art_spans:
            clauses = _split_clauses(sp.text) or [sp.text]
            for clause in clauses:
                el_counter += 1
                c_toks = _norm_tokens(clause)
                c_neg = _has_negation(clause)
                clause_entries.append((sp, clause, c_toks, c_neg))
                prior_elements.append(
                    PriorArtElement(
                        prior_element_id=f"pa-el-{el_counter}",
                        reference_doc_label=reference_doc_label,
                        name=sp.section or f"Prior Clause {el_counter}",
                        description=clause[:240],
                        polarity="negative" if c_neg else "positive",
                        source_span_id=sp.span_id,
                    )
                )

        clause_vectors: tuple[tuple[float, ...], ...] | None = None
        if embed_fn is not None and clause_entries:
            clause_vectors = embed_fn(tuple(c[1] for c in clause_entries))

        rows: list[FeatureComparisonRow] = []
        candidates: list[DistinguishingFeatureCandidate] = []
        row_idx = 0
        cand_idx = 0

        for el in snapshot.elements:
            if el.status != EpistemicStatus.VERIFIED:
                continue
            feature_text = (
                f"{el.canonical_name}: {el.technical_function}"
                if el.technical_function
                else el.canonical_name
            )
            inv_negated = _has_negation(feature_text)
            inv_tokens = _norm_tokens(feature_text)
            for p in el.properties:
                if p.status == EpistemicStatus.VERIFIED:
                    inv_tokens |= _norm_tokens(f"{p.name} {p.value}")

            inv_vec = embed_fn((feature_text,))[0] if embed_fn is not None else None

            # Find best matching clause AND check if an explicit negation clause overrides
            # the exact same feature (e.g. "fakat bu özellik sistemde bulunmaz").
            best_score = 0.0
            best_span: SourceSpan | None = None
            best_clause = ""
            best_negated = False
            best_is_anaphoric_neg = False

            for idx, (sp, clause, c_toks, c_neg) in enumerate(clause_entries):
                lex_ratio = (
                    len(inv_tokens & c_toks) / max(1, len(inv_tokens))
                    if inv_tokens and c_toks
                    else 0.0
                )
                sem_score = (
                    max(0.0, _cosine(inv_vec, clause_vectors[idx]))
                    if inv_vec is not None and clause_vectors is not None
                    else 0.0
                )
                combined = max(lex_ratio, sem_score)
                if combined > best_score:
                    best_score = combined
                    best_span = sp
                    best_clause = clause
                    best_negated = c_neg

            # Detect explicit anaphoric negation in the immediately following clause of the
            # same span (e.g. "Sensör sıcaklığı ölçer fakat bu özellik sistemde bulunmaz.")
            if best_span is not None and not best_negated:
                span_clauses = [c for c in clause_entries if c[0].span_id == best_span.span_id]
                anaphora_refs = (
                    "bu ozellik",
                    "bu unsur",
                    "sistemde bulunmaz",
                    "this feature",
                )
                for c_idx, (_sp, clause, _toks, _c_neg) in enumerate(span_clauses):
                    if clause == best_clause and c_idx + 1 < len(span_clauses):
                        next_clause = span_clauses[c_idx + 1][1]
                        next_neg = span_clauses[c_idx + 1][3]
                        nf = _fold(next_clause)
                        if next_neg and any(ref in nf for ref in anaphora_refs):
                            best_is_anaphoric_neg = True
                            break

            effective_negated = best_negated or best_is_anaphoric_neg

            if best_span is not None and best_score >= 0.25 and (inv_negated != effective_negated):
                comp_status: Literal["similar", "different", "uncertain", "unproven"] = "different"
                rationale = (
                    "Referans belgedeki ilgili cümlede bu teknik özellik olumsuzlanmıştır "
                    "(polarite farkı); benzer kabul edilemez."
                )
            elif best_score >= 0.55 and best_span is not None:
                comp_status = "similar"
                rationale = (
                    f"Referans belgede yüksek kavram/anlam örtüşmesi ({best_score:.2f}); "
                    "benzer teknik unsur mevcut olabilir."
                )
            elif best_score >= 0.25 and best_span is not None:
                comp_status = "uncertain"
                rationale = (
                    f"Kısmi anlamsal/kavramsal örtüşme ({best_score:.2f}); "
                    "teknik eşdeğerlik uzman incelemesi gerektirir."
                )
            else:
                comp_status = "unproven"
                rationale = (
                    "Referans belgede açık karşılık doğrulanamadı; "
                    "teknik farklılık uzman tarafından teyit edilmelidir."
                )

            row_idx += 1
            rows.append(
                FeatureComparisonRow(
                    row_id=f"cmp-{row_idx}",
                    invention_element_id=el.element_id,
                    invention_feature=feature_text,
                    prior_art_excerpt=best_clause[:200] if best_clause else None,
                    prior_art_span_id=best_span.span_id if best_span else None,
                    comparison_status=comp_status,
                    rationale=rationale,
                    overlap_ratio=round(min(1.0, best_score), 4),
                )
            )

            if comp_status in ("different", "unproven"):
                cand_idx += 1
                ev_sources = tuple(
                    dict.fromkeys(ev.source_reference.source_id for ev in el.evidence)
                )
                candidates.append(
                    DistinguishingFeatureCandidate(
                        candidate_id=f"dist-{cand_idx}",
                        element_id=el.element_id,
                        feature_summary=feature_text,
                        evidence_source_ids=ev_sources,
                        rationale=rationale,
                    )
                )

        return PriorArtComparisonReport(
            project_key=snapshot.project_key,
            analysis_version=snapshot.version_number,
            reference_doc_label=reference_doc_label,
            prior_elements=tuple(prior_elements),
            comparison_matrix=tuple(rows),
            distinguishing_candidates=tuple(candidates),
            status="in_review",
        )
