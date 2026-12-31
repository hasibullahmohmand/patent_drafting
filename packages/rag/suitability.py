"""Contextual technical suitability evaluation and reranking (DEV-016).

Strictly separates retrieval relevance from technical suitability. Corporate
patent definitions are suggestions only and never verified facts of the
current invention.
"""

import re
from typing import Annotated, Literal, Protocol

from pydantic import Field

from packages.domain.enums import RetrievalMethod
from packages.domain.raw_sources import NonEmptyString, PositiveInteger, RawSourceModel
from packages.rag.name_index import same_kind
from packages.rag.tokenizer import normalize_lexical_text

SuitabilityVerdict = Literal[
    "suitable",
    "partially_suitable",
    "unsuitable",
    "needs_expert_review",
]

_WORD_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ]{3,}")
_LIMITATION_MARKERS = (
    "yalnızca",
    "sadece",
    "en az",
    "en fazla",
    "sabit",
    "zorunlu",
    "only",
    "at least",
    "at most",
)


_STEM_LENGTH = 5


def _tokenize_terms(text: str) -> set[str]:
    return {m.group(0) for m in _WORD_RE.finditer(normalize_lexical_text(text))}


def _coverage(wanted: set[str], available: set[str]) -> float:
    """Share of wanted terms present in the text, tolerating Turkish inflection.

    "basıncı" and "basınç" share a stem; short words must match exactly.
    """
    stems = {t[:_STEM_LENGTH] for t in available if len(t) >= _STEM_LENGTH}
    hits = sum(
        1
        for t in wanted
        if t in available or (len(t) >= _STEM_LENGTH and t[:_STEM_LENGTH] in stems)
    )
    return hits / len(wanted)


class TargetElementContext(RawSourceModel):
    """Verified technical context of a current invention element."""

    element_name: NonEmptyString
    category: str | None = None
    technical_function: str | None = None
    properties: tuple[str, ...] = ()
    related_elements: tuple[str, ...] = ()
    invention_context: str | None = None
    technical_problem: str | None = None
    operating_conditions: tuple[str, ...] = ()


class CandidateDefinitionContext(RawSourceModel):
    """Corporate retrieval candidate evaluated for technical suitability."""

    representation_id: PositiveInteger
    definition_id: PositiveInteger
    source_file_name: NonEmptyString
    element_name: NonEmptyString
    definition_text: NonEmptyString
    context_terms: tuple[str, ...] = ()
    retrieval_rank: PositiveInteger
    retrieval_method: RetrievalMethod


class SuitabilityAssessment(RawSourceModel):
    """Model-independent technical suitability evaluation output.

    Keeps terminological similarity, technical suitability, and retrieval rank
    strictly separate; never presents scores as patentability or legal certainty.
    """

    candidate: CandidateDefinitionContext
    verdict: SuitabilityVerdict
    suitability_score: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    terminological_similarity: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ] = 0.0
    rationale: NonEmptyString
    matched_aspects: tuple[str, ...] = ()
    unmatched_aspects: tuple[str, ...] = ()
    unmatched_limitations: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    requires_expert_review: bool = True
    evaluation_source: Literal["heuristic_baseline", "llm_evaluator"] = "heuristic_baseline"
    expert_validated: bool = False


class SuitabilityEvaluator(Protocol):
    """Provider-independent contract for technical suitability assessment."""

    def evaluate(
        self,
        target: TargetElementContext,
        candidate: CandidateDefinitionContext,
    ) -> SuitabilityAssessment: ...


class DeterministicSuitabilityEvaluator:
    """Transparent lexical/structural baseline suitability evaluator.

    Detects functional/property/context overlap and flags potential extra
    technical limitations in historical definitions so they are never silently
    adopted into the current invention.
    """

    def evaluate(
        self,
        target: TargetElementContext,
        candidate: CandidateDefinitionContext,
    ) -> SuitabilityAssessment:
        same_name = (
            normalize_lexical_text(target.element_name).strip()
            == normalize_lexical_text(candidate.element_name).strip()
        )
        name_tokens = _tokenize_terms(target.element_name)
        cand_name_tokens = _tokenize_terms(candidate.element_name)
        term_sim = round(
            len(name_tokens & cand_name_tokens) / max(1, len(name_tokens | cand_name_tokens)),
            4,
        )

        # Insufficient technical context -> explicitly return needs_expert_review
        has_technical_context = bool(
            target.technical_function
            or target.properties
            or target.related_elements
            or target.operating_conditions
            or target.technical_problem
        )
        if not has_technical_context:
            return SuitabilityAssessment(
                candidate=candidate,
                verdict="needs_expert_review",
                suitability_score=0.0,
                terminological_similarity=term_sim,
                rationale=(
                    "Insufficient verified technical context (function, properties, or "
                    "conditions missing); expert review is required to assess suitability."
                ),
                matched_aspects=("exact_element_name",) if same_name else (),
                unmatched_aspects=("missing_target_technical_context",),
                requires_expert_review=True,
                evaluation_source="heuristic_baseline",
                expert_validated=False,
            )

        cand_tokens = _tokenize_terms(
            f"{candidate.definition_text} " + " ".join(candidate.context_terms)
        )

        # Evaluate distinct technical axes (not just element name!)
        axes: list[tuple[str, str]] = []
        if target.technical_function:
            axes.append(("function", target.technical_function))
        if target.properties:
            axes.append(("properties", " ".join(target.properties)))
        if target.related_elements:
            axes.append(("relations", " ".join(target.related_elements)))
        if target.operating_conditions:
            axes.append(("conditions", " ".join(target.operating_conditions)))
        if target.invention_context:
            axes.append(("context", target.invention_context))

        matched_aspects: list[str] = []
        unmatched_aspects: list[str] = []
        axis_scores: list[float] = []

        if same_name:
            matched_aspects.append("exact_element_name")

        for axis_name, axis_text in axes:
            axis_tokens = _tokenize_terms(axis_text)
            if not axis_tokens:
                continue
            ratio = _coverage(axis_tokens, cand_tokens)
            axis_scores.append(ratio)
            if ratio >= 0.25:
                matched_aspects.append(f"{axis_name}_aligned")
            else:
                unmatched_aspects.append(f"{axis_name}_mismatch")

        score = round(sum(axis_scores) / max(1, len(axis_scores)), 4)

        target_lower = " ".join(text for _, text in axes).lower()
        cand_lower = candidate.definition_text.lower()
        unmatched_limitations = tuple(
            f"Candidate definition contains restrictive marker '{marker}' not confirmed in target."
            for marker in _LIMITATION_MARKERS
            if marker in cand_lower and marker not in target_lower
        )

        conflicts: list[str] = []
        if same_name and "function_mismatch" in unmatched_aspects:
            conflicts.append(
                "Same element name but different technical function in historical definition."
            )

        if conflicts:
            verdict: SuitabilityVerdict = "needs_expert_review"
            rationale = (
                "Element name matches terminologically, but technical function differs; "
                "not suitable without expert re-definition."
            )
        elif unmatched_limitations and score >= 0.35:
            verdict = "partially_suitable"
            rationale = (
                "Technical overlap detected, but candidate definition includes "
                "additional restrictive limitations requiring expert review."
            )
        elif score >= 0.45:
            verdict = "suitable"
            rationale = (
                "Strong multi-axis technical alignment (function/properties/context); "
                "advisory only, pending expert approval."
            )
        elif score >= 0.2:
            verdict = "partially_suitable"
            rationale = (
                "Partial technical overlap; verify functional and structural equivalence."
            )
        elif same_kind(target.element_name, candidate.element_name):
            verdict = "needs_expert_review"
            rationale = "Same kind of part, but few shared words; compare the technical function."
        else:
            verdict = "unsuitable"
            rationale = (
                "Low technical overlap despite lexical/semantic retrieval similarity; "
                "same element name does not guarantee identical technical meaning."
            )

        return SuitabilityAssessment(
            candidate=candidate,
            verdict=verdict,
            suitability_score=score,
            terminological_similarity=term_sim,
            rationale=rationale,
            matched_aspects=tuple(matched_aspects),
            unmatched_aspects=tuple(unmatched_aspects),
            unmatched_limitations=unmatched_limitations,
            conflicts=tuple(conflicts),
            requires_expert_review=True,
            evaluation_source="heuristic_baseline",
            expert_validated=False,
        )


class SuitabilityRerankingService:
    """Label retrieval candidates; the search decides their order.

    Shared words are too weak a sign to sort by: on our 17 reports that order moved records of
    another kind of part above the right one.
    """

    def __init__(self, evaluator: SuitabilityEvaluator | None = None) -> None:
        self._evaluator = evaluator or DeterministicSuitabilityEvaluator()

    def rerank(
        self,
        target: TargetElementContext,
        candidates: tuple[CandidateDefinitionContext, ...],
    ) -> tuple[SuitabilityAssessment, ...]:
        ordered = sorted(candidates, key=lambda c: (c.retrieval_rank, c.representation_id))
        assessments = [
            self._evaluator.evaluate(target, candidate)
            for candidate in ordered
        ]
        return tuple(assessments)
