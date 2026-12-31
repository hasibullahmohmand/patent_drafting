"""Terminology management, verified context-aware queries, and definition review (Package F)."""

from collections.abc import Mapping
from typing import Literal

from pydantic import Field

from packages.domain.base import DomainModel
from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.ingestion.normalization import normalize_search_key
from packages.knowledge.representation import (
    EpistemicStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.rag.suitability import SuitabilityAssessment


class ApprovedTerms(dict[str, str]):
    """The approved name of every element, with the approved definition next to it."""

    def __init__(
        self, names: Mapping[str, str], *, definitions: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(names)
        self.definitions = dict(definitions or {})


CORPUS_REPRESENTATIONS: dict[str, str] = {
    "A": "DEFINITION_ONLY",
    "B": "NAME_DEFINITION",
    "C": "CONTEXTUAL",
}

QueryVariation = Literal[
    "element_name",
    "element_function",
    "general_technical_knowledge",
    "case_specific_knowledge",
    "typed_properties",
    "technical_relations",
    "combined_context",
]

QUERY_VARIATIONS: tuple[QueryVariation, ...] = (
    "element_name",
    "element_function",
    "general_technical_knowledge",
    "case_specific_knowledge",
    "typed_properties",
    "technical_relations",
    "combined_context",
)


def build_context_query_text(
    *,
    element: UniversalElement,
    snapshot: TechnicalKnowledgeSnapshot,
    variation: QueryVariation = "combined_context",
) -> str:
    """Construct production retrieval query text for a controlled query/context variation."""
    name = element.canonical_name.strip()
    func = (element.technical_function or "").strip()

    general_props = [
        f"{p.name}: {p.value}"
        for p in element.properties
        if p.basis == KnowledgeBasis.COMMON_GENERAL_KNOWLEDGE
    ]
    case_props = [
        f"{p.name}: {p.value}"
        + (f" {p.quantity.unit}" if p.quantity and p.quantity.unit else "")
        + (f" ({p.condition})" if p.condition else "")
        for p in element.properties
        if p.basis == KnowledgeBasis.CASE_SPECIFIC
    ]
    all_props = [
        f"{p.name}: {p.value}"
        + (f" {p.quantity.unit}" if p.quantity and p.quantity.unit else "")
        for p in element.properties
    ]
    relations = [
        f"{p.predicate} {p.object_value}"
        for p in snapshot.propositions
        if p.subject_element_id == element.element_id
    ]

    if variation == "element_name":
        return name
    if variation == "element_function":
        return f"{name} {func}".strip() or name
    if variation == "general_technical_knowledge":
        g_part = "; ".join(general_props) or element.category
        return f"{name} {g_part}".strip()
    if variation == "case_specific_knowledge":
        c_part = "; ".join(case_props) or snapshot.title
        return f"{name} {snapshot.title} {c_part}".strip()
    if variation == "typed_properties":
        p_part = "; ".join(all_props)
        return f"{name} {p_part}".strip() or name
    if variation == "technical_relations":
        r_part = "; ".join(relations)
        return f"{name} {r_part}".strip() or name
    parts = [name]
    if func:
        parts.append(func)
    if all_props:
        parts.append("; ".join(all_props))
    if relations:
        parts.append("; ".join(relations))
    parts.append(snapshot.title)
    return " | ".join(p for p in parts if p)


class ContextAwareQueryBuilder:
    """Build retrieval queries strictly from VERIFIED element context (never unverified/negated)."""

    # 3: the problem of the whole invention is left out; it hid the element behind it.
    POLICY_VERSION = "3"

    def build_query(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        element: UniversalElement,
        representation_type: SearchRepresentationType = SearchRepresentationType.CONTEXTUAL,
        top_k: int = 10,
    ) -> SearchQuery:
        desc_parts: list[str] = []
        if element.technical_function:
            desc_parts.append(element.technical_function)

        # Include ONLY verified properties (exclude unverified, negated, unknown, conflicting)
        for prop in element.properties:
            if prop.status == EpistemicStatus.VERIFIED:
                piece = f"{prop.name}: {prop.value}"
                if prop.condition:
                    piece += f" ({prop.condition})"
                desc_parts.append(piece)

        related_names: list[str] = []
        el_by_id = {e.element_id: e.canonical_name for e in snapshot.elements}

        # Include ONLY verified propositions
        for prop in snapshot.propositions:
            if prop.status != EpistemicStatus.VERIFIED:
                continue
            if prop.subject_element_id == element.element_id:
                rel_piece = f"{prop.predicate} {prop.object_value}"
                if prop.condition:
                    rel_piece += f" [{prop.condition}]"
                desc_parts.append(rel_piece)
                if prop.target_element_id and prop.target_element_id in el_by_id:
                    related_names.append(el_by_id[prop.target_element_id])
            elif (
                prop.target_element_id == element.element_id
                and prop.subject_element_id in el_by_id
            ):
                related_names.append(el_by_id[prop.subject_element_id])

        description = "; ".join(desc_parts) if desc_parts else element.canonical_name
        context_terms = tuple(dict.fromkeys(related_names))

        return SearchQuery(
            element_name=element.canonical_name,
            technical_description=description,
            context_terms=context_terms,
            patent_title=snapshot.title,
            representation_type=representation_type,
            top_k=top_k,
        )


class CorporateElementSuggestion(DomainModel):
    """Corporate suggestion preserving source provenance, hybrid scores, and suitability."""

    element_id: str
    source_file_name: str
    definition_id: int
    representation_id: int
    suggested_term: str
    corporate_definition: str
    retrieval_rank: int
    suitability_verdict: str
    suitability_rationale: str
    unmatched_limitations: tuple[str, ...] = ()
    retrieval_method: str = "bm25"
    lexical_rank: int | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    dense_similarity: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    # Place of its patent among the patents nearest to the invention, if it is one of them.
    selected_patent_rank: int | None = None
    patent_title: str | None = None
    excel_sheet_name: str | None = None
    excel_row_number: int | None = None
    match_kind: str = "hybrid"
    is_verified_invention_fact: Literal[False] = False

    @classmethod
    def from_assessment(
        cls,
        element_id: str,
        assessment: SuitabilityAssessment,
        *,
        retrieval_method: str | None = None,
        lexical_rank: int | None = None,
        lexical_score: float | None = None,
        dense_rank: int | None = None,
        dense_similarity: float | None = None,
        fused_score: float | None = None,
        rerank_score: float | None = None,
        selected_patent_rank: int | None = None,
        patent_title: str | None = None,
        excel_sheet_name: str | None = None,
        excel_row_number: int | None = None,
        match_kind: str = "hybrid",
    ) -> "CorporateElementSuggestion":
        cand = assessment.candidate
        return cls(
            element_id=element_id,
            source_file_name=cand.source_file_name,
            definition_id=cand.definition_id,
            representation_id=cand.representation_id,
            suggested_term=cand.element_name,
            corporate_definition=cand.definition_text,
            retrieval_rank=cand.retrieval_rank,
            suitability_verdict=assessment.verdict,
            suitability_rationale=assessment.rationale,
            unmatched_limitations=assessment.unmatched_limitations,
            retrieval_method=retrieval_method or cand.retrieval_method.value,
            lexical_rank=lexical_rank,
            lexical_score=lexical_score,
            dense_rank=dense_rank,
            dense_similarity=dense_similarity,
            fused_score=fused_score,
            rerank_score=rerank_score,
            selected_patent_rank=selected_patent_rank,
            patent_title=patent_title,
            excel_sheet_name=excel_sheet_name,
            excel_row_number=excel_row_number,
            match_kind=match_kind,
        )


class ElementDefinitionProposal(DomainModel):
    """Separates general, corporate-example, and invention-verified definitions."""

    element_id: str
    knowledge_version: int = Field(ge=1)
    canonical_term: str
    aliases: tuple[str, ...] = ()
    rejected_terms: tuple[str, ...] = ()
    category_profile: str = "general_component"
    general_concept_definition: str | None = None
    corporate_examples: tuple[CorporateElementSuggestion, ...] = ()
    invention_specific_definition: str
    supporting_evidence_source_ids: tuple[str, ...] = Field(min_length=1)
    model_version: str = "deterministic-v1"
    status: Literal["proposed", "approved", "rejected", "stale"] = "proposed"
    version_number: int = Field(default=1, ge=1)
    approved_by: str | None = None


class TerminologyReviewService:
    """Manage project-specific terminology proposals and explicit expert approvals."""

    def propose_definition(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        element: UniversalElement,
        suggestions: tuple[CorporateElementSuggestion, ...] = (),
        general_concept_definition: str | None = None,
        model_version: str = "deterministic-v1",
    ) -> ElementDefinitionProposal:
        """Draft a definition strictly grounded in the current element's verified facts."""
        name, function = element.canonical_name, element.technical_function
        if not function:
            parts = [name]
        elif normalize_search_key(name) in normalize_search_key(function):
            parts = [function]
        else:
            parts = [f"{name}: {function}"]
        verified_props = [
            f"{p.name}={p.value}"
            for p in element.properties
            if p.status == EpistemicStatus.VERIFIED
        ]
        if verified_props:
            parts.append("özellikler: " + ", ".join(verified_props))

        source_ids = tuple(
            dict.fromkeys(ev.source_reference.source_id for ev in element.evidence)
        )
        return ElementDefinitionProposal(
            element_id=element.element_id,
            knowledge_version=snapshot.version_number,
            canonical_term=element.canonical_name,
            aliases=element.aliases,
            category_profile=element.category,
            general_concept_definition=general_concept_definition,
            corporate_examples=suggestions,
            invention_specific_definition=" ".join(parts),
            supporting_evidence_source_ids=source_ids,
            model_version=model_version,
            status="proposed",
            version_number=1,
        )

    def review_proposal(
        self,
        proposal: ElementDefinitionProposal,
        *,
        expert_id: str,
        decision: Literal["approved", "rejected"],
        edited_term: str | None = None,
        edited_definition: str | None = None,
        rejected_terms: tuple[str, ...] | None = None,
    ) -> ElementDefinitionProposal:
        if not expert_id.strip():
            raise ValueError("expert_id is required.")
        return ElementDefinitionProposal.model_validate(
            {
                **proposal.model_dump(mode="python"),
                "canonical_term": edited_term or proposal.canonical_term,
                "invention_specific_definition": (
                    edited_definition or proposal.invention_specific_definition
                ),
                "rejected_terms": (
                    rejected_terms
                    if rejected_terms is not None
                    else proposal.rejected_terms
                ),
                "status": decision,
                "version_number": proposal.version_number + 1,
                "approved_by": expert_id if decision == "approved" else None,
            }
        )
