"""Research & terminology agents: Researcher, Suggestion, Definition, PriorArt (6.5–6.8)."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import Field

from packages.agents.contracts import (
    AgentExecutionEnvelope,
    AgentRoleConfig,
)
from packages.documents.parsing import SourceSpan
from packages.domain.base import DomainModel
from packages.domain.enums import SearchRepresentationType
from packages.drafting.prior_art import PriorArtAnalysisService, PriorArtComparisonReport
from packages.drafting.terminology import (
    ContextAwareQueryBuilder,
    QueryVariation,
    build_context_query_text,
)
from packages.governance.security import DataClassification
from packages.knowledge.representation import (
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.rag.suitability import (
    CandidateDefinitionContext,
    SuitabilityRerankingService,
    TargetElementContext,
)

# ---------------------------------------------------------------------------
# 6.5 Researcher Agent — Corporate RAG (BM25 / Dense / Hybrid x A/B/C x Query)
# ---------------------------------------------------------------------------


class ResearcherCandidateRecord(DomainModel):
    """Preserves raw retrieval scores separately from suitability assessment and full provenance."""

    definition_id: int
    representation_id: int
    patent_context_id: int | None = None
    element_name: str
    definition_text: str
    patent_title: str | None = None
    source_file_name: str = ""
    excel_sheet_name: str | None = None
    excel_row_number: int | None = None
    corpus_fingerprint: str = ""
    representation_type: Literal["A", "B", "C"] = "B"
    retrieval_method: str = "bm25"
    lexical_rank: int | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    dense_similarity: float | None = None
    fused_score: float | None = None
    suitability_label: str | None = None
    suitability_rationale: str = ""
    is_current_invention_fact: bool = False  # Hard invariant: NEVER True for corporate records


class ResearcherResult(DomainModel):
    element_id: str
    query_text: str
    query_variation: str
    corpus_representation: Literal["A", "B", "C"]
    retrieval_method: str
    corpus_fingerprint: str
    candidates: tuple[ResearcherCandidateRecord, ...] = ()
    no_suitable_match: bool = False


class ResearcherAgent:
    """Corporate RAG Researcher reusing BM25/Dense/Hybrid & Suitability (Section 6.5)."""

    AGENT_ID = "researcher_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        *,
        suitability_service: SuitabilityRerankingService | None = None,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._query_builder = ContextAwareQueryBuilder()
        self._suitability = suitability_service or SuitabilityRerankingService()
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="corporate_rag_researcher",
            prompt_version="1.0",
            mode="deterministic",
        )

    def research_element(
        self,
        *,
        element: UniversalElement,
        snapshot: TechnicalKnowledgeSnapshot,
        raw_candidates: tuple[CandidateDefinitionContext, ...],
        raw_scores_by_def_id: dict[int, dict[str, Any]] | None = None,
        provenance_by_def_id: dict[int, dict[str, Any]] | None = None,
        corpus_representation: Literal["A", "B", "C"] = "B",
        retrieval_method: str = "hybrid_bm25_bge_m3_rrf",
        query_variation: QueryVariation = "combined_context",
        corpus_fingerprint: str = "",
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
    ) -> tuple[ResearcherResult, AgentExecutionEnvelope]:
        """Build controlled query, preserve raw retrieval scores, and apply reranking."""
        q_text = build_context_query_text(
            element=element,
            snapshot=snapshot,
            variation=query_variation,
        )
        # Also verify ContextAwareQueryBuilder compatibility
        _ = self._query_builder.build_query(
            snapshot=snapshot,
            element=element,
            representation_type=SearchRepresentationType(corpus_representation),
            top_k=max(1, len(raw_candidates)),
        )

        scores_map = raw_scores_by_def_id or {}
        prov_map = provenance_by_def_id or {}
        target_ctx = TargetElementContext(
            element_name=element.canonical_name,
            category=element.category,
            technical_function=element.technical_function,
            properties=tuple(p.value for p in element.properties),
            invention_context=snapshot.title,
            technical_problem=snapshot.technical_problem,
        )
        ranked = self._suitability.rerank(target_ctx, raw_candidates) if raw_candidates else ()

        records: list[ResearcherCandidateRecord] = []
        for assessment in ranked:
            cand = assessment.candidate
            did = cand.definition_id
            sc = scores_map.get(did, {})
            pv = prov_map.get(did, {})
            records.append(
                ResearcherCandidateRecord(
                    definition_id=did,
                    representation_id=cand.representation_id,
                    patent_context_id=pv.get("patent_context_id"),
                    element_name=cand.element_name,
                    definition_text=cand.definition_text,
                    patent_title=pv.get("patent_title"),
                    source_file_name=cand.source_file_name,
                    excel_sheet_name=pv.get("excel_sheet_name"),
                    excel_row_number=pv.get("excel_row_number"),
                    corpus_fingerprint=corpus_fingerprint,
                    representation_type=corpus_representation,
                    retrieval_method=retrieval_method,
                    lexical_rank=sc.get("lexical_rank"),
                    lexical_score=sc.get("lexical_score"),
                    dense_rank=sc.get("dense_rank"),
                    dense_similarity=sc.get("dense_similarity"),
                    fused_score=sc.get("fused_score"),
                    suitability_label=str(assessment.verdict),
                    suitability_rationale=assessment.rationale,
                    is_current_invention_fact=False,
                )
            )

        suitable_labels = {"highly_suitable", "suitable", "partially_suitable"}
        has_suitable = any(r.suitability_label in suitable_labels for r in records)
        res = ResearcherResult(
            element_id=element.element_id,
            query_text=q_text,
            query_variation=query_variation,
            corpus_representation=corpus_representation,
            retrieval_method=retrieval_method,
            corpus_fingerprint=corpus_fingerprint,
            candidates=tuple(records),
            no_suitable_match=(not has_suitable),
        )
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_artifact_ids=(element.element_id,),
            input_versions={
                "analysis_version": snapshot.version_number,
                "corpus_representation": corpus_representation,
            },
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source="deterministic",
            output_artifact_ids=tuple(str(r.definition_id) for r in records),
            warnings=("No suitable corporate match found." if res.no_suitable_match else "",),
            status="completed",
        )
        return res, env


# ---------------------------------------------------------------------------
# 6.6 Element Suggestion Agent
# ---------------------------------------------------------------------------


class NamingSuggestionItem(DomainModel):
    suggestion_id: str = Field(min_length=1)
    suggestion_kind: Literal[
        "rename",
        "synonym",
        "possible_duplicate",
        "hypothetical_missing_element",
    ]
    suggested_name: str = Field(min_length=1)
    existing_canonical_name: str
    aliases: tuple[str, ...] = ()
    historical_definition_ids: tuple[int, ...] = ()
    contextual_suitability: str = "needs_expert_review"
    explanation: str = Field(min_length=1)
    technical_differences: tuple[str, ...] = ()
    is_hypothetical: bool = False
    auto_approved: bool = False  # Hard invariant: NEVER auto-approved


class ElementSuggestionAgent:
    """Produce ranked naming/terminology suggestions without mutating approved elements (6.6)."""

    AGENT_ID = "element_suggestion_agent"
    AGENT_VERSION = "1.0"

    def __init__(self, *, role_config: AgentRoleConfig | None = None) -> None:
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="element_suggestion",
            prompt_version="1.0",
            mode="deterministic",
        )

    def suggest(
        self,
        *,
        element: UniversalElement,
        research_result: ResearcherResult,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
    ) -> tuple[tuple[NamingSuggestionItem, ...], AgentExecutionEnvelope]:
        suggestions: list[NamingSuggestionItem] = []
        seen_names: set[str] = set()
        for idx, cand in enumerate(research_result.candidates[:5], start=1):
            cname = cand.element_name.strip()
            if not cname or cname.lower() in seen_names:
                continue
            seen_names.add(cname.lower())
            same_name = cname.lower() == element.canonical_name.strip().lower()
            kind: Literal[
                "rename", "synonym", "possible_duplicate", "hypothetical_missing_element"
            ] = "synonym" if same_name else "rename"
            suggestions.append(
                NamingSuggestionItem(
                    suggestion_id=f"sug-{element.element_id}-{idx}",
                    suggestion_kind=kind,
                    suggested_name=cname,
                    existing_canonical_name=element.canonical_name,
                    aliases=element.aliases,
                    historical_definition_ids=(cand.definition_id,),
                    contextual_suitability=cand.suitability_label or "needs_expert_review",
                    explanation=(
                        cand.suitability_rationale
                        or (
                            "Historical corporate example from "
                            f"'{cand.patent_title or cand.source_file_name}'."
                        )
                    ),
                    technical_differences=(
                        "Historical corporate example; verify functional equivalence "
                        "in current invention.",
                    ),
                    is_hypothetical=False,
                    auto_approved=False,
                )
            )

        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_artifact_ids=(element.element_id,),
            input_versions={"analysis_version": snapshot.version_number},
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source="deterministic",
            output_artifact_ids=tuple(s.suggestion_id for s in suggestions),
            status="completed",
        )
        return tuple(suggestions), env


# ---------------------------------------------------------------------------
# 6.8 Prior Art Analysis Agent
# ---------------------------------------------------------------------------


class PriorArtAnalysisAgent:
    """Compare current invention against prior-art sources with strict separation (6.8)."""

    AGENT_ID = "prior_art_analysis_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        *,
        prior_art_service: PriorArtAnalysisService | None = None,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._service = prior_art_service or PriorArtAnalysisService()
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="prior_art_analysis",
            prompt_version="1.0",
            mode="deterministic",
        )

    def analyze(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        reference_doc_label: str | None,
        reference_text: str | None = None,
        prior_art_spans: tuple[SourceSpan, ...] = (),
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
    ) -> tuple[PriorArtComparisonReport | None, AgentExecutionEnvelope]:
        spans = prior_art_spans
        if not spans and reference_text and reference_text.strip():
            txt = reference_text.strip()
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            lbl = reference_doc_label or "Submitted Prior Art Reference"
            spans = (
                SourceSpan(
                    span_id=f"pa:{sha[:12]}:s0",
                    source_id=lbl,
                    source_version=1,
                    text=txt,
                    excerpt_sha256=sha,
                    page_number=1,
                    original_location=f"v1|pa:{sha[:12]}:s0",
                ),
            )
        if not spans:
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=snapshot.project_key,
                actor_id=actor_id,
                input_versions={"analysis_version": snapshot.version_number},
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                status="not_applicable",
                warnings=("No prior-art reference document submitted; not evidence of novelty.",),
            )
            return None, env

        report = self._service.analyze(
            snapshot=snapshot,
            reference_doc_label=reference_doc_label or "Submitted Prior Art Reference",
            prior_art_spans=spans,
        )
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={"analysis_version": snapshot.version_number},
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source="deterministic",
            output_artifact_ids=(f"prior_art:{report.reference_doc_label}",),
            warnings=(
                "Prior-art comparison is advisory for expert review; "
                "not a legal novelty or patentability determination.",
            ),
            status="completed",
        )
        return report, env
