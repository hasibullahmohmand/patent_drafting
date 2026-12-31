"""Fully integrated PostgreSQL-backed FastAPI ASGI application (V1 Integrated)."""

import base64
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import unquote

import anyio
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from packages.agents import (
    ClaimGenerationAgent,
    CriticAgent,
    ElementDefinitionAgent,
    ElementSuggestionAgent,
    InventionAnalysisAgent,
    ParaphraseAgent,
    PriorArtAnalysisAgent,
    ProtectionStrategyAgent,
    ReconciliationAndMissingInfoAgent,
    ResearcherAgent,
    SpecificationAgent,
    TechnicalExtractionAgent,
    VisualAnalysisAgent,
)
from packages.agents.extraction import FigureInput, integrate_visual_analyses_into_knowledge
from packages.agents.research_agents import ResearcherCandidateRecord, ResearcherResult
from packages.documents.docling_reader import docling_wanted
from packages.documents.parsing import (
    DocumentParserService,
    ProjectSourceRegistry,
    SourceSpan,
    VisualAnalysisService,
    VisualDrawingAnalysis,
    VisualElementObservation,
    compare_with_text,
    suggest_document_role,
)
from packages.documents.research_report import (
    extract_report,
    invention_spans_of_report,
    invention_title,
    is_prior_art_statement,
    merge_report_payloads,
    opening_describes_invention,
    shows_prior_art,
    split_report_spans,
)
from packages.domain.enums import (
    INVENTION_EXTRACTION_ROLES,
    DocumentRole,
    RelationType,
    SearchRepresentationType,
    SourceType,
)
from packages.drafting.claim_expressions import (
    build_expression_options,
    term_sources_from_runs,
)
from packages.drafting.claims import (
    ClaimDraft,
    ModularClaimAssembler,
    ProtectionStrategy,
    ProtectionStrategyAlternative,
    ProtectionTarget,
    export_claim_draft_docx,
    preserve_expert_wording,
    replace_module_text,
)
from packages.drafting.prior_art import (
    PriorArtAnalysisService,
    PriorArtComparisonReport,
)
from packages.drafting.specification import (
    PatentSpecificationDraft,
    PatentSpecificationGenerator,
    SpecificationConsistencyValidator,
    SpecificationSection,
    preserve_section_edits,
)
from packages.drafting.specification_docx import Drawing, export_full_patent_docx
from packages.drafting.terminology import (
    ContextAwareQueryBuilder,
    CorporateElementSuggestion,
    TerminologyReviewService,
)
from packages.evaluation.tracing import is_tracing_enabled
from packages.evaluation.usage_metrics import acceptance_rate, term_consistency
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    ProviderLocality,
    SecurityPolicyError,
    is_administrative_text,
)
from packages.graphs.workflow import (
    MULTI_AGENT_NODES,
    WORKFLOW_SCHEMA_VERSION,
    DraftingGraphState,
    PatentDraftingWorkflow,
    WorkflowCheckpoint,
    WorkflowStage,
    build_patent_drafting_graph,
    export_compiled_graph_mermaid,
    get_compiled_graph_topology,
    migrate_legacy_checkpoint_stage,
)
from packages.ingestion.normalization import normalize_search_key
from packages.knowledge.numerals import with_numerals
from packages.knowledge.reconciliation import (
    AddedElement,
    AddedProperty,
    AddedProposition,
    ExpertTechnicalReviewService,
    MissingInfoQuestionService,
    property_update_statement,
    proposition_update_statement,
    reconcile_knowledge,
    verify_snapshot_evidence_integrity,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
)
from packages.knowledge.versioning import (
    carry_expert_statements,
    diff_snapshots,
    stabilize_identities,
)
from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway
from packages.models.llm_gateway import (
    AnthropicLLMProvider,
    LLMGateway,
    LLMProviderRegistry,
    LLMProviderSpec,
    LLMRequest,
    LLMResponse,
    LocalOpenAICompatibleLLMProvider,
    OpenAILLMProvider,
    OpenRouterLLMProvider,
    SharedRequestBudget,
    resolve_configured_llm_provider_key,
)
from packages.rag.bm25 import LexicalRetrievalService
from packages.rag.hybrid_retrieval import HybridRetrievalService
from packages.rag.model_selection import fingerprint
from packages.rag.patent_selection import LISTED_PATENTS, SELECTED_PATENTS
from packages.rag.suitability import (
    DeterministicSuitabilityEvaluator,
    SuitabilityRerankingService,
    TargetElementContext,
)
from packages.validation.claim_validator import (
    ClaimCriticService,
    CriticOutput,
    DeterministicClaimValidator,
)
from patent_api.auth import AuthBoundary, AuthenticatedActor, AuthenticationError
from patent_api.config import DatabaseSettings, env_flag, load_database_settings
from patent_api.db.connection import connect_database
from patent_api.repositories.project_repository import PostgresProjectRepository
from patent_api.services import run_trace
from patent_api.services.corporate_retrieval import (
    CorporateRetrievalRuntime,
    InventionScope,
    SearchScope,
)
from patent_api.services.definitions import (
    DefinitionJob,
    offer_definitions,
    write_definitions,
)
from patent_api.services.figures import IMAGE_MEDIA_TYPES, load_figures
from patent_api.services.recompute import (
    carry_forward_unaffected,
    claim_blocking_stale_keys,
    propagate_change,
    sync_claim_nodes,
    sync_knowledge_nodes,
    sync_section_nodes,
)
from patent_api.services.workspace_rules import (
    BLOCKING_PRIORITIES,
    RESOLVED_QUESTION_STATUSES,
    approved_term_map,
    claim_repair_target,
    effective_decisions,
    fingerprint_text,
    latest_reports,
    latest_sources,
    next_decision_version,
    verified_element_ids,
)
from patent_api.services.workspace_rules import source_role as source_role_of

_SPAN_LINE_RE = re.compile(r"\[([^\]]+)\]\s*(.+)")
_REF_ELEMENT_RE = re.compile(
    r"\b([A-ZÇĞİÖŞÜa-zçğıöşü][a-zçğıöşüA-ZÇĞİÖŞÜ0-9_-]{2,})\s*\((\d{1,4}[a-z]?)\)"
)


# Roles whose documents mix statements of different kinds and are stored sentence by sentence.
_STATEMENT_LEVEL_ROLES = frozenset(
    {DocumentRole.RESEARCH_REPORT.value, DocumentRole.INVENTOR_QA.value}
)
# Conclusions belong to one immutable source version; other uploads never outdate them.
_SOURCE_BOUND_ARTIFACTS = ("research_report_conclusions",)
# Status in a run record when the browser stopped waiting for the answer.
CLIENT_LEFT = 499
UNTITLED = "Adsız buluş"
_NAMING_ROLES = (DocumentRole.RESEARCH_REPORT.value, DocumentRole.INVENTION_DISCLOSURE.value)
_QUESTION_RE = re.compile(r"^\s*(?:soru|question|s|q)\s*\d*\s*[:.)]|\?\s*$", re.IGNORECASE)


def _ascii_fold(text: str) -> str:
    return (
        text.replace("İ", "i").replace("I", "ı").lower().translate(
            str.maketrans("çğıöşü", "cgiosu")
        )
    )


def _derived_visual_role(parent_role: str, caption: str, *, opening: bool = False) -> str:
    """Role of a figure embedded in a document; doubtful figures stay out of the invention."""
    if parent_role in (
        DocumentRole.PRIOR_ART_REFERENCE.value,
        DocumentRole.REFERENCE_SPECIFICATION.value,
    ):
        return parent_role
    # Reports and notes show drawings of cited patents next to drawings of the invention.
    if parent_role in _STATEMENT_LEVEL_ROLES and shows_prior_art(caption):
        return DocumentRole.PRIOR_ART_REFERENCE.value
    if parent_role == DocumentRole.RESEARCH_REPORT.value:
        # Reports name the patent under every borrowed drawing. A later drawing with a caption
        # and no patent in it was the inventor's own in all reports we have.
        named = re.match(r"\s*şekil\s*\d+\s*[:.–-]\s*\w", caption.replace("Ş", "ş"))
        if not opening and not named:
            return DocumentRole.REFERENCE_SPECIFICATION.value
    return DocumentRole.TECHNICAL_DRAWING.value


def _part_names_hint(understood: dict[str, Any]) -> str:
    """Names the text gives to the parts, so that a drawing is read with the same words."""
    names = [
        f"{part['name']} ({part['reference_number']})" if part["reference_number"] else part["name"]
        for part in understood.get("part_names") or ()
    ]
    return f"Metindeki parça adları: {', '.join(names)}" if names else ""


def _extraction_guidance(
    understood: dict[str, Any],
    earlier: dict[str, Any] | None,
    feedback: str,
    usual_names: list[str],
) -> str:
    """The analysis of the whole invention and, on a second try, what the expert objected to."""
    parts: list[str] = []
    known = {
        "özet": understood.get("summary"),
        "parça adları": [
            {"ad": p["name"], "kaynaktaki yabancı ad": p["source_name"]}
            for p in understood.get("part_names") or ()
        ],
    }
    if any(known.values()):
        parts.append(
            "Buluş analizi (yönlendirme içindir, kanıt değildir):\n"
            + json.dumps(known, ensure_ascii=False)
        )
    if usual_names:
        parts.append(f"Kurumda kullanılan unsur adları: {', '.join(usual_names)}")
    if feedback.strip():
        names = [
            e["canonical_name"]
            for e in ((earlier or {}).get("knowledge_snapshot") or {}).get("elements") or ()
        ]
        parts.append(f"Önceki liste: {', '.join(names)}")
        parts.append(f"Uzman geri bildirimi: {feedback.strip()}")
    return "\n\n".join(parts)


def _figure_metadata(parsed_docs: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Figure number and caption stored when a drawing was extracted from its document."""
    found: dict[int, dict[str, Any]] = {}
    for doc in parsed_docs:
        if doc["parse_status"] != "visual_registered_only" or not doc["notes"]:
            continue
        try:
            meta = json.loads(doc["notes"])
        except ValueError:
            continue  # Standalone images carry a plain-text note.
        if isinstance(meta, dict):
            found[int(doc["source_id"])] = meta
    return found


class SpanAwareMockLLMProvider:
    """Deterministic local mock LLM adapter reading actual SourceSpans from prompt.

    Always marks responses with ``is_mock=True`` so mock output is never presented
    as a live external LLM result.
    """

    def __init__(self) -> None:
        self._spec = LLMProviderSpec(
            provider_id="mock-llm",
            model_id="mock-span-extractor-v1",
            model_version="1",
            locality=ProviderLocality.MOCK,
            supports_vision=True,
        )

    @property
    def spec(self) -> LLMProviderSpec:
        return self._spec

    def generate_json(
        self,
        request: LLMRequest,
        *,
        timeout_seconds: float,
    ) -> LLMResponse:
        if request.output_schema_name == "ExtractionOutput":
            payload = self._extract_from_prompt(request.user_prompt)
        elif request.output_schema_name == "CriticOutput":
            payload = {
                "suggestions": [
                    {
                        "claim_id": "claim-ind-1",
                        "category": "terminology_mismatch",
                        "suggestion": (
                            "[MOCK CRITIC] Bağımsız istemdeki teknik terimlerin onaylı "
                            "terminoloji ile birebir eşleştiğini son kez doğrulayın."
                        ),
                        "rationale": (
                            "Terminoloji tutarlılığı istem yorumunda belirsizliği azaltır."
                        ),
                        "evidence_refs": ["claim-ind-1"],
                    }
                ]
            }
        elif request.output_schema_name == "VisualAnalysisOutput":
            if not request.images:
                raise ValueError(
                    "VisualAnalysisOutput requires at least one real binary ImageAttachment."
                )
            fig_m = re.search(r"Figure:\s*(\S+)", request.user_prompt)
            fig_num = fig_m.group(1) if fig_m else "1"
            obs: list[dict[str, Any]] = []
            el_refs = re.findall(r"-\s*(\S+):\s*([^(]+)\(refs=\[(.*?)\]\)", request.user_prompt)
            for idx, (_eid, cname, refs_raw) in enumerate(el_refs[:3], start=1):
                ref_m = re.search(r"'([^']+)'", refs_raw)
                ref_num = ref_m.group(1) if ref_m else str(idx * 10)
                obs.append(
                    {
                        "observation_id": f"vobs-{fig_num}-{idx}",
                        "figure_number": fig_num,
                        "reference_number": ref_num,
                        "label": cname.strip(),
                        "bbox": {
                            "x_min": round(0.1 * idx, 2),
                            "y_min": 0.2,
                            "x_max": round(0.1 * idx + 0.25, 2),
                            "y_max": 0.55,
                        },
                        "certainty": "probable",
                        "notes": "Mock visual localization from drawing metadata.",
                    }
                )
            if "belirsiz" in request.user_prompt.lower() or not obs:
                obs.append(
                    {
                        "observation_id": f"vobs-{fig_num}-unc",
                        "figure_number": fig_num,
                        "reference_number": "99",
                        "label": "Belirsiz Yardımcı Eleman",
                        "bbox": {"x_min": 0.7, "y_min": 0.7, "x_max": 0.9, "y_max": 0.9},
                        "certainty": "uncertain",
                        "notes": "Uncertain localization; requires expert confirmation.",
                    }
                )
            rels = []
            if len(obs) >= 2:
                rels.append(
                    {
                        "relation_id": f"vrel-{fig_num}-1",
                        "figure_number": fig_num,
                        "subject_label": obs[0]["label"],
                        "target_label": obs[1]["label"],
                        "relation_type": RelationType.POSITIONAL.value,
                        "description": (
                            f"{obs[0]['label']} ile {obs[1]['label']} konumsal ilişkili."
                        ),
                        "certainty": "probable",
                    }
                )
            payload = {"figure_number": fig_num, "observations": obs, "relations": rels}
        else:
            payload = {}

        return LLMResponse(
            provider_id=self._spec.provider_id,
            model_id=self._spec.model_id,
            model_version=self._spec.model_version,
            prompt_version=request.prompt_version,
            raw_json=json.dumps(payload, ensure_ascii=False),
            is_mock=True,
        )

    @staticmethod
    def _extract_from_prompt(user_prompt: str) -> dict[str, Any]:
        # A span can hold several lines; each sentence is read on its own.
        span_matches: list[tuple[str, str]] = []
        for line in user_prompt.splitlines():
            head = _SPAN_LINE_RE.match(line)
            if head is None and not (span_matches and line.strip()):
                continue
            span_id = head.group(1) if head else span_matches[-1][0]
            body = head.group(2) if head else line
            span_matches += [(span_id, s) for s in re.split(r"(?<=[.;])\s+", body) if s.strip()]
        elements: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        first_span_id = span_matches[0][0] if span_matches else None

        for span_id, line_text in span_matches:
            for name, ref_num in _REF_ELEMENT_RE.findall(line_text):
                slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "el"
                el_id = f"el-{slug}-{ref_num}"
                if el_id in seen_ids:
                    continue
                seen_ids.add(el_id)
                category = (
                    "sensor"
                    if "sens" in slug
                    else "housing"
                    if "gövde" in name.lower() or "govde" in slug
                    else "controller"
                    if "işlem" in name.lower() or "islem" in slug
                    else "general_component"
                )
                elements.append(
                    {
                        "element_id": el_id,
                        "canonical_name": name.capitalize(),
                        "category": category,
                        "reference_number": ref_num,
                        "technical_function": line_text[:120].strip(),
                        "explicit_properties": [],
                        "span_ids": [span_id],
                        "quotes": [line_text],
                    }
                )

        if not elements and first_span_id is not None:
            elements.append(
                {
                    "element_id": "el-primary-10",
                    "canonical_name": "Sensör",
                    "category": "sensor",
                    "reference_number": "10",
                    "technical_function": span_matches[0][1][:120].strip(),
                    "explicit_properties": [],
                    "span_ids": [first_span_id],
                }
            )

        relations: list[dict[str, Any]] = []
        if len(elements) >= 2 and first_span_id is not None:
            relations.append(
                {
                    "proposition_id": "prop-rel-1",
                    "subject_element_id": elements[0]["element_id"],
                    "predicate": "etkileşir",
                    "object_value": elements[1]["canonical_name"],
                    "target_element_id": elements[1]["element_id"],
                    "relation_type": RelationType.FUNCTIONAL.value,
                    "span_ids": [elements[0]["span_ids"][0]],
                    "quotes": elements[0].get("quotes", []),
                }
            )

        return {
            "technical_problem": "Belgeden çıkarılan teknik ölçüm/kontrol problemi",
            "technical_effect": "Kararlı ve izlenebilir teknik çalışma",
            "elements": elements,
            "relations": relations,
        }


class CreateProjectRequest(BaseModel):
    project_key: str = Field(min_length=1)
    # Without a title the research report names the invention.
    title: str = ""
    technical_field: str | None = None
    data_classification: DataClassification = DataClassification.RESTRICTED
    # Set when the invention is already in the corporate data, so a search cannot find itself.
    known_patent: str | None = Field(default=None, max_length=200)


class AddedElementRequest(BaseModel):
    canonical_name: str = Field(min_length=1)
    technical_function: str = Field(min_length=1)
    category: str = "general_component"
    reference_number: str | None = Field(default=None, pattern=r"^\d{1,4}[a-z]?$")


class AddedPropertyRequest(BaseModel):
    element_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    value: str = Field(min_length=1)
    property_type: str = "other"
    unit: str | None = None
    condition: str | None = None


class AddedPropositionRequest(BaseModel):
    subject_element_id: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object_value: str = Field(min_length=1)
    target_element_id: str | None = None
    relation_type: RelationType = RelationType.FUNCTIONAL
    condition: str | None = None


class ExtractionFeedback(BaseModel):
    """What the expert wants changed when the elements are extracted again."""

    feedback: str = Field(default="", max_length=4000)


class AnalysisReviewRequest(BaseModel):
    approved_element_ids: list[str] | None = None
    rejected_element_ids: list[str] = Field(default_factory=list)
    approved_proposition_ids: list[str] | None = None
    rejected_proposition_ids: list[str] = Field(default_factory=list)
    renamed_elements: dict[str, str] = Field(default_factory=dict)
    updated_functions: dict[str, str] = Field(default_factory=dict)
    # Element id -> the element it is part of; null moves it to the top level.
    updated_parents: dict[str, str | None] = Field(default_factory=dict)
    # Element id -> its reference numeral; empty lets the program give the next free one.
    updated_numerals: dict[str, str] = Field(default_factory=dict)
    updated_properties: dict[str, str] = Field(default_factory=dict)
    updated_propositions: dict[str, str] = Field(default_factory=dict)
    added_elements: list["AddedElementRequest"] = Field(default_factory=list)
    added_properties: list["AddedPropertyRequest"] = Field(default_factory=list)
    added_propositions: list["AddedPropositionRequest"] = Field(default_factory=list)
    rejected_statement_ids: list[str] = Field(default_factory=list)
    title: str | None = Field(default=None, min_length=1, max_length=300)
    summary: str | None = None
    # Number of this invention when it is already in the corporate corpus; hidden from search.
    known_patent: str | None = Field(default=None, max_length=200)


class TerminologyReviewRequest(BaseModel):
    element_id: str = Field(min_length=1)
    canonical_term: str = Field(min_length=1)
    definition_text: str = Field(min_length=1)
    decision: str = Field(pattern="^(approved|rejected)$")
    aliases: list[str] = Field(default_factory=list)
    # Corporate record the expert adopted; empty when the wording is the expert's own.
    selected_definition_id: int | None = Field(default=None, ge=1)


class ClaimPlanRequest(BaseModel):
    """A new claim plan, optionally with what the expert wants to be different."""

    feedback: str = Field(default="", max_length=4000)


class StrategyApprovalRequest(BaseModel):
    targets: tuple[ProtectionTarget, ...] = Field(min_length=1)
    rationale: str = ""


class SourceRoleRequest(BaseModel):
    source_role: DocumentRole
    reason: str = ""


class DismissQuestionRequest(BaseModel):
    reason: str = Field(min_length=5)


class SelectExpressionRequest(BaseModel):
    option_id: str = Field(min_length=1)
    edited_text: str | None = Field(default=None, min_length=1)


class AdvanceWorkflowRequest(BaseModel):
    paraphrase_claims: bool = False
    paraphrase_specification: bool = False


class ClaimModuleEditRequest(BaseModel):
    module_id: str = Field(min_length=1)
    new_text: str = Field(min_length=1)


class ReturnStageRequest(BaseModel):
    stage: WorkflowStage


class EnqueueJobRequest(BaseModel):
    job_type: str = Field(
        pattern=(
            "^(noop_health|technical_extraction|corporate_retrieval|claim_assembly"
            "|visual_analysis|prior_art_analysis|specification_generation)$"
        )
    )
    idempotency_key: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class VisualAnalysisRequest(BaseModel):
    source_id: str = Field(min_length=1)
    # Taken from the document the figure was extracted from when not given.
    figure_number: str | None = None
    caption_or_hints: str = ""


class QuestionAnswerRequest(BaseModel):
    answer_text: str = Field(min_length=1)


class PriorArtAnalysisRequest(BaseModel):
    reference_doc_label: str = Field(min_length=1)
    reference_text: str = Field(min_length=1)


class GenerateSpecificationRequest(BaseModel):
    jurisdiction: str = Field(default="TR-SMK", pattern="^(TR-SMK|EP-EPC|USPTO)$")


class EditSpecSectionRequest(BaseModel):
    section_key: str = Field(min_length=1)
    content: str = Field(min_length=1)


class CorporatePromotionRequest(BaseModel):
    element_id: str = Field(min_length=1)
    canonical_term: str = Field(min_length=1)
    definition_text: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    data_classification: DataClassification = DataClassification.INTERNAL
    notes: str = ""
    # Required when the corporate wording differs from the project's approved definition.
    definition_revision_reason: str | None = Field(default=None, min_length=5)


class HealthResponse(BaseModel):
    status: str
    service: str = "patent-drafting-api"
    version: str = "0.1.0"


class PersistentWorkspaceService:
    """PostgreSQL-backed end-to-end patent drafting service integrating all V1 modules."""

    def __init__(
        self,
        settings: DatabaseSettings,
        *,
        storage_root: Path = Path("storage/projects"),
        governance: GovernanceService | None = None,
        llm_provider_key: str | None = None,
        embedding_gateway: ModelGateway | None = None,
        embedding_model_key: str | None = None,
    ) -> None:
        self._settings = settings
        self._storage_root = storage_root
        self._governance = governance or GovernanceService()
        self._source_registry = ProjectSourceRegistry(storage_root)
        self._parser = DocumentParserService()
        self._review_service = ExpertTechnicalReviewService()
        self._question_service = MissingInfoQuestionService()
        self._prior_art_service = PriorArtAnalysisService()
        self._query_builder = ContextAwareQueryBuilder()
        self._suitability = SuitabilityRerankingService(DeterministicSuitabilityEvaluator())
        self._terminology_service = TerminologyReviewService()
        self._assembler = ModularClaimAssembler()
        self._validator = DeterministicClaimValidator()
        self._spec_generator = PatentSpecificationGenerator()
        self._spec_validator = SpecificationConsistencyValidator()
        self._retrieval = CorporateRetrievalRuntime(
            settings,
            suitability=self._suitability,
            embedding_gateway=embedding_gateway,
            embedding_model_key=embedding_model_key,
        )

        resolved_key = llm_provider_key or resolve_configured_llm_provider_key()
        llm_registry = LLMProviderRegistry()
        llm_registry.register("mock", SpanAwareMockLLMProvider())
        if os.getenv("OPENAI_API_KEY") or resolved_key == "openai":
            llm_registry.register("openai", OpenAILLMProvider())
        if os.getenv("ANTHROPIC_API_KEY") or resolved_key == "anthropic":
            llm_registry.register("anthropic", AnthropicLLMProvider())
        if os.getenv("LOCAL_LLM_BASE_URL") or resolved_key == "local_openai":
            llm_registry.register("local_openai", LocalOpenAICompatibleLLMProvider())
        if os.getenv("OPENROUTER_API_KEY") or resolved_key == "openrouter":
            # Paid models run only within an explicit budget; 0 keeps them blocked.
            budget_usd = float(os.getenv("OPENROUTER_BUDGET_USD", "0") or 0)
            limits: dict[str, Any] = {}
            if budget_usd > 0:
                limits = {
                    "allow_paid_models": True,
                    "request_budget": 5_000,
                    "token_budget": 20_000_000,
                    "shared_budget": SharedRequestBudget(
                        max_requests=5_000, max_tokens=20_000_000, max_cost_usd=budget_usd
                    ),
                }
            llm_registry.register(
                "openrouter",
                OpenRouterLLMProvider(
                    model_id=os.getenv("OPENROUTER_GENERATOR_MODEL", "z-ai/glm-5.3:free"),
                    supports_vision=env_flag("OPENROUTER_GENERATOR_SEES_IMAGES"),
                    **limits,
                ),
            )
            llm_registry.register(
                "openrouter_vision",
                OpenRouterLLMProvider(
                    model_id=os.getenv(
                        "OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free"
                    ),
                    supports_vision=True,
                    **limits,
                ),
            )

        # Distinct text and vision provider roles (text-only generator never blocks vision model!)
        vision_key = os.getenv("PATENT_VISION_LLM_PROVIDER", "").strip().lower()
        if not vision_key:
            vision_key = "openrouter_vision" if resolved_key == "openrouter" else resolved_key

        # Fail fast if configured provider is unavailable (never silently fall back to mock)
        self._active_llm_spec = llm_registry.resolve(resolved_key).spec
        self._vision_llm_spec = llm_registry.resolve(vision_key).spec
        self._llm_gateway = LLMGateway(
            llm_registry,
            self._governance,
            timeout_seconds=float(os.getenv("PATENT_LLM_TIMEOUT_SECONDS", "") or 180),
            trace_hook=run_trace.record_llm_call,
            rate_limit_wait_seconds=float(os.getenv("PATENT_LLM_RATE_WAIT_SECONDS", "") or 300),
            wait_hook=run_trace.note_wait,
        )
        self._llm_provider_key = resolved_key
        self._vision_provider_key = vision_key

        # Wire ALL 13 bounded production agents on the shared workspace service.
        # Semantic agents automatically use real LLM mode when a non-mock provider is configured
        # (unless PATENT_SEMANTIC_AGENTS_MODE=deterministic), and stay deterministic in mock mode!
        sem_mode_env = os.getenv("PATENT_SEMANTIC_AGENTS_MODE", "").strip().lower()
        use_semantic_llm = sem_mode_env == "llm" or (
            sem_mode_env != "deterministic" and resolved_key != "mock"
        )
        sem_gw = self._llm_gateway if use_semantic_llm else None
        self._semantic_gateway = sem_gw
        self._semantic_agents_mode = "llm" if use_semantic_llm else "deterministic"

        self._invention_agent = InventionAnalysisAgent(gateway=sem_gw, provider_key=resolved_key)
        self._visual_service = VisualAnalysisService(self._llm_gateway, vision_key)
        self._visual_agent = VisualAnalysisAgent(self._visual_service)
        self._extractor = TechnicalExtractionAgent(self._llm_gateway, resolved_key)
        # The expert and the inventor settle open points before the report reaches this program;
        # their answers arrive as a document. Asking again is only an option.
        self._asks_questions = env_flag("PATENT_ASK_MISSING_INFORMATION")
        self._reconciliation_agent = ReconciliationAndMissingInfoAgent(
            gateway=sem_gw if self._asks_questions else None, provider_key=resolved_key
        )
        self._researcher_agent = ResearcherAgent(suitability_service=self._suitability)
        self._suggestion_agent = ElementSuggestionAgent()
        self._definition_agent = ElementDefinitionAgent(
            gateway=sem_gw,
            provider_key=resolved_key,
            terminology_service=self._terminology_service,
            share_corporate_definitions=env_flag("PATENT_SHARE_CORPORATE_DEFINITIONS"),
        )
        self._prior_art_agent = PriorArtAnalysisAgent(
            prior_art_service=self._prior_art_service
        )
        self._strategy_agent = ProtectionStrategyAgent(
            gateway=sem_gw, provider_key=resolved_key
        )
        self._claim_gen_agent = ClaimGenerationAgent(
            gateway=sem_gw,
            provider_key=resolved_key,
            assembler=self._assembler,
        )
        self._paraphrase_agent = ParaphraseAgent(gateway=sem_gw, provider_key=resolved_key)
        self._spec_agent = SpecificationAgent(
            gateway=sem_gw,
            provider_key=resolved_key,
            generator=self._spec_generator,
        )
        self._critic = ClaimCriticService(self._llm_gateway, resolved_key)
        self._critic_agent = CriticAgent(self._critic)

    def get_runtime_info(self) -> dict[str, Any]:
        return {
            "llm_provider_key": self._llm_provider_key,
            "llm_provider_id": self._active_llm_spec.provider_id,
            "llm_model_id": self._active_llm_spec.model_id,
            "llm_locality": self._active_llm_spec.locality.value,
            "vision_model_id": self._vision_llm_spec.model_id,
            "semantic_agents_mode": self._semantic_agents_mode,
            "reads_figures_with_text": self._extractor.sees_figures,
            "corporate_definitions_shared": self._shares_corporate_texts,
            "reranker": self._retrieval.reranker_name,
            "document_reader": "docling" if docling_wanted() else "builtin",
            "run_recording": is_tracing_enabled(),
            "is_mock_llm": self._active_llm_spec.locality == ProviderLocality.MOCK,
            "cached_retrieval_representations": list(self._retrieval.cached_keys),
        }

    @property
    def _shares_corporate_texts(self) -> bool:
        """Whether corporate patent texts may be part of a request to the model."""
        return (
            self._active_llm_spec.locality != ProviderLocality.EXTERNAL_API
            or self._definition_agent.shares_corporate_definitions
        )

    def _get_retrieval_runtime(
        self,
        representation_type: SearchRepresentationType = SearchRepresentationType.NAME_DEFINITION,
    ) -> tuple[LexicalRetrievalService | None, HybridRetrievalService | None, dict[str, Any]]:
        """Return the corpus- and model-specific BM25 + dense + RRF runtime."""
        return self._retrieval.get(representation_type)

    def check_db_ready(self) -> bool:
        try:
            with connect_database(self._settings, autocommit=True) as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def create_project(
        self,
        request: CreateProjectRequest,
        *,
        actor_id: str,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            if repo.get_project_by_key(request.project_key) is not None:
                raise ValueError(f"Project '{request.project_key}' already exists.")
            project = repo.create_project(
                project_key=request.project_key,
                title=request.title.strip() or UNTITLED,
                owner_id=actor_id,
                technical_field=request.technical_field,
                data_classification=request.data_classification.value,
            )
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=request.project_key,
                current_stage="source_registration",
                waiting_for_expert=False,
                state_payload={"completed_stages": [], "step_count": 0},
            )
            if request.known_patent and request.known_patent.strip():
                repo.save_agent_artifact(
                    project_id=project["id"],
                    artifact_type="known_patent",
                    artifact_key="active",
                    agent_id="expert",
                    payload={"patent": request.known_patent.strip()},
                )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="create_project",
                target_type="project",
                target_id=request.project_key,
            )
            conn.commit()
        return self._format_project(project, checkpoint_stage="source_registration", waiting=False)

    def list_projects(self, *, actor_id: str) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            projects = repo.list_projects(owner_id=actor_id)
            out = []
            for p in projects:
                cp = repo.get_workflow_checkpoint(project_id=p["id"])
                out.append(
                    self._format_project(
                        p,
                        checkpoint_stage=cp["current_stage"] if cp else "source_registration",
                        waiting=bool(cp["waiting_for_expert"]) if cp else False,
                    )
                )
            return out

    def get_project(self, project_key: str, *, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "read_project")
            cp = repo.get_workflow_checkpoint(project_id=project["id"])
            sources = repo.list_sources(project_id=project["id"])
            analysis = repo.get_latest_analysis_version(project_id=project["id"])
            strategy = repo.get_latest_strategy(project_id=project["id"])
            draft = repo.get_latest_claim_draft(project_id=project["id"])
            deps = repo.list_dependency_nodes(project_id=project["id"])
            result = self._format_project(
                project,
                checkpoint_stage=cp["current_stage"] if cp else "source_registration",
                waiting=bool(cp["waiting_for_expert"]) if cp else False,
            )
            result["sources_count"] = len(sources)
            result["latest_analysis_version"] = analysis["version_number"] if analysis else None
            result["latest_analysis_status"] = analysis["status"] if analysis else None
            result["latest_strategy_version"] = strategy["version_number"] if strategy else None
            result["latest_draft_version"] = draft["version_number"] if draft else None
            result["latest_draft_status"] = draft["status"] if draft else None
            result["stale_nodes"] = [d["node_key"] for d in deps if d["stale"]]
            return result

    def list_sources(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_sources")
            sources = repo.list_sources(project_id=project["id"])
            parsed_docs = repo.list_parsed_documents(project_id=project["id"])
        return {
            "sources": sources,
            "parsed_documents": parsed_docs,
            # What the extraction reads; the rest of a report is about searches and other patents.
            "invention_span_ids": [s.span_id for s in self._invention_spans(sources, parsed_docs)],
        }

    def source_image(
        self, *, project_key: str, source_key: str, actor_id: str
    ) -> tuple[Path, str]:
        """Stored picture of a source: uploaded as an image or taken out of a document."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "source_image")
            sources = repo.list_sources(project_id=project["id"])
        source = next((s for s in sources if s["source_key"] == source_key), None)
        suffix = Path(str((source or {}).get("file_name") or "")).suffix.lower()
        media_type = IMAGE_MEDIA_TYPES.get(suffix)
        path = Path(str((source or {}).get("storage_ref") or ""))
        if media_type is None or not path.is_file():
            raise KeyError(source_key)
        return path, media_type

    @staticmethod
    def _compute_invention_source_fingerprint(
        sources: list[dict[str, Any]],
        visuals: list[dict[str, Any]],
    ) -> str:
        """Deterministic fingerprint of active invention-role sources & visual analyses."""
        inv_src_ids = {
            int(s["id"])
            for s in sources
            if (s.get("source_role") or s.get("source_type") or "invention_disclosure")
            in INVENTION_EXTRACTION_ROLES
        }
        parts = sorted(
            f"src:{s['source_key']}:v{s['version']}:{s['sha256']}:{s.get('source_role', '')}"
            for s in sources
            if int(s["id"]) in inv_src_ids
        )
        parts.extend(
            sorted(
                f"vis:{v['source_id']}:fig{v['figure_number']}:{v.get('source_sha256', '')}"
                for v in visuals
                if int(v["source_id"]) in inv_src_ids
            )
        )
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def upload_and_parse_source(
        self,
        *,
        project_key: str,
        file_name: str,
        content: bytes,
        actor_id: str,
        source_role: str | None = None,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "upload_source")
            ext = Path(file_name).suffix.lower()
            default_role = (
                DocumentRole.TECHNICAL_DRAWING.value
                if ext in (".png", ".jpg", ".jpeg", ".svg", ".dxf", ".stl", ".step", ".stp")
                else DocumentRole.INVENTION_DISCLOSURE.value
            )
            explicit_role = (source_role or "").strip().lower()
            resolved_role = explicit_role or default_role
            valid_roles = {r.value for r in DocumentRole}
            if resolved_role not in valid_roles:
                raise ValueError(
                    f"Unsupported source_role '{resolved_role}'. "
                    f"Allowed roles: {sorted(valid_roles)}."
                )
            src_type_enum = (
                SourceType(resolved_role)
                if resolved_role in {st.value for st in SourceType}
                else SourceType.DOCUMENT
            )
            next_ver = repo.next_source_version(project_id=project["id"], file_name=file_name)
            registered, _ = self._source_registry.register_bytes(
                project_key=project_key,
                file_name=file_name,
                content=content,
                source_type=src_type_enum,
                version_override=next_ver,
            )
            parsed = self._parser.parse(registered)
            preview_txt = " ".join(sp.text for sp in parsed.spans[:3])
            advisory_role = suggest_document_role(file_name, preview_txt)
            # Without an explicit choice, a document that looks like prior art, a report or a
            # reference specification must never be read as the current invention.
            role_needs_confirmation = not explicit_role and advisory_role != resolved_role
            if role_needs_confirmation:
                resolved_role = advisory_role
            if resolved_role in _STATEMENT_LEVEL_ROLES:
                parsed = replace(parsed, spans=split_report_spans(parsed.spans))
            src_row = repo.register_source(
                project_id=project["id"],
                source_key=registered.source_id,
                source_type=(
                    resolved_role if role_needs_confirmation else registered.source_type.value
                ),
                file_name=registered.file_name,
                media_type=registered.media_type,
                size_bytes=registered.size_bytes,
                sha256=registered.sha256,
                version=registered.version,
                storage_ref=registered.storage_ref,
                parse_status=parsed.status,
                source_role=resolved_role,
                parent_source_key=None,
                data_classification=project["data_classification"],
            )
            repo.save_parsed_document(
                project_id=project["id"],
                source_id=src_row["id"],
                source_sha256=registered.sha256,
                parse_status=parsed.status,
                spans=[s.model_dump(mode="json") for s in parsed.spans],
                notes=parsed.notes,
            )
            if project["title"] == UNTITLED and resolved_role in _NAMING_ROLES:
                name = invention_title((sp.text for sp in parsed.spans), file_name)
                repo.update_title(project_id=project["id"], title=name or UNTITLED)
            # Embedded figures become traceable visual sources of their own. Figures of a
            # prior-art document or reference specification never enter invention facts.
            derived_visual_keys: list[str] = []
            derived_visual_records: list[dict[str, Any]] = []
            for vis in parsed.extracted_visuals:
                if vis.extraction_kind == "standalone_image":
                    continue
                opening = opening_describes_invention(
                    parsed.spans, paragraph=vis.paragraph_number, page=vis.page_number
                )
                derived_role = _derived_visual_role(resolved_role, vis.caption, opening=opening)
                vis_ver = repo.next_source_version(
                    project_id=project["id"], file_name=vis.file_name
                )
                vis_src_row = repo.register_source(
                    project_id=project["id"],
                    source_key=vis.asset_id,
                    source_type=SourceType.TECHNICAL_DRAWING.value,
                    file_name=vis.file_name,
                    media_type=vis.media_type,
                    size_bytes=Path(vis.storage_ref).stat().st_size,
                    sha256=vis.image_sha256,
                    version=vis_ver,
                    storage_ref=vis.storage_ref,
                    parse_status="visual_registered_only",
                    source_role=derived_role,
                    parent_source_key=registered.source_id,
                    data_classification=project["data_classification"],
                )
                vis_meta = {
                    "asset_id": vis.asset_id,
                    "parent_source_id": vis.parent_source_id,
                    "parent_source_version": vis.parent_source_version,
                    "parent_file_sha256": vis.parent_file_sha256,
                    "image_sha256": vis.image_sha256,
                    "figure_number": vis.figure_number,
                    "page_number": vis.page_number,
                    "caption": vis.caption,
                    "opening": opening,
                    "document_location": vis.document_location,
                    "extraction_kind": vis.extraction_kind,
                    "source_role": derived_role,
                }
                repo.save_parsed_document(
                    project_id=project["id"],
                    source_id=vis_src_row["id"],
                    source_sha256=vis.image_sha256,
                    parse_status="visual_registered_only",
                    spans=[],
                    notes=json.dumps(vis_meta, ensure_ascii=False),
                )
                derived_visual_keys.append(vis.asset_id)
                derived_visual_records.append(vis_meta)

            # Structured expert conclusions of the authoritative Research Report
            research_report_conclusions: dict[str, Any] | None = None
            if resolved_role == DocumentRole.RESEARCH_REPORT.value and parsed.spans:
                research_report_conclusions = self._save_report_conclusions(
                    repo,
                    project=project,
                    source_key=registered.source_id,
                    source_version=registered.version,
                    source_sha256=registered.sha256,
                    spans=parsed.spans,
                    actor_id=actor_id,
                )

            has_incomplete_processing = bool(
                parsed.missing_text_pages
                or (
                    parsed.vector_drawing_pages
                    and not any(
                        v.extraction_kind == "pdf_vector_render"
                        for v in parsed.extracted_visuals
                    )
                )
            )
            is_invention_input = resolved_role in INVENTION_EXTRACTION_ROLES
            if is_invention_input and (
                next_ver > 1 or repo.get_latest_analysis_version(project_id=project["id"])
            ):
                repo.mark_strategies_and_drafts_stale(project_id=project["id"])
                repo.mark_specifications_stale(project_id=project["id"])
                repo.mark_agent_artifacts_stale(
                    project_id=project["id"], exclude_types=_SOURCE_BOUND_ARTIFACTS
                )
            elif resolved_role == DocumentRole.PRIOR_ART_REFERENCE.value:
                # A new reference can change what is distinguishing about the invention.
                repo.mark_strategies_and_drafts_stale(project_id=project["id"])
                repo.mark_specifications_stale(project_id=project["id"])

            prev_cp = repo.get_workflow_checkpoint(project_id=project["id"])
            prev_payload = dict(prev_cp["state_payload"] or {}) if prev_cp else {}
            # Never bypass invention_analysis or visual_analysis on invention document upload;
            # uploading a prior-art reference preserves the current workflow stage!
            next_stage = (
                "invention_analysis"
                if is_invention_input
                else (prev_cp["current_stage"] if prev_cp else "invention_analysis")
            )
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage=next_stage,
                waiting_for_expert=False if is_invention_input else bool(
                    prev_cp["waiting_for_expert"] if prev_cp else False
                ),
                state_payload={
                    **prev_payload,
                    "last_source_key": registered.source_id,
                    "last_source_role": resolved_role,
                    "derived_visuals": derived_visual_records,
                    "has_incomplete_processing": has_incomplete_processing,
                },
            )
            if is_invention_input:
                repo.update_lifecycle(project_id=project["id"], lifecycle_state="analyzing")
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="upload_and_parse_source",
                target_type="project_source",
                target_id=registered.source_id,
                details={
                    "source_role": resolved_role,
                    "suggested_role": advisory_role,
                    "parse_status": parsed.status,
                    "span_count": len(parsed.spans),
                    "derived_visual_count": len(derived_visual_keys),
                    "has_incomplete_processing": has_incomplete_processing,
                },
            )
            conn.commit()
        return {
            "source_id": registered.source_id,
            "source_role": resolved_role,
            "suggested_role": advisory_role,
            "role_needs_confirmation": role_needs_confirmation,
            "version": registered.version,
            "sha256": registered.sha256,
            "parse_status": parsed.status,
            "missing_text_pages": list(parsed.missing_text_pages),
            "vector_drawing_pages": list(parsed.vector_drawing_pages),
            "has_incomplete_processing": has_incomplete_processing,
            "extracted_visual_source_ids": derived_visual_keys,
            "derived_visual_metadata": derived_visual_records,
            "research_report_conclusions": research_report_conclusions,
            "span_count": len(parsed.spans),
            "spans": [s.model_dump(mode="json") for s in parsed.spans],
        }

    @staticmethod
    def _complete_project_facts(
        repo: PostgresProjectRepository, project: dict[str, Any], understood: dict[str, Any]
    ) -> None:
        """Name and field the expert did not type, as the analysis read them in the sources."""
        title = str(understood.get("invention_title") or "").strip()
        if project["title"] == UNTITLED and title and title != UNTITLED:
            repo.update_title(project_id=project["id"], title=title)
            project["title"] = title
        field = str(understood.get("technical_field") or "").strip()
        if not project["technical_field"] and field and not field.lower().startswith("genel"):
            project["technical_field"] = field

    def _save_report_conclusions(
        self,
        repo: PostgresProjectRepository,
        *,
        project: dict[str, Any],
        source_key: str,
        source_version: int,
        source_sha256: str,
        spans: tuple[SourceSpan, ...],
        actor_id: str,
    ) -> dict[str, Any]:
        result = extract_report(
            tuple(sp for sp in spans if not is_administrative_text(sp.text)),
            source_id=source_key,
            source_version=source_version,
            gateway=self._semantic_gateway,
            provider_key=self._llm_provider_key,
            actor_id=actor_id,
            project_key=project["project_key"],
            classification=DataClassification(project["data_classification"]),
        )
        payload = result.to_payload()
        repo.save_agent_artifact(
            project_id=project["id"],
            artifact_type="research_report_conclusions",
            artifact_key=source_key,
            agent_id="research_report_extractor",
            execution_mode="executed",
            input_fingerprint=source_sha256,
            config_fingerprint=(
                self._llm_provider_key if result.extraction_mode == "semantic" else "deterministic"
            ),
            approval_status="authoritative_expert_input",
            approved_by=actor_id,
            payload=payload,
        )
        return payload

    def _current_report(
        self,
        repo: PostgresProjectRepository,
        project_id: int,
        sources: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Merged conclusions of the newest version of each uploaded Research Report."""
        keys = {str(s["source_key"]) for s in latest_reports(sources)}
        return merge_report_payloads(
            a["payload"]
            for a in repo.list_agent_artifacts(
                project_id=project_id, artifact_type="research_report_conclusions"
            )
            if a["artifact_key"] in keys and a["freshness"] == "current"
        )

    @staticmethod
    def _invention_spans(
        sources: list[dict[str, Any]],
        parsed_docs: list[dict[str, Any]],
    ) -> tuple[SourceSpan, ...]:
        """Statements that may describe the current invention, from current sources only."""
        roles = {int(s["id"]): source_role_of(s) for s in latest_sources(sources)}
        spans: list[SourceSpan] = []
        for doc in parsed_docs:
            role = roles.get(int(doc["source_id"]))
            if role is None:
                continue
            doc_spans = tuple(
                SourceSpan.model_validate(sp, strict=False) for sp in doc.get("spans") or []
            )
            if role == DocumentRole.RESEARCH_REPORT.value:
                doc_spans = invention_spans_of_report(doc_spans)
            elif role == DocumentRole.INVENTOR_QA.value:
                doc_spans = tuple(
                    sp
                    for sp in doc_spans
                    if not _QUESTION_RE.search(sp.text) and not is_prior_art_statement(sp.text)
                )
            spans.extend(sp for sp in doc_spans if not is_administrative_text(sp.text))
        return tuple(spans)

    @staticmethod
    def _prior_art_spans(
        sources: list[dict[str, Any]],
        parsed_docs: list[dict[str, Any]],
        invention: tuple[SourceSpan, ...],
    ) -> tuple[SourceSpan, ...]:
        """What the research report says about known solutions: the background section only."""
        roles = {int(s["id"]): source_role_of(s) for s in latest_sources(sources)}
        known = {s.span_id for s in invention}
        return tuple(
            span
            for doc in parsed_docs
            if roles.get(int(doc["source_id"])) == DocumentRole.RESEARCH_REPORT.value
            for span in (
                SourceSpan.model_validate(sp, strict=False) for sp in doc.get("spans") or []
            )
            if span.span_id not in known and not is_administrative_text(span.text)
        )

    def change_source_role(
        self,
        *,
        project_key: str,
        source_key: str,
        new_role: str,
        actor_id: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Correct a wrong document role and invalidate everything derived from it."""
        role = new_role.strip().lower()
        if role not in {r.value for r in DocumentRole}:
            raise ValueError(f"Unsupported source_role '{new_role}'.")
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "change_source_role")
            sources = repo.list_sources(project_id=project["id"])
            source = next((s for s in sources if s["source_key"] == source_key), None)
            if source is None:
                raise KeyError(f"Source '{source_key}' not found.")
            old_role = source_role_of(source)
            if old_role == role:
                return {"source_id": source_key, "source_role": role, "changed": False}

            figure_meta = _figure_metadata(repo.list_parsed_documents(project_id=project["id"]))
            updated = [source_key]
            repo.update_source_role(
                project_id=project["id"], source_key=source_key, source_role=role
            )
            for child in sources:
                if child.get("parent_source_key") != source_key:
                    continue
                meta = figure_meta.get(int(child["id"]), {})
                child_role = _derived_visual_role(
                    role, str(meta.get("caption") or ""), opening=bool(meta.get("opening"))
                )
                repo.update_source_role(
                    project_id=project["id"],
                    source_key=str(child["source_key"]),
                    source_role=child_role,
                )
                updated.append(str(child["source_key"]))

            if role == DocumentRole.RESEARCH_REPORT.value:
                doc = next(
                    (
                        d
                        for d in repo.list_parsed_documents(project_id=project["id"])
                        if int(d["source_id"]) == int(source["id"])
                    ),
                    None,
                )
                spans = tuple(
                    SourceSpan.model_validate(sp, strict=False)
                    for sp in ((doc or {}).get("spans") or [])
                )
                if spans:
                    self._save_report_conclusions(
                        repo,
                        project=project,
                        source_key=source_key,
                        source_version=int(source["version"]),
                        source_sha256=str(source["sha256"]),
                        spans=spans,
                        actor_id=actor_id,
                    )

            touches_invention = bool({old_role, role} & INVENTION_EXTRACTION_ROLES)
            has_analysis = repo.get_latest_analysis_version(project_id=project["id"]) is not None
            repo.mark_prior_art_stale(project_id=project["id"])
            repo.mark_strategies_and_drafts_stale(project_id=project["id"])
            repo.mark_specifications_stale(project_id=project["id"])
            repo.mark_agent_artifacts_stale(
                project_id=project["id"], exclude_types=_SOURCE_BOUND_ARTIFACTS
            )
            if touches_invention and has_analysis:
                previous = repo.get_workflow_checkpoint(project_id=project["id"])
                repo.save_workflow_checkpoint(
                    project_id=project["id"],
                    thread_id=project_key,
                    current_stage="invention_analysis",
                    waiting_for_expert=False,
                    state_payload=dict(previous["state_payload"] or {}) if previous else {},
                )
                repo.update_lifecycle(project_id=project["id"], lifecycle_state="analyzing")
            repo.record_recompute_event(
                project_id=project["id"],
                trigger_action="change_source_role",
                changed_node_keys=[f"source:{k}" for k in updated],
                stale_node_keys=["analysis", "strategy:active", "claim_draft:active"],
                before_summary={"source_role": old_role},
                after_summary={"source_role": role, "reason": reason},
            )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="change_source_role",
                target_type="project_source",
                target_id=source_key,
                details={"from": old_role, "to": role, "reason": reason},
            )
            conn.commit()
        return {
            "source_id": source_key,
            "source_role": role,
            "previous_role": old_role,
            "changed": True,
            "updated_sources": updated,
            "requires_reanalysis": touches_invention and has_analysis,
        }

    def run_extraction(
        self,
        *,
        project_key: str,
        actor_id: str,
        feedback: str = "",
        fencing_guard=None,
    ) -> dict[str, Any]:
        """Run chunk-aware TechnicalExtractionAgent + visual integration over invention sources."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "run_extraction")
            understood = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="invention_analysis"
            )
            self._complete_project_facts(repo, project, (understood or {}).get("payload") or {})
            sources = repo.list_sources(project_id=project["id"])
            parsed_docs = repo.list_parsed_documents(project_id=project["id"])
            vis_rows = repo.list_visual_analyses(project_id=project["id"])
            earlier = repo.get_latest_analysis_version(project_id=project["id"])
            known = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="known_patent"
            )

            active_sources = latest_sources(sources)
            active_inv_source_ids = {int(x["id"]) for x in active_sources}
            all_spans = self._invention_spans(sources, parsed_docs)
            active_vis_rows = [
                v for v in vis_rows if int(v["source_id"]) in active_inv_source_ids
            ]
            if not all_spans and not active_vis_rows:
                raise ValueError(
                    "No parsed invention source spans or visual drawing analyses available."
                )
            source_set_fp = self._compute_invention_source_fingerprint(
                active_sources, active_vis_rows
            )

        vis_objs = tuple(
            VisualDrawingAnalysis.model_validate(
                {
                    "source_id": str(v["source_id"]),
                    "source_sha256": v.get("source_sha256") or "",
                    "source_version": int(v.get("source_version") or 1),
                    "figure_number": v["figure_number"],
                    "observations": v["observations"] or [],
                    "relations": v["visual_relations"] or [],
                    "cross_modal_findings": v["cross_modal_findings"] or [],
                },
                strict=False,
            )
            for v in active_vis_rows
            if v.get("source_sha256")
        )

        figures = (
            load_figures(active_vis_rows, active_sources) if self._extractor.sees_figures else ()
        )

        # Run chunk-aware LLM extraction strictly OUTSIDE any write transaction
        classification = DataClassification(project["data_classification"])
        if all_spans:
            ext_res, _ext_env = self._extractor.extract_with_envelope(
                project_key=project_key,
                actor_id=actor_id,
                classification=classification,
                spans=tuple(all_spans),
                visual_analyses=vis_objs,
                figures=figures,
                guidance=_extraction_guidance(
                    (understood or {}).get("payload") or {},
                    earlier,
                    feedback,
                    self._retrieval.usual_names(
                        title=str(project["title"] or ""),
                        references=(project_key, *(str(s["file_name"]) for s in active_sources)),
                        known_patent=str((known or {}).get("payload", {}).get("patent") or ""),
                    )
                    if self._shares_corporate_texts
                    else [],
                ),
            )
            evidence_checks = [asdict(c) for c in ext_res.evidence_checks]
            excluded = [{"name": n, "reason": why} for n, why in ext_res.excluded_candidates]
            notes = list(ext_res.notes)
            elements = ext_res.elements
            propositions = ext_res.propositions
            grounded_stmts = ext_res.grounded_statements
            unresolved = ext_res.unresolved_statements
        else:
            # Drawing-only invention input: integrate visual observations as unverified candidates
            elements, propositions = integrate_visual_analyses_into_knowledge(
                elements=(),
                propositions=(),
                visual_analyses=vis_objs,
            )
            grounded_stmts = ()
            unresolved = ()
            evidence_checks = []
            excluded = []
            notes = []

        def _grounded(kind: str) -> tuple[str, ...]:
            return tuple(st.text for st in grounded_stmts if st.kind == kind)

        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            prev = repo.get_latest_analysis_version(project_id=project["id"])
            next_ver = (prev["version_number"] if prev else 0) + 1
            if prev is not None:
                prev_snapshot = TechnicalKnowledgeSnapshot.model_validate(
                    prev["knowledge_snapshot"], strict=False
                )
                elements, propositions, grounded_stmts = stabilize_identities(
                    prev_snapshot, elements, propositions, grounded_stmts
                )
                elements, propositions = carry_expert_statements(
                    prev_snapshot, elements, propositions
                )
            issues = reconcile_knowledge(elements, propositions)
            # Only statements that carry their own evidence become facts of the invention.
            snapshot = TechnicalKnowledgeSnapshot(
                project_key=project_key,
                version_number=next_ver,
                title=project["title"],
                technical_field=project["technical_field"],
                summary=str(((understood or {}).get("payload") or {}).get("summary") or "") or None,
                technical_problem=next(iter(_grounded("technical_problem")), None),
                technical_effect=next(iter(_grounded("technical_effect")), None),
                operating_principle=next(iter(_grounded("operating_principle")), None),
                process_steps=_grounded("process_step"),
                alternatives=_grounded("alternative_embodiment"),
                grounded_statements=grounded_stmts,
                elements=elements,
                propositions=propositions,
                approved_by=None,
            )
            saved_an_row = repo.save_analysis_version(
                project_id=project["id"],
                version_number=next_ver,
                status="in_review",
                knowledge_snapshot=snapshot.model_dump(mode="json"),
                approved_by=None,
            )
            repo.save_agent_artifact(
                project_id=project["id"],
                analysis_version_id=int(saved_an_row["id"]),
                artifact_type="extraction_provenance",
                artifact_key="active",
                agent_id=self._extractor.AGENT_ID,
                execution_mode="executed",
                input_fingerprint=source_set_fp,
                config_fingerprint=self._llm_provider_key,
                payload={
                    "analysis_version_id": int(saved_an_row["id"]),
                    "analysis_version": next_ver,
                    "source_set_fingerprint": source_set_fp,
                    "active_source_ids": sorted(active_inv_source_ids),
                    "element_count": len(elements),
                    "unresolved_statements": [list(u) for u in unresolved],
                    "evidence_checks": evidence_checks,
                    "excluded_candidates": excluded,
                    "notes": notes,
                    "feedback": feedback.strip(),
                    "figures_sent": [f.file_name for f in figures],
                    "prompt": self._extractor.prompt_label,
                },
            )
            # Register/increment persistent dependency nodes (NEVER reset existing versions to 1!)
            existing_deps = {
                d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project["id"])
            }

            def _next_dep_ver(key: str) -> int:
                if key in existing_deps:
                    return int(existing_deps[key]["version_number"]) + 1
                return 1

            for el in elements:
                el_key = f"el:{el.element_id}"
                q_key = f"query:{el.element_id}"
                t_key = f"term:{el.element_id}"
                repo.save_dependency_node(
                    project_id=project["id"],
                    node_type="element",
                    node_key=el_key,
                    version_number=_next_dep_ver(el_key),
                    stale=False,
                    upstream_keys=[],
                )
                repo.save_dependency_node(
                    project_id=project["id"],
                    node_type="query",
                    node_key=q_key,
                    version_number=_next_dep_ver(q_key),
                    stale=bool(prev is not None),
                    upstream_keys=[el_key],
                )
                if prev is not None:
                    for rep_letter in ("A", "B", "C"):
                        rq_key = f"query:{rep_letter}:{el.element_id}"
                        if rq_key in existing_deps:
                            repo.save_dependency_node(
                                project_id=project["id"],
                                node_type="query",
                                node_key=rq_key,
                                version_number=_next_dep_ver(rq_key),
                                stale=True,
                                upstream_keys=[el_key],
                            )
                repo.save_dependency_node(
                    project_id=project["id"],
                    node_type="terminology",
                    node_key=t_key,
                    version_number=_next_dep_ver(t_key),
                    stale=bool(prev is not None),
                    upstream_keys=[q_key],
                )
            repo.save_dependency_node(
                project_id=project["id"],
                node_type="strategy",
                node_key="strategy:active",
                version_number=_next_dep_ver("strategy:active"),
                stale=bool(prev is not None),
                upstream_keys=[f"term:{el.element_id}" for el in elements],
            )
            repo.save_dependency_node(
                project_id=project["id"],
                node_type="claim_draft",
                node_key="claim_draft:active",
                version_number=_next_dep_ver("claim_draft:active"),
                stale=bool(prev is not None),
                upstream_keys=["strategy:active"],
            )
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="expert_technical_review",
                waiting_for_expert=True,
                state_payload={"analysis_version": next_ver},
            )
            repo.update_lifecycle(project_id=project["id"], lifecycle_state="technical_review")
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="run_extraction",
                target_type="analysis_version",
                target_id=str(next_ver),
                details={"element_count": len(elements), "issue_count": len(issues)},
            )
            conn.commit()
        return {
            "analysis_version": next_ver,
            "status": "in_review",
            "snapshot": snapshot.model_dump(mode="json"),
            "reconciliation_issues": [
                {
                    "issue_id": i.issue_id,
                    "kind": i.kind,
                    "description": i.description,
                    "related_element_ids": list(i.related_element_ids),
                }
                for i in issues
            ],
            "llm_provider": self._llm_provider_key,
        }

    def get_analysis(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "read_analysis")
            latest = repo.get_latest_analysis_version(project_id=project["id"])
            deps = repo.list_dependency_nodes(project_id=project["id"])
        if latest is None:
            return {"analysis": None, "dependency_nodes": deps}
        snapshot = TechnicalKnowledgeSnapshot.model_validate(
            latest["knowledge_snapshot"], strict=False
        )
        issues = reconcile_knowledge(snapshot.elements, snapshot.propositions)
        return {
            "analysis": {
                "id": latest["id"],
                "version_number": latest["version_number"],
                "status": latest["status"],
                "approved_by": latest["approved_by"],
                "snapshot": snapshot.model_dump(mode="json"),
            },
            "reconciliation_issues": [
                {
                    "issue_id": i.issue_id,
                    "kind": i.kind,
                    "description": i.description,
                    "related_element_ids": list(i.related_element_ids),
                }
                for i in issues
            ],
            "dependency_nodes": deps,
        }

    def review_analysis(
        self,
        *,
        project_key: str,
        review: AnalysisReviewRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        """Apply granular expert review to latest DB snapshot and propagate selective stale."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "review_analysis")
            latest = repo.get_latest_analysis_version(project_id=project["id"])
            if latest is None:
                raise ValueError("No extracted analysis version found; run extraction first.")

            current = TechnicalKnowledgeSnapshot.model_validate(
                latest["knowledge_snapshot"], strict=False
            )
            if review.title:
                current = current.model_copy(update={"title": review.title.strip()})
                repo.update_title(project_id=project["id"], title=current.title)
            if review.known_patent is not None:
                repo.save_agent_artifact(
                    project_id=project["id"],
                    artifact_type="known_patent",
                    artifact_key="active",
                    agent_id="expert",
                    payload={"patent": review.known_patent.strip()},
                )
            if review.summary is not None:
                current = current.model_copy(update={"summary": review.summary.strip() or None})
            taken_ids = {e.element_id for e in current.elements}
            stated_elements: tuple[AddedElement, ...] = ()
            for item in review.added_elements:
                slug = re.sub(r"[^a-z0-9]+", "_", _ascii_fold(item.canonical_name)).strip("_")
                base = f"el-{slug or 'unsur'}-{item.reference_number or 'x'}"
                element_id, number = base, 2
                while element_id in taken_ids:
                    element_id, number = f"{base}-{number}", number + 1
                taken_ids.add(element_id)
                stated_elements += (
                    AddedElement(element_id=element_id, **item.model_dump()),
                )
            stated_properties = tuple(
                AddedProperty(**a.model_dump()) for a in review.added_properties
            )
            stated_propositions = tuple(
                AddedProposition(**a.model_dump(mode="json")) for a in review.added_propositions
            )
            approved = self._review_service.approve_snapshot(
                current,
                expert_id=actor_id,
                approved_element_ids=(
                    set(review.approved_element_ids)
                    if review.approved_element_ids is not None
                    else None
                ),
                rejected_element_ids=set(review.rejected_element_ids),
                approved_proposition_ids=(
                    set(review.approved_proposition_ids)
                    if review.approved_proposition_ids is not None
                    else None
                ),
                rejected_proposition_ids=set(review.rejected_proposition_ids),
                renamed_elements=review.renamed_elements,
                updated_functions=review.updated_functions,
                updated_parents=review.updated_parents,
                updated_properties=review.updated_properties,
                updated_propositions=review.updated_propositions,
                stated_elements=stated_elements,
                stated_properties=stated_properties,
                stated_propositions=stated_propositions,
                rejected_statement_ids=set(review.rejected_statement_ids),
            )
            source_text = self._source_text(repo, project)
            approved = with_numerals(
                approved, chosen=review.updated_numerals, source_text=source_text
            )

            # Every expert edit becomes a persisted statement, i.e. checkable evidence
            property_owner = {
                p.property_id: e.element_id for e in current.elements for p in e.properties
            }
            proposition_owner = {
                p.proposition_id: p.subject_element_id for p in current.propositions
            }
            names = {e.element_id: e.canonical_name for e in approved.elements}
            statements: list[tuple[str, str, str]] = [
                *(
                    (
                        f"parent:{eid}",
                        f"{names[eid]}: "
                        + (f"{names[to]} unsurunun parçası" if to in names else "üst düzey unsur"),
                        eid,
                    )
                    for eid, to in review.updated_parents.items()
                    if eid in names
                ),
                *(
                    (f"fn:{eid}", f"Expert updated function of {eid}: {text}", eid)
                    for eid, text in review.updated_functions.items()
                ),
                *(
                    (
                        f"prop:{pid}",
                        property_update_statement(pid, value.strip()),
                        property_owner[pid],
                    )
                    for pid, value in review.updated_properties.items()
                ),
                *(
                    (
                        f"rel:{pid}",
                        proposition_update_statement(pid, value.strip()),
                        proposition_owner[pid],
                    )
                    for pid, value in review.updated_propositions.items()
                ),
                *((f"new-el:{a.element_id}", a.statement, a.element_id) for a in stated_elements),
                *(
                    (f"new-prop:{n}", a.statement, a.element_id)
                    for n, a in enumerate(stated_properties, start=1)
                ),
                *(
                    (f"new-rel:{n}", a.statement, a.subject_element_id)
                    for n, a in enumerate(stated_propositions, start=1)
                ),
            ]
            for key, text, element_id in statements:
                repo.record_expert_statement(
                    project_id=project["id"],
                    statement_key=f"review-{key}:v{approved.version_number}",
                    expert_id=actor_id,
                    statement_text=text,
                    related_element_id=element_id,
                )

            self._verify_project_snapshot_evidence(repo, project["id"], approved)

            row = repo.save_analysis_version(
                project_id=project["id"],
                version_number=approved.version_number,
                status="approved",
                knowledge_snapshot=approved.model_dump(mode="json"),
                approved_by=actor_id,
            )

            sync_knowledge_nodes(repo, project_id=project["id"], snapshot=approved)
            baseline = self._last_approved_snapshot(repo, project["id"], before_id=int(row["id"]))
            if baseline is None:
                # First approval: only explicit corrections count as changes.
                baseline = with_numerals(
                    self._review_service.approve_snapshot(current, expert_id=actor_id),
                    source_text=source_text,
                )
            stale_propagated = propagate_change(
                repo,
                project_id=project["id"],
                old=baseline,
                new=approved,
                trigger="review_analysis",
            )
            carried = carry_forward_unaffected(
                repo,
                project=project,
                analysis_row=row,
                snapshot=approved,
                validator=self._validator,
            )
            modified_ids = sorted(diff_snapshots(baseline, approved).element_ids)

            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="corporate_retrieval",
                waiting_for_expert=False,
                state_payload={
                    "analysis_version": approved.version_number,
                    "stale_nodes": list(stale_propagated),
                },
            )
            repo.update_lifecycle(project_id=project["id"], lifecycle_state="terminology_review")
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="review_analysis",
                target_type="analysis_version",
                target_id=str(row["id"]),
                details={"modified_elements": modified_ids},
            )
            conn.commit()
        return {
            "snapshot": approved.model_dump(mode="json"),
            "stale_nodes": list(stale_propagated),
            "carried_forward": carried,
        }

    @staticmethod
    def _last_approved_snapshot(
        repo: PostgresProjectRepository, project_id: int, *, before_id: int
    ) -> TechnicalKnowledgeSnapshot | None:
        row = repo.get_last_approved_analysis(project_id=project_id, before_id=before_id)
        if row is None:
            return None
        return TechnicalKnowledgeSnapshot.model_validate(row["knowledge_snapshot"], strict=False)

    def _verify_project_snapshot_evidence(
        self,
        repo: PostgresProjectRepository,
        project_id: int,
        snapshot: TechnicalKnowledgeSnapshot,
    ) -> None:
        sources = {
            s["source_key"]: s for s in repo.list_sources(project_id=project_id)
        }
        parsed_docs = repo.list_parsed_documents(project_id=project_id)
        spans_by_source: dict[str, list[dict[str, Any]]] = {}
        for doc in parsed_docs:
            for raw_span in doc.get("spans") or []:
                spans_by_source.setdefault(raw_span["source_id"], []).append(raw_span)
        statements = repo.list_expert_statements(project_id=project_id)
        visuals = repo.list_visual_analyses(project_id=project_id)
        verify_snapshot_evidence_integrity(
            snapshot,
            persisted_sources=sources,
            persisted_spans_by_source=spans_by_source,
            persisted_expert_statements=statements,
            persisted_visual_analyses=visuals,
        )

    def approve_analysis(
        self,
        *,
        project_key: str,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str,
    ) -> dict[str, Any]:
        """Validate submitted snapshot version & evidence against persisted DB records."""
        if snapshot.project_key != project_key:
            raise ValueError("Snapshot project_key does not match target project.")
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "approve_analysis")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is not None and snapshot.version_number < int(
                latest_an["version_number"]
            ):
                raise ValueError(
                    f"Cannot approve outdated analysis snapshot v{snapshot.version_number}; "
                    f"latest version is v{latest_an['version_number']}."
                )

            self._verify_project_snapshot_evidence(repo, project["id"], snapshot)

            approved = self._review_service.approve_snapshot(snapshot, expert_id=actor_id)
            row = repo.save_analysis_version(
                project_id=project["id"],
                version_number=approved.version_number,
                status="approved",
                knowledge_snapshot=approved.model_dump(mode="json"),
                approved_by=actor_id,
            )
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="corporate_retrieval",
                waiting_for_expert=False,
                state_payload={"analysis_version": approved.version_number},
            )
            repo.update_lifecycle(project_id=project["id"], lifecycle_state="terminology_review")
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="approve_analysis",
                target_type="analysis_version",
                target_id=str(row["id"]),
            )
            sync_knowledge_nodes(repo, project_id=project["id"], snapshot=approved)
            baseline = self._last_approved_snapshot(repo, project["id"], before_id=int(row["id"]))
            if baseline is not None:
                propagate_change(
                    repo,
                    project_id=project["id"],
                    old=baseline,
                    new=approved,
                    trigger="approve_analysis",
                )
            carry_forward_unaffected(
                repo,
                project=project,
                analysis_row=row,
                snapshot=approved,
                validator=self._validator,
            )
            conn.commit()
        return approved.model_dump(mode="json")

    def _search_scope(
        self,
        meta: dict[str, Any],
        *,
        project_key: str,
        snapshot: TechnicalKnowledgeSnapshot,
        sources: list[dict[str, Any]],
        known: dict[str, Any] | None,
        search_scope: SearchScope = "nearest",
        patent_count: int = SELECTED_PATENTS,
        chosen: tuple[str, ...] = (),
    ) -> InventionScope:
        return self._retrieval.scope_for(
            meta,
            title=snapshot.title,
            element_names=tuple(
                e.canonical_name
                for e in snapshot.elements
                if e.status == EpistemicStatus.VERIFIED
            ),
            references=(
                project_key,
                snapshot.title,
                *(str(s["file_name"]) for s in latest_sources(sources)),
            ),
            known_patent=str((known or {}).get("payload", {}).get("patent") or ""),
            search_scope=search_scope,
            patent_count=patent_count,
            chosen=chosen,
        )

    def nearest_patents(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        """Corporate patents that resemble the approved element list, for the expert to choose."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "nearest_patents")
            latest = repo.get_latest_analysis_version(project_id=project["id"])
            if latest is None or latest["status"] != "approved":
                raise ValueError("Approved technical analysis is required before retrieval.")
            sources = repo.list_sources(project_id=project["id"])
            known = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="known_patent"
            )
        snapshot = TechnicalKnowledgeSnapshot.model_validate(
            latest["knowledge_snapshot"], strict=False
        )
        meta = self._retrieval.get(SearchRepresentationType.NAME_DEFINITION)[2]
        scope = self._search_scope(
            meta,
            project_key=project_key,
            snapshot=snapshot,
            sources=sources,
            known=known,
            patent_count=LISTED_PATENTS,
        )
        own = {normalize_search_key(e.canonical_name) for e in snapshot.elements}
        return {
            "patents": [
                {
                    "file_name": p.file_name,
                    "title": p.title,
                    "rank": p.rank,
                    "score": p.score,
                    "element_count": len(p.element_names),
                    "shared_elements": [
                        n for n in p.element_names if normalize_search_key(n) in own
                    ],
                    "element_names": list(p.element_names),
                }
                for p in scope.selected
            ],
            "excluded_patents": sorted(scope.excluded),
        }

    def run_corporate_retrieval(
        self,
        *,
        project_key: str,
        actor_id: str,
        top_k: int = 5,
        representation_type: str = "B",
        search_scope: SearchScope = "nearest",
        patent_count: int = SELECTED_PATENTS,
        chosen_patents: tuple[str, ...] = (),
        fencing_guard=None,
    ) -> dict[str, Any]:
        """Find corporate terms and definitions for every verified element of the invention."""
        rep_enum = SearchRepresentationType(representation_type.upper())
        # Phase 1: short read transaction to load approved snapshot and dependency state
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "run_retrieval")
            latest_analysis = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_analysis is None or latest_analysis["status"] != "approved":
                raise ValueError("Approved technical analysis is required before retrieval.")

            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_analysis["knowledge_snapshot"], strict=False
            )
            deps = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project["id"])}
            existing_runs = repo.list_retrieval_runs(project_id=project["id"])
            sources = repo.list_sources(project_id=project["id"])
            known = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="known_patent"
            )

        # Phase 2: search strictly OUTSIDE any write transaction so GPU inference never
        # holds SQL locks. A run is reusable only while its query, corpus, model space and
        # visible corporate memory are all unchanged.
        runtime = self._retrieval.get(rep_enum)
        rt_meta = runtime[2]
        promotions = self._retrieval.visible_promotions(
            project_id=int(project["id"]), actor_id=actor_id
        )
        if runtime[0] is None and not promotions:
            raise ValueError(
                f"Corporate search corpus (representation_type='{rep_enum.value}') is not "
                "available in PostgreSQL."
            )
        retrieval_method_label = str(rt_meta["method"])
        corpus_fp = str(rt_meta["corpus_fingerprint"])
        scope = self._search_scope(
            rt_meta,
            project_key=project_key,
            snapshot=snapshot,
            sources=sources,
            known=known,
            search_scope=search_scope,
            patent_count=patent_count,
            chosen=chosen_patents,
        )
        identity = self._retrieval.identity(rt_meta, promotions, top_k=top_k, scope=scope)
        latest_run_by_el: dict[str, dict[str, Any]] = {}
        for run in existing_runs:  # newest first
            if run["representation_type"] == rep_enum.value:
                latest_run_by_el.setdefault(str(run["element_id"]), run)

        computed_entries: list[dict[str, Any]] = []
        reused_runs: list[dict[str, Any]] = []
        for el in snapshot.elements:
            if el.status != EpistemicStatus.VERIFIED:
                continue
            rq_node = deps.get(f"query:{rep_enum.value}:{el.element_id}")
            q_node = rq_node or deps.get(f"query:{el.element_id}")

            query = self._query_builder.build_query(
                snapshot=snapshot,
                element=el,
                representation_type=rep_enum,
                top_k=top_k,
            )
            query_fp = fingerprint(query.model_dump(mode="json"))
            previous = latest_run_by_el.get(el.element_id)
            prev_payload = dict(previous["query_payload"] or {}) if previous else {}
            if (
                previous is not None
                and not (q_node and q_node["stale"])
                and prev_payload.get("query_fingerprint") == query_fp
                and prev_payload.get("retrieval_identity") == identity
            ):
                reused_runs.append(previous)
                continue

            related = {
                p.target_element_id if p.subject_element_id == el.element_id
                else p.subject_element_id
                for p in snapshot.propositions
                if p.status == EpistemicStatus.VERIFIED
                and el.element_id in (p.subject_element_id, p.target_element_id)
            }
            target_ctx = TargetElementContext(
                element_name=el.canonical_name,
                category=el.category,
                technical_function=el.technical_function,
                properties=tuple(
                    p.value for p in el.properties if p.status == EpistemicStatus.VERIFIED
                ),
                related_elements=tuple(
                    e.canonical_name for e in snapshot.elements if e.element_id in related
                ),
                invention_context=snapshot.title,
                technical_problem=snapshot.technical_problem,
            )
            found = self._retrieval.search(
                query=query,
                target=target_ctx,
                aliases=el.aliases,
                runtime=runtime,
                promotions=promotions,
                top_k=top_k,
                scope=scope,
            )
            _research, research_env = self._researcher_agent.research_element(
                element=el,
                snapshot=snapshot,
                raw_candidates=tuple(a.candidate for a in found.assessments),
                raw_scores_by_def_id=found.metadata_by_definition,
                provenance_by_def_id=found.metadata_by_definition,
                corpus_representation=rep_enum.value,  # type: ignore[arg-type]
                retrieval_method=retrieval_method_label,
                corpus_fingerprint=corpus_fp,
                actor_id=actor_id,
                classification=DataClassification(project["data_classification"]),
            )
            suggestions_objs: list[CorporateElementSuggestion] = []
            suggestions_payload: list[dict[str, Any]] = []
            for assessment in found.assessments:
                meta_row = found.metadata_by_definition.get(assessment.candidate.definition_id, {})
                sug = CorporateElementSuggestion.from_assessment(
                    el.element_id,
                    assessment,
                    retrieval_method=retrieval_method_label,
                    **{
                        key: meta_row.get(key)
                        for key in (
                            "lexical_rank",
                            "lexical_score",
                            "dense_rank",
                            "dense_similarity",
                            "fused_score",
                            "rerank_score",
                            "selected_patent_rank",
                            "patent_title",
                            "excel_sheet_name",
                            "excel_row_number",
                        )
                    },
                    match_kind=str(meta_row.get("match_kind") or "hybrid"),
                )
                suggestions_objs.append(sug)
                suggestions_payload.append(sug.model_dump(mode="json"))

            proposal = self._terminology_service.propose_definition(
                snapshot=snapshot,
                element=el,
                suggestions=tuple(suggestions_objs),
            )
            computed_entries.append(
                {
                    "element": el,
                    "q_node": q_node,
                    "query_payload": {
                        **query.model_dump(mode="json"),
                        "retrieval_runtime": rt_meta,
                        "retrieval_identity": identity,
                        **scope.payload(),
                        "reranker": self._retrieval.reranker_name,
                        "query_fingerprint": query_fp,
                        "query_text": query.technical_description,
                        "term_status": found.term_status,
                        "widened": found.widened,
                        "no_suitable_match": found.no_suitable_match,
                        "agent_id": research_env.agent_id,
                    },
                    "suggestions_payload": suggestions_payload,
                    "proposal": proposal,
                }
            )

        # Phase 3: short atomic write transaction to persist retrieval runs & terminology proposals
        recomputed_elements: list[str] = []
        runs_out: list[dict[str, Any]] = []
        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            decisions = repo.list_terminology_decisions(project_id=project["id"])
            current_decisions = effective_decisions(
                decisions, analysis_version_id=int(latest_analysis["id"])
            )
            for entry in computed_entries:
                el = entry["element"]
                q_node = entry["q_node"]
                proposal = entry["proposal"]
                saved_run = repo.save_retrieval_run(
                    project_id=project["id"],
                    analysis_version_id=latest_analysis["id"],
                    element_id=el.element_id,
                    representation_type=rep_enum.value,
                    method=retrieval_method_label,
                    corpus_fingerprint=corpus_fp,
                    query_payload=entry["query_payload"],
                    results=entry["suggestions_payload"],
                )
                runs_out.append(saved_run)
                decision = current_decisions.get(el.element_id)
                if decision is None or decision["status"] != "approved":
                    # A new search never overrides an approval that is still valid.
                    repo.save_terminology_decision(
                        project_id=project["id"],
                        analysis_version_id=latest_analysis["id"],
                        element_id=el.element_id,
                        canonical_term=proposal.canonical_term,
                        aliases=list(proposal.aliases),
                        definition_text=proposal.invention_specific_definition,
                        source_basis="invention_verified",
                        status="proposed",
                        version_number=next_decision_version(decisions, el.element_id),
                        approved_by=None,
                    )
                rq_key = f"query:{rep_enum.value}:{el.element_id}"
                prev_rq = deps.get(rq_key)
                repo.save_dependency_node(
                    project_id=project["id"],
                    node_type="query",
                    node_key=rq_key,
                    version_number=(int(prev_rq["version_number"]) + 1) if prev_rq else 1,
                    stale=False,
                    upstream_keys=(
                        deps[f"query:{el.element_id}"]["upstream_keys"]
                        if f"query:{el.element_id}" in deps
                        else [f"el:{el.element_id}"]
                    ),
                )
                if f"query:{el.element_id}" in deps:
                    base_q = deps[f"query:{el.element_id}"]
                    repo.save_dependency_node(
                        project_id=project["id"],
                        node_type="query",
                        node_key=base_q["node_key"],
                        version_number=base_q["version_number"] + 1,
                        stale=False,
                        upstream_keys=base_q["upstream_keys"],
                    )
                recomputed_elements.append(el.element_id)

            prev_cp = repo.get_workflow_checkpoint(project_id=project["id"])
            prev_payload = dict(prev_cp["state_payload"] or {}) if prev_cp else {}
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="element_suggestion",
                waiting_for_expert=False,
                state_payload={
                    **prev_payload,
                    "recomputed_elements": recomputed_elements,
                    "retrieval_method": retrieval_method_label,
                },
            )
            conn.commit()
        return {
            "method": retrieval_method_label,
            "corpus_fingerprint": corpus_fp,
            "document_count": rt_meta["document_count"],
            "embedding_model_id": rt_meta["embedding_model_id"],
            "embedding_model_name": rt_meta["embedding_model_name"],
            "active_promotion_count": len(promotions),
            "recomputed_elements": recomputed_elements,
            "reused_elements": [str(r["element_id"]) for r in reused_runs],
            "runs": runs_out,
        }

    def list_retrieval_and_terminology(
        self, *, project_key: str, actor_id: str
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "read_retrieval")
            runs = repo.list_retrieval_runs(project_id=project["id"])
            terms = repo.list_terminology_decisions(project_id=project["id"])
        return {"retrieval_runs": runs, "terminology_decisions": terms}

    def review_terminology(
        self,
        *,
        project_key: str,
        payload: TerminologyReviewRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "review_terminology")
            latest_analysis = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_analysis is None:
                raise ValueError("No analysis version found.")

            cur_snap = TechnicalKnowledgeSnapshot.model_validate(
                latest_analysis["knowledge_snapshot"], strict=False
            )
            if payload.element_id not in {e.element_id for e in cur_snap.elements}:
                raise ValueError(
                    f"Element '{payload.element_id}' is not part of the current analysis."
                )
            decisions = repo.list_terminology_decisions(project_id=project["id"])
            shown = effective_decisions(
                decisions, analysis_version_id=int(latest_analysis["id"])
            ).get(payload.element_id)
            candidates = [
                c
                for r in repo.list_retrieval_runs(project_id=project["id"])
                if r["element_id"] == payload.element_id
                for c in r["results"] or []
            ]
            chosen = next(
                (c for c in candidates if c.get("definition_id") == payload.selected_definition_id),
                None,
            )
            if payload.selected_definition_id is not None and chosen is None:
                raise ValueError(
                    "The selected corporate record was not suggested for this element."
                )
            saved = repo.save_terminology_decision(
                project_id=project["id"],
                analysis_version_id=latest_analysis["id"],
                element_id=payload.element_id,
                canonical_term=payload.canonical_term,
                aliases=payload.aliases,
                definition_text=payload.definition_text,
                source_basis=(
                    f"corporate:{payload.selected_definition_id}"
                    if chosen is not None
                    else "expert_reviewed"
                ),
                status=payload.decision,
                version_number=next_decision_version(decisions, payload.element_id),
                approved_by=actor_id if payload.decision == "approved" else None,
            )
            offered_term = str(
                chosen["suggested_term"]
                if chosen is not None
                else (shown or {}).get("canonical_term") or ""
            )
            offered_text = str(
                chosen["corporate_definition"]
                if chosen is not None
                else (shown or {}).get("definition_text") or ""
            )
            repo.save_agent_artifact(
                project_id=project["id"],
                analysis_version_id=int(latest_analysis["id"]),
                artifact_type="expert_selection",
                artifact_key=f"term:{payload.element_id}:{saved['version_number']}",
                agent_id="expert",
                approval_status=payload.decision,
                approved_by=actor_id,
                payload={
                    "kind": "terminology",
                    "element_id": payload.element_id,
                    "suggestion_shown": bool(offered_term),
                    "accepted_as_is": payload.decision == "approved"
                    and offered_term == payload.canonical_term
                    and offered_text.strip() == payload.definition_text.strip(),
                    "selected_definition_id": payload.selected_definition_id,
                },
            )
            deps = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project["id"])}
            for qk in (
                f"query:{payload.element_id}",
                f"query:A:{payload.element_id}",
                f"query:B:{payload.element_id}",
                f"query:C:{payload.element_id}",
            ):
                q_node = deps.get(qk)
                if q_node and q_node.get("stale") and payload.decision == "approved":
                    repo.save_dependency_node(
                        project_id=project["id"],
                        node_type="query",
                        node_key=qk,
                        version_number=q_node["version_number"] + 1,
                        stale=False,
                        upstream_keys=q_node["upstream_keys"],
                    )
            t_node = deps.get(f"term:{payload.element_id}")
            if t_node:
                repo.save_dependency_node(
                    project_id=project["id"],
                    node_type="terminology",
                    node_key=f"term:{payload.element_id}",
                    version_number=t_node["version_number"] + 1,
                    stale=False,
                    upstream_keys=t_node["upstream_keys"],
                )
            # Advance past terminology_review ONLY when ALL verified elements have
            # latest effective decision == 'approved' (never on partial or superseded approval!)
            approved_ids = set(
                approved_term_map(
                    repo.list_terminology_decisions(project_id=project["id"]),
                    analysis_version_id=int(latest_analysis["id"]),
                )
            )
            required_ids = verified_element_ids(cur_snap)
            all_terms_approved = bool(required_ids) and required_ids <= approved_ids
            prev_cp = repo.get_workflow_checkpoint(project_id=project["id"])
            prev_payload = dict(prev_cp["state_payload"] or {}) if prev_cp else {}
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="prior_art_analysis" if all_terms_approved else "terminology_review",
                waiting_for_expert=not all_terms_approved,
                state_payload={
                    **prev_payload,
                    "last_term_element": payload.element_id,
                    "all_terminology_approved": all_terms_approved,
                },
            )
            if all_terms_approved:
                repo.update_lifecycle(project_id=project["id"], lifecycle_state="strategy_review")
            conn.commit()
        return saved

    def approve_strategy_and_assemble(
        self,
        *,
        project_key: str,
        targets: tuple[ProtectionTarget, ...],
        actor_id: str,
        fencing_guard=None,
    ) -> dict[str, Any]:
        # Phase 1 (SHORT READ / PREPARE): load authoritative inputs & release DB lock before LLM
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "assemble_claims")
            latest_analysis = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_analysis is None or latest_analysis["status"] != "approved":
                raise ValueError("Approved technical analysis is required before claim assembly.")

            fence_analysis_id = int(latest_analysis["id"])
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_analysis["knowledge_snapshot"],
                strict=False,
            )

            # Unconditionally check critical missing-info gaps even if UI never opened /questions!
            persisted_qs = {
                q["question_key"]: q
                for q in repo.list_missing_info_questions(
                    project_id=project["id"],
                    analysis_version_id=fence_analysis_id,
                )
            }
            live_issues = reconcile_knowledge(snapshot.elements, snapshot.propositions)
            live_qs = self._question_service.generate_questions(snapshot, live_issues)
            blocking_qs = [
                q.question_key
                for q in live_qs
                if q.priority in BLOCKING_PRIORITIES
                and persisted_qs.get(q.question_key, {}).get("status")
                not in RESOLVED_QUESTION_STATUSES
            ]
            for qk, qrow in persisted_qs.items():
                if (
                    qrow["priority"] in BLOCKING_PRIORITIES
                    and qrow["status"] == "open"
                    and qk not in blocking_qs
                ):
                    blocking_qs.append(qk)
            if blocking_qs and self._asks_questions:
                raise ValueError(
                    "Cannot assemble claims while high-priority missing information "
                    f"questions remain open: {sorted(blocking_qs)}."
                )

            approved_terms = approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=fence_analysis_id,
            )

            names = {e.element_id: e.canonical_name for e in snapshot.elements}
            without_term = sorted(
                names.get(e, e)
                for e in {e for t in targets for e in t.element_ids} - approved_terms.keys()
            )
            if without_term:
                raise ValueError(
                    "Approve the terminology of these elements before assembling claims: "
                    + ", ".join(without_term)
                )

            prev_strat = repo.get_latest_strategy(project_id=project["id"])
            base_strat_ver = (prev_strat["version_number"] if prev_strat else 0) + 1
            prev_draft = repo.get_latest_claim_draft(project_id=project["id"])
            next_draft_ver = (prev_draft["version_number"] if prev_draft else 0) + 1
            proj_classification = DataClassification(project["data_classification"])
            strategy_warnings = self._strategy_warnings(repo, project["id"])
            documents = self._invention_spans(
                repo.list_sources(project_id=project["id"]),
                repo.list_parsed_documents(project_id=project["id"]),
            )

        # Phase 2 (COMPUTE OUTSIDE DB TXN): assemble, validate, and run LLM Critic
        strategy = ProtectionStrategy(
            project_key=project_key,
            analysis_version=snapshot.version_number,
            version_number=base_strat_ver,
            targets=targets,
        ).approve(expert_id=actor_id)

        draft, claim_env = self._claim_gen_agent.generate(
            snapshot=snapshot,
            strategy=strategy,
            terminology_map=approved_terms,
            documents=documents,
            actor_id=actor_id,
            classification=proj_classification,
        )
        draft, preserved_modules = preserve_expert_wording(
            draft,
            self._draft_from_row(project_key, snapshot, base_strat_ver, prev_draft),
            title=snapshot.title,
        )
        validation = self._validator.validate(
            draft=draft,
            snapshot=snapshot,
            strategy=strategy,
            approved_terms=approved_terms,
        )
        critic_out = self._critic.critique(
            draft=draft,
            actor_id=actor_id,
            classification=proj_classification,
            snapshot=snapshot,
            strategy=strategy,
        )
        draft = ClaimDraft.model_validate(
            {**draft.model_dump(mode="python"), "version_number": next_draft_ver}
        )

        # Phase 3 (SHORT ATOMIC PUBLISH): re-verify fence & analysis version before persisting
        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            cur_an = repo.get_latest_analysis_version(project_id=project["id"])
            if (
                cur_an is None
                or int(cur_an["id"]) != fence_analysis_id
                or cur_an["status"] != "approved"
            ):
                raise ValueError(
                    "Technical analysis version changed during claim assembly/critic "
                    "computation; stale result rejected."
                )
            strat_row = repo.save_protection_strategy(
                project_id=project["id"],
                analysis_version_id=fence_analysis_id,
                version_number=strategy.version_number,
                targets=[t.model_dump(mode="json") for t in strategy.targets],
                status=strategy.status,
                approved_by=actor_id,
            )
            repo.save_claim_draft(
                project_id=project["id"],
                analysis_version_id=fence_analysis_id,
                strategy_version_id=strat_row["id"],
                version_number=draft.version_number,
                claims=[c.model_dump(mode="json") for c in draft.claims],
                validation_summary=validation.model_dump(mode="json"),
                critic_summary=critic_out.model_dump(mode="json"),
                status="in_review",
                approved_by=None,
            )
            sync_claim_nodes(repo, project_id=project["id"], strategy=strategy, draft=draft)
            repo.mark_specifications_stale(project_id=project["id"])
            prev_cp = repo.get_workflow_checkpoint(project_id=project["id"])
            prev_payload = dict(prev_cp["state_payload"] or {}) if prev_cp else {}
            repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage="claim_assembly",
                waiting_for_expert=False,
                state_payload={
                    **prev_payload,
                    "draft_version": draft.version_number,
                },
            )
            repo.update_lifecycle(project_id=project["id"], lifecycle_state="validation_review")
            conn.commit()
        return {
            "strategy": strategy.model_dump(mode="json"),
            "draft": draft.model_dump(mode="json"),
            "validation": validation.model_dump(mode="json"),
            "critic": critic_out.model_dump(mode="json"),
            "preserved_modules": list(preserved_modules),
            "warnings": [*strategy_warnings, *claim_env.warnings],
        }

    @staticmethod
    def _draft_from_row(
        project_key: str,
        snapshot: TechnicalKnowledgeSnapshot,
        strategy_version: int,
        row: dict[str, Any] | None,
    ) -> ClaimDraft | None:
        if row is None:
            return None
        return ClaimDraft.model_validate(
            {
                "project_key": project_key,
                "analysis_version": snapshot.version_number,
                "strategy_version": strategy_version,
                "version_number": row["version_number"],
                "claims": row["claims"],
                "status": row["status"],
                "approved_by": row["approved_by"],
            },
            strict=False,
        )

    def edit_claim_module(
        self,
        *,
        project_key: str,
        claim_id: str,
        payload: ClaimModuleEditRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        """Edit one claim module, reassemble claim text, re-validate, and persist new version."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "edit_claim_module")
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            if latest_draft is None:
                raise ValueError("No claim draft exists to edit.")
            analysis_row = repo.get_analysis_version_by_id(
                project_id=project["id"],
                analysis_version_id=latest_draft["analysis_version_id"],
            )
            strat_row = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=latest_draft["strategy_version_id"],
            )
            assert analysis_row is not None and strat_row is not None
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                analysis_row["knowledge_snapshot"], strict=False
            )
            draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": analysis_row["version_number"],
                    "strategy_version": strat_row["version_number"],
                    "version_number": latest_draft["version_number"],
                    "claims": latest_draft["claims"],
                    "status": latest_draft["status"],
                    "approved_by": latest_draft["approved_by"],
                },
                strict=False,
            )

            new_draft = replace_module_text(
                draft,
                claim_id=claim_id,
                module_id=payload.module_id,
                new_text=payload.new_text,
                title=snapshot.title,
            ).model_copy(update={"version_number": draft.version_number + 1})
            bound_strategy = ProtectionStrategy.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": analysis_row["version_number"],
                    "version_number": strat_row["version_number"],
                    "targets": strat_row["targets"],
                    "status": strat_row["status"],
                    "approved_by": strat_row["approved_by"],
                },
                strict=False,
            )
            approved_terms = approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=int(analysis_row["id"]),
            )

            validation = self._validator.validate(
                draft=new_draft,
                snapshot=snapshot,
                strategy=bound_strategy,
                approved_terms=approved_terms,
            )
            base_draft_ver = draft.version_number
            project_id_local = int(project["id"])
            analysis_id_local = int(analysis_row["id"])
            strat_id_local = int(strat_row["id"])
            classification_local = DataClassification(project["data_classification"])

        # Run LLM critic strictly OUTSIDE any PostgreSQL transaction
        critic_out = self._critic.critique(
            draft=new_draft,
            actor_id=actor_id,
            classification=classification_local,
            snapshot=snapshot,
            strategy=bound_strategy,
        )

        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            cur_draft = repo.get_latest_claim_draft(project_id=project_id_local)
            if cur_draft is None or int(cur_draft["version_number"]) != base_draft_ver:
                raise ValueError(
                    "Claim draft changed concurrently during critic evaluation; retry edit."
                )
            repo.save_claim_draft(
                project_id=project_id_local,
                analysis_version_id=analysis_id_local,
                strategy_version_id=strat_id_local,
                version_number=new_draft.version_number,
                claims=[c.model_dump(mode="json") for c in new_draft.claims],
                validation_summary=validation.model_dump(mode="json"),
                critic_summary=critic_out.model_dump(mode="json"),
                status="in_review",
                approved_by=None,
            )
            repo.mark_specifications_stale(project_id=project_id_local)
            sync_claim_nodes(
                repo, project_id=project_id_local, strategy=bound_strategy, draft=new_draft
            )
            self._mark_section_nodes_stale(repo, project_id_local, ("claims",))
            conn.commit()
        return {
            "draft": new_draft.model_dump(mode="json"),
            "validation": validation.model_dump(mode="json"),
            "critic": critic_out.model_dump(mode="json"),
        }

    def get_claims(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "read_claims")
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            deps = repo.list_dependency_nodes(project_id=project["id"])
        return {
            "draft": latest_draft,
            "stale_nodes": [d["node_key"] for d in deps if d["stale"]],
        }

    def approve_final_draft(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        """Approve latest claim draft using its ORIGINAL bound analysis & strategy IDs."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "approve_final_draft")
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            latest_analysis = repo.get_latest_analysis_version(project_id=project["id"])
            latest_strategy = repo.get_latest_strategy(project_id=project["id"])
            if latest_draft is None or latest_analysis is None or latest_strategy is None:
                raise ValueError("No claim draft available for final approval.")

            if latest_draft["status"] == "stale":
                raise ValueError("Cannot approve a stale claim draft; reassemble first.")
            if latest_draft["analysis_version_id"] != latest_analysis["id"]:
                raise ValueError(
                    "Claim draft targets an older analysis version; reassemble before approval."
                )
            if latest_draft["strategy_version_id"] != latest_strategy["id"]:
                raise ValueError(
                    "Claim draft targets an older protection strategy; reassemble before approval."
                )

            bound_analysis = repo.get_analysis_version_by_id(
                project_id=project["id"],
                analysis_version_id=latest_draft["analysis_version_id"],
            )
            bound_strat = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=latest_draft["strategy_version_id"],
            )
            assert bound_analysis is not None and bound_strat is not None

            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                bound_analysis["knowledge_snapshot"],
                strict=False,
            )
            bound_strategy = ProtectionStrategy.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": bound_analysis["version_number"],
                    "version_number": bound_strat["version_number"],
                    "targets": bound_strat["targets"],
                    "status": bound_strat["status"],
                    "approved_by": bound_strat["approved_by"],
                },
                strict=False,
            )
            approved_terms = approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=int(bound_analysis["id"]),
            )

            draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": bound_analysis["version_number"],
                    "strategy_version": bound_strat["version_number"],
                    "version_number": latest_draft["version_number"],
                    "claims": latest_draft["claims"],
                    "status": latest_draft["status"],
                    "approved_by": latest_draft["approved_by"],
                },
                strict=False,
            )
            stale_keys = claim_blocking_stale_keys(
                repo.list_dependency_nodes(project_id=project["id"])
            )
            validation = self._validator.validate(
                draft=draft,
                snapshot=snapshot,
                strategy=bound_strategy,
                approved_terms=approved_terms,
                stale_node_keys=stale_keys,
            )
            if not validation.passed:
                raise ValueError(
                    "Claim draft failed deterministic validation: "
                    + "; ".join(f"{i.rule_id} ({i.message})" for i in validation.issues)
                )

            approved = draft.approve(expert_id=actor_id)
            approved_row = repo.save_claim_draft(
                project_id=project["id"],
                analysis_version_id=bound_analysis["id"],
                strategy_version_id=bound_strat["id"],
                version_number=approved.version_number,
                claims=[c.model_dump(mode="json") for c in approved.claims],
                validation_summary=validation.model_dump(mode="json"),
                critic_summary=latest_draft.get("critic_summary") or {},
                status="approved",
                approved_by=actor_id,
            )
            spec_row = repo.get_latest_specification(project_id=project["id"])
            if (
                spec_row is not None
                and spec_row["status"] != "stale"
                and int(spec_row["claim_draft_id"]) == int(latest_draft["id"])
            ):
                # Approval changes the draft's status, not its text, so the specification
                # written for this draft stays valid and is rebound to the approved row.
                spec_row = repo.save_specification(
                    project_id=project["id"],
                    analysis_version_id=spec_row["analysis_version_id"],
                    claim_draft_id=int(approved_row["id"]),
                    jurisdiction=spec_row["jurisdiction"],
                    rule_version=spec_row["rule_version"],
                    version_number=int(spec_row["version_number"]) + 1,
                    sections=spec_row["sections"],
                    validation_summary=spec_row["validation_summary"],
                    status=spec_row["status"],
                    approved_by=spec_row["approved_by"],
                )
                next_stage = "final_expert_review"
            else:
                spec_row = None
                next_stage = "specification_generation"
            self._save_final_stage(
                repo,
                project=project,
                fallback_stage=next_stage,
                claims_approved=True,
                specification_approved=bool(spec_row and spec_row["status"] == "approved"),
            )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="approve_final_draft",
                target_type="claim_draft",
                target_id=str(approved.version_number),
            )
            conn.commit()
        return approved.model_dump(mode="json")

    def _save_final_stage(
        self,
        repo: PostgresProjectRepository,
        *,
        project: dict[str, Any],
        fallback_stage: str,
        claims_approved: bool,
        specification_approved: bool,
    ) -> None:
        """The workflow completes only when claims and specification are both approved."""
        done = claims_approved and specification_approved
        previous = repo.get_workflow_checkpoint(project_id=project["id"])
        repo.save_workflow_checkpoint(
            project_id=project["id"],
            thread_id=project["project_key"],
            current_stage="completed" if done else fallback_stage,
            waiting_for_expert=not done and fallback_stage == "final_expert_review",
            state_payload=dict(previous["state_payload"] or {}) if previous else {},
        )
        repo.update_lifecycle(
            project_id=project["id"],
            lifecycle_state="approved_for_export" if claims_approved else "validation_review",
        )

    @staticmethod
    def _mark_section_nodes_stale(
        repo: PostgresProjectRepository, project_id: int, section_keys: tuple[str, ...]
    ) -> None:
        for node in repo.list_dependency_nodes(project_id=project_id):
            if node["node_key"] in {f"section:{k}" for k in section_keys}:
                repo.save_dependency_node(
                    project_id=project_id,
                    node_type=node["node_type"],
                    node_key=node["node_key"],
                    version_number=int(node["version_number"]),
                    stale=True,
                    upstream_keys=list(node["upstream_keys"]),
                )

    def export_docx(
        self,
        *,
        project_key: str,
        actor_id: str,
        allow_unapproved_preview: bool = False,
    ) -> Path:
        """Export DOCX using ORIGINAL bound analysis/strategy IDs and rejecting stale drafts."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "export_docx")
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            latest_analysis = repo.get_latest_analysis_version(project_id=project["id"])
            latest_strategy = repo.get_latest_strategy(project_id=project["id"])
            if latest_draft is None or latest_analysis is None:
                raise ValueError("No claim draft available to export.")

            if not allow_unapproved_preview:
                if latest_draft["status"] == "stale":
                    raise ValueError("Stale claim draft cannot be exported as final DOCX.")
                if latest_draft["analysis_version_id"] != latest_analysis["id"]:
                    raise ValueError(
                        "Claim draft is bound to an outdated analysis version; reassemble first."
                    )
                if latest_strategy is None or (
                    latest_draft["strategy_version_id"] != latest_strategy["id"]
                ):
                    raise ValueError(
                        "Claim draft is bound to an outdated protection strategy; reassemble first."
                    )
                if latest_strategy["status"] != "approved":
                    raise ValueError(
                        "Bound protection strategy is not approved; cannot export final DOCX."
                    )

            bound_analysis = repo.get_analysis_version_by_id(
                project_id=project["id"],
                analysis_version_id=latest_draft["analysis_version_id"],
            )
            bound_strat = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=latest_draft["strategy_version_id"],
            )
            assert bound_analysis is not None and bound_strat is not None

            draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": bound_analysis["version_number"],
                    "strategy_version": bound_strat["version_number"],
                    "version_number": latest_draft["version_number"],
                    "claims": latest_draft["claims"],
                    "status": latest_draft["status"],
                    "approved_by": latest_draft["approved_by"],
                },
                strict=False,
            )
        out_dir = Path(tempfile.mkdtemp(prefix="patent_docx_"))
        out_path = out_dir / f"{project_key}_claims_v{draft.version_number}.docx"
        export_claim_draft_docx(
            draft,
            out_path,
            allow_unapproved_preview=allow_unapproved_preview,
        )
        return out_path

    def enqueue_project_job(
        self,
        *,
        project_key: str,
        request: EnqueueJobRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        """Enqueue a durable PostgreSQL background job fenced to current input_version."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "enqueue_job")
            if request.job_type in {"technical_extraction", "visual_analysis"}:
                sources = repo.list_sources(project_id=project["id"])
                input_ver = max((int(s["id"]) for s in sources), default=0)
            elif request.job_type in {
                "corporate_retrieval",
                "prior_art_analysis",
                "claim_assembly",
            }:
                latest_an = repo.get_latest_analysis_version(project_id=project["id"])
                input_ver = int(latest_an["version_number"]) if latest_an else 0
            elif request.job_type == "specification_generation":
                latest_dr = repo.get_latest_claim_draft(project_id=project["id"])
                input_ver = int(latest_dr["version_number"]) if latest_dr else 0
            else:
                input_ver = 1

            job_payload = {
                **request.payload,
                "project_key": project_key,
                "actor_id": actor_id,
            }
            job, created = repo.enqueue_job(
                project_id=project["id"],
                job_type=request.job_type,
                idempotency_key=request.idempotency_key,
                payload=job_payload,
                input_version=max(1, input_ver),
            )
            conn.commit()
        return {"job": job, "created": created}

    def list_project_jobs(self, *, project_key: str, actor_id: str) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_jobs")
            return repo.list_jobs(project_id=project["id"])

    # --- Full Architecture Services (Packages 2, 4, 6, 7, 8, 11) ---

    def run_visual_analysis(
        self,
        *,
        project_key: str,
        source_id: str,
        figure_number: str | None = None,
        caption_or_hints: str = "",
        actor_id: str,
        fencing_guard=None,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "run_visual_analysis")
            sources = repo.list_sources(project_id=project["id"])
            src = next((s for s in sources if s["source_key"] == source_id), None)
            if src is None:
                raise KeyError(f"Source '{source_id}' not found in project '{project_key}'.")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            understood = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="invention_analysis"
            )
            known_els: tuple[dict[str, Any], ...] = ()
            if latest_an is not None:
                snap = latest_an["knowledge_snapshot"] or {}
                known_els = tuple(snap.get("elements") or ())
            meta = _figure_metadata(repo.list_parsed_documents(project_id=project["id"])).get(
                int(src["id"]), {}
            )

        analysis = self._visual_agent.analyze_figure(
            project_key=project_key,
            actor_id=actor_id,
            classification=DataClassification(project["data_classification"]),
            source_id=src["source_key"],
            source_sha256=src["sha256"],
            file_name=src["file_name"],
            storage_ref=src["storage_ref"],
            source_version=int(src["version"]),
            figure_number=figure_number or str(meta.get("figure_number") or "1"),
            known_elements=known_els,
            caption_or_hints="\n".join(
                part
                for part in (
                    caption_or_hints or str(meta.get("caption") or ""),
                    _part_names_hint((understood or {}).get("payload") or {}),
                )
                if part
            ),
        )
        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            saved = repo.save_visual_analysis(
                project_id=project["id"],
                source_id=src["id"],
                source_sha256=analysis.source_sha256,
                source_version=analysis.source_version,
                figure_number=analysis.figure_number,
                observations=[o.model_dump(mode="json") for o in analysis.observations],
                visual_relations=[r.model_dump(mode="json") for r in analysis.relations],
                cross_modal_findings=[
                    f.model_dump(mode="json") for f in analysis.cross_modal_findings
                ],
                provider_metadata={
                    "provider_id": analysis.provider_id,
                    "model_id": analysis.model_id,
                    "is_mock": analysis.is_mock,
                },
            )
            conn.commit()
        return saved

    def list_visual_analyses(self, *, project_key: str, actor_id: str) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_visual_analyses")
            rows = repo.list_visual_analyses(project_id=project["id"])
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
        if latest_an is None:
            return rows
        # Drawings are read before the elements exist, so the stored comparison knows none.
        elements = tuple((latest_an["knowledge_snapshot"] or {}).get("elements") or ())
        for row in rows:
            observations, findings = compare_with_text(
                tuple(
                    VisualElementObservation.model_validate(o, strict=False)
                    for o in row["observations"] or ()
                ),
                elements,
                figure_number=str(row["figure_number"]),
            )
            row["observations"] = [o.model_dump(mode="json") for o in observations]
            row["cross_modal_findings"] = [f.model_dump(mode="json") for f in findings]
        return rows

    def list_or_generate_questions(
        self, *, project_key: str, actor_id: str
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_questions")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is None or not self._asks_questions:
                return {"questions": [], "has_blocking_gaps": False}
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            existing = {
                q["question_key"]: q
                for q in repo.list_missing_info_questions(
                    project_id=project["id"],
                    analysis_version_id=latest_an["id"],
                )
            }
            issues = reconcile_knowledge(snapshot.elements, snapshot.propositions)
            generated = self._question_service.generate_questions(snapshot, issues)
            history = {
                q["question_key"]: q
                for q in repo.list_missing_info_questions(project_id=project["id"])
            }
            for q in generated:
                if q.question_key in existing:
                    continue
                earlier = history.get(q.question_key)
                dismissed = earlier is not None and earlier["status"] == "dismissed"
                # Each analysis version gets its own row, so an open question stays
                # answerable after the analysis moves on. A reasoned dismissal persists.
                existing[q.question_key] = repo.save_missing_info_question(
                    project_id=project["id"],
                    analysis_version_id=latest_an["id"],
                    question_key=q.question_key,
                    priority=q.priority,
                    element_id=q.element_id,
                    question_text=q.question_text,
                    alternatives=list(q.alternatives),
                    status="dismissed" if dismissed else "open",
                    answer_text=earlier["answer_text"] if dismissed else None,
                    answered_by=earlier["answered_by"] if dismissed else None,
                    version_number=(int(earlier["version_number"]) + 1) if earlier else 1,
                )
            conn.commit()
            all_qs = list(existing.values())
            blocking = any(
                q["priority"] in BLOCKING_PRIORITIES and q["status"] == "open" for q in all_qs
            )
        return {"questions": all_qs, "has_blocking_gaps": blocking}

    def answer_question(
        self,
        *,
        project_key: str,
        question_key: str,
        answer_text: str,
        actor_id: str,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "answer_question")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is None:
                raise ValueError("No analysis version exists.")
            existing_list = repo.list_missing_info_questions(project_id=project["id"])
            q_row = next((q for q in existing_list if q["question_key"] == question_key), None)
            if q_row is None:
                raise KeyError(f"Question '{question_key}' not found.")
            if int(q_row["analysis_version_id"]) != int(latest_an["id"]):
                raise ValueError(
                    f"Question '{question_key}' belongs to an older analysis version; "
                    "refresh questions for the current analysis version before answering."
                )

            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            updated_snap = self._question_service.apply_expert_answer(
                snapshot,
                question_key=question_key,
                element_id=q_row["element_id"],
                answer_text=answer_text,
                expert_id=actor_id,
            )
            new_an_row = repo.save_analysis_version(
                project_id=project["id"],
                version_number=updated_snap.version_number,
                status="approved" if updated_snap.approved_by else "in_review",
                knowledge_snapshot=updated_snap.model_dump(mode="json"),
                approved_by=updated_snap.approved_by,
            )
            saved_q = repo.save_missing_info_question(
                project_id=project["id"],
                analysis_version_id=new_an_row["id"],
                question_key=question_key,
                priority=q_row["priority"],
                element_id=q_row["element_id"],
                question_text=q_row["question_text"],
                alternatives=list(q_row["alternatives"] or []),
                status="answered",
                answer_text=answer_text.strip(),
                answered_by=actor_id,
                version_number=int(q_row["version_number"]) + 1,
            )
            repo.record_expert_statement(
                project_id=project["id"],
                statement_key=f"qa:{question_key}:v{saved_q['version_number']}",
                expert_id=actor_id,
                statement_text=f"Q&A [{question_key}]: {answer_text.strip()}",
                related_element_id=q_row["element_id"],
            )
            propagate_change(
                repo,
                project_id=project["id"],
                old=snapshot,
                new=updated_snap,
                trigger="answer_question",
            )
            conn.commit()
        return {"question": saved_q, "analysis_version": updated_snap.version_number}

    def dismiss_question(
        self,
        *,
        project_key: str,
        question_key: str,
        reason: str,
        actor_id: str,
    ) -> dict[str, Any]:
        """Close a question as out of scope. This records a decision, not a technical fact."""
        if len(reason.strip()) < 5:
            raise ValueError("A reason is required to dismiss a question.")
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "dismiss_question")
            row = next(
                (
                    q
                    for q in repo.list_missing_info_questions(project_id=project["id"])
                    if q["question_key"] == question_key
                ),
                None,
            )
            if row is None:
                raise KeyError(f"Question '{question_key}' not found.")
            if row["status"] != "open":
                raise ValueError(f"Question '{question_key}' is already {row['status']}.")
            saved = repo.save_missing_info_question(
                project_id=project["id"],
                analysis_version_id=row["analysis_version_id"],
                question_key=question_key,
                priority=row["priority"],
                element_id=row["element_id"],
                question_text=row["question_text"],
                alternatives=list(row["alternatives"] or []),
                status="dismissed",
                answer_text=reason.strip(),
                answered_by=actor_id,
                version_number=int(row["version_number"]) + 1,
            )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="dismiss_question",
                target_type="missing_info_question",
                target_id=question_key,
                details={"reason": reason.strip(), "priority": row["priority"]},
            )
            conn.commit()
        return saved

    def run_prior_art_analysis(
        self,
        *,
        project_key: str,
        reference_doc_label: str,
        reference_text: str,
        actor_id: str,
        fencing_guard=None,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "run_prior_art")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is None or latest_an["status"] != "approved":
                raise ValueError(
                    "Approved technical analysis is required before prior-art comparison."
                )
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            # Persist pasted prior-art reference as a real SHA-256-verified project source
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", reference_doc_label).strip("_") or "ref"
            pa_file_name = f"prior_art_{safe_slug}.txt"
            pa_bytes = reference_text.encode("utf-8")
            next_pa_ver = repo.next_source_version(
                project_id=project["id"], file_name=pa_file_name
            )
            pa_registered, _ = self._source_registry.register_bytes(
                project_key=project_key,
                file_name=pa_file_name,
                content=pa_bytes,
                source_type=SourceType.DOCUMENT,
                title=reference_doc_label,
                version_override=next_pa_ver,
            )
            pa_src_row = repo.register_source(
                project_id=project["id"],
                source_key=pa_registered.source_id,
                source_type="prior_art",
                file_name=pa_registered.file_name,
                media_type=pa_registered.media_type,
                size_bytes=pa_registered.size_bytes,
                sha256=pa_registered.sha256,
                version=pa_registered.version,
                storage_ref=pa_registered.storage_ref,
                parse_status="parsed",
                source_role=DocumentRole.PRIOR_ART_REFERENCE.value,
                data_classification=project["data_classification"],
            )
            pa_parsed = self._parser.parse(pa_registered)
            spans = pa_parsed.spans
            if not spans:
                raise ValueError("Prior-art text contains no extractable spans.")
            report, _env = self._prior_art_agent.analyze(
                snapshot=snapshot,
                reference_doc_label=reference_doc_label,
                prior_art_spans=tuple(spans),
                actor_id=actor_id,
                classification=DataClassification(project["data_classification"]),
            )
            assert report is not None  # spans were checked above
            saved = repo.save_prior_art_analysis(
                project_id=project["id"],
                analysis_version_id=latest_an["id"],
                source_id=pa_src_row["id"],
                reference_doc_label=report.reference_doc_label,
                extracted_prior_elements=[
                    e.model_dump(mode="json") for e in report.prior_elements
                ],
                comparison_matrix=[
                    r.model_dump(mode="json") for r in report.comparison_matrix
                ],
                distinguishing_candidates=[
                    c.model_dump(mode="json") for c in report.distinguishing_candidates
                ],
                status=report.status,
                approved_by=None,
                version_number=report.version_number,
            )
            conn.commit()
        return saved

    def run_prior_art_analysis_for_source(
        self,
        *,
        project_key: str,
        source_key: str,
        actor_id: str,
    ) -> dict[str, Any]:
        """Run prior-art comparison directly against an already-registered PRIOR_ART_REFERENCE."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "run_prior_art")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is None:
                raise ValueError("Run technical extraction before prior-art analysis.")
            sources = repo.list_sources(project_id=project["id"])
            src_row = next((s for s in sources if s["source_key"] == source_key), None)
            if src_row is None:
                raise KeyError(f"Prior-art source '{source_key}' not found.")
            parsed_docs = repo.list_parsed_documents(project_id=project["id"])
            pa_doc = next(
                (d for d in reversed(parsed_docs) if int(d["source_id"]) == int(src_row["id"])),
                None,
            )
            spans = tuple(
                SourceSpan.model_validate(sp, strict=False)
                for sp in ((pa_doc.get("spans") or []) if pa_doc else [])
            )
            if not spans:
                raise ValueError(
                    f"Prior-art source '{source_key}' contains no extractable text spans."
                )
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            report, _env = self._prior_art_agent.analyze(
                snapshot=snapshot,
                reference_doc_label=str(src_row["file_name"]),
                prior_art_spans=tuple(spans),
                actor_id=actor_id,
                classification=DataClassification(project["data_classification"]),
            )
            assert report is not None  # spans were checked above
            saved = repo.save_prior_art_analysis(
                project_id=project["id"],
                analysis_version_id=latest_an["id"],
                source_id=src_row["id"],
                reference_doc_label=report.reference_doc_label,
                extracted_prior_elements=[
                    e.model_dump(mode="json") for e in report.prior_elements
                ],
                comparison_matrix=[
                    r.model_dump(mode="json") for r in report.comparison_matrix
                ],
                distinguishing_candidates=[
                    c.model_dump(mode="json") for c in report.distinguishing_candidates
                ],
                status=report.status,
                approved_by=None,
                version_number=report.version_number,
            )
            conn.commit()
        return saved

    def list_agent_artifacts(
        self,
        *,
        project_key: str,
        actor_id: str,
        artifact_type: str | None = None,
    ) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_artifacts")
            artifacts = repo.list_agent_artifacts(
                project_id=project["id"], artifact_type=artifact_type
            )
        if artifact_type is None:
            return [a for a in artifacts if a["artifact_type"] != run_trace.ARTIFACT_TYPE]
        return artifacts

    def save_run_trace(self, *, project_key: str, payload: dict[str, Any]) -> None:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = repo.get_project_by_key(project_key)
            if project is None:
                return
            repo.save_agent_artifact(
                project_id=project["id"],
                artifact_type=run_trace.ARTIFACT_TYPE,
                artifact_key=payload["run_id"],
                agent_id="run_recorder",
                payload=payload,
            )
            conn.commit()

    def list_run_traces(
        self, *, project_key: str, actor_id: str, limit: int
    ) -> list[dict[str, Any]]:
        """Newest first."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_runs")
            return repo.list_recent_artifact_payloads(
                project_id=project["id"], artifact_type=run_trace.ARTIFACT_TYPE, limit=limit
            )

    def promote_to_corporate_memory(
        self,
        *,
        project_key: str,
        payload: CorporatePromotionRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        """Controlled, versioned, idempotent promotion of approved project terminology."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "promote_corporate")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if latest_an is None or latest_an["status"] != "approved":
                raise ValueError(
                    "Only terminology from an approved technical analysis can be promoted."
                )
            # Require latest effective approved terminology decision for this element
            terms = [
                t
                for t in repo.list_terminology_decisions(project_id=project["id"])
                if int(t["analysis_version_id"]) == int(latest_an["id"])
                and str(t["element_id"]) == payload.element_id
            ]
            if not terms:
                raise ValueError(
                    f"No terminology decision found for element '{payload.element_id}'."
                )
            latest_term = max(terms, key=lambda t: int(t["version_number"]))
            if latest_term["status"] != "approved" or not latest_term["approved_by"]:
                raise ValueError(
                    f"Element '{payload.element_id}' terminology is not currently approved; "
                    "cannot promote to corporate memory."
                )
            if (
                payload.canonical_term.strip().lower()
                != str(latest_term["canonical_term"]).strip().lower()
            ):
                raise ValueError(
                    "Promoted canonical_term must match the expert-approved terminology decision."
                )
            revised = payload.definition_text.strip() != str(
                latest_term["definition_text"]
            ).strip()
            if (
                project["data_classification"] == DataClassification.RESTRICTED.value
                and payload.data_classification == DataClassification.PUBLIC
            ):
                raise SecurityPolicyError(
                    "Cannot silently downgrade RESTRICTED project terminology to PUBLIC "
                    "during corporate memory promotion."
                )
            if revised and not payload.definition_revision_reason:
                raise ValueError(
                    "The corporate definition differs from the approved project definition; "
                    "state definition_revision_reason to approve the changed wording."
                )
            promo_key = (
                f"{project_key}:{payload.element_id}:{payload.canonical_term.strip().lower()}"
            )
            saved, created = repo.create_corporate_memory_promotion(
                promotion_key=promo_key,
                project_id=project["id"],
                analysis_version_id=int(latest_an["id"]),
                source_element_id=payload.element_id,
                canonical_term=payload.canonical_term,
                definition_text=payload.definition_text,
                aliases=payload.aliases,
                data_classification=payload.data_classification.value,
                promoted_by=actor_id,
                notes=payload.notes,
            )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="promote_to_corporate_memory",
                target_type="corporate_memory_promotion",
                target_id=str(saved["id"]),
                details={
                    "promotion_key": promo_key,
                    "created": created,
                    "version_number": saved["version_number"],
                    "definition_revised": revised,
                    "revision_reason": payload.definition_revision_reason,
                },
            )
            conn.commit()
        self._retrieval.invalidate()
        return {"promotion": saved, "created": created}

    def reject_corporate_promotion(
        self,
        *,
        project_key: str,
        promotion_id: int,
        actor_id: str,
        notes: str = "",
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "reject_promotion")
            owned = {
                int(p["id"])
                for p in repo.list_corporate_memory_promotions(project_id=project["id"])
            }
            if promotion_id not in owned:
                raise KeyError(f"Corporate promotion '{promotion_id}' not found.")
            updated = repo.reject_corporate_memory_promotion(
                promotion_id=promotion_id, notes=notes
            )
            assert updated is not None
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="reject_corporate_memory_promotion",
                target_type="corporate_memory_promotion",
                target_id=str(promotion_id),
                details={"notes": notes},
            )
            conn.commit()
        self._retrieval.invalidate()
        return updated

    def list_corporate_promotions(
        self, *, project_key: str, actor_id: str
    ) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_promotions")
            return repo.list_corporate_memory_promotions(project_id=project["id"])

    def list_prior_art_analyses(self, *, project_key: str, actor_id: str) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_prior_art")
            return repo.list_prior_art_analyses(project_id=project["id"])

    def approve_prior_art_analysis(
        self,
        *,
        project_key: str,
        prior_art_id: int,
        actor_id: str,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "approve_prior_art")
            row = repo.get_prior_art_by_id(project_id=project["id"], prior_art_id=prior_art_id)
            if row is None:
                raise KeyError(f"Prior-art analysis '{prior_art_id}' not found.")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            if row["status"] == "stale" or (
                latest_an is not None and row["analysis_version_id"] != latest_an["id"]
            ):
                raise ValueError(
                    "Cannot approve a stale or outdated prior-art analysis; "
                    "rerun comparison against the current analysis version."
                )
            an_row = repo.get_analysis_version_by_id(
                project_id=project["id"],
                analysis_version_id=row["analysis_version_id"],
            )
            assert an_row is not None
            report = PriorArtComparisonReport.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": an_row["version_number"],
                    "reference_doc_label": row["reference_doc_label"],
                    "prior_elements": row["extracted_prior_elements"],
                    "comparison_matrix": row["comparison_matrix"],
                    "distinguishing_candidates": row["distinguishing_candidates"],
                    "status": row["status"],
                    "approved_by": row["approved_by"],
                    "version_number": row["version_number"],
                },
                strict=False,
            )
            approved = report.approve(expert_id=actor_id)
            saved = repo.save_prior_art_analysis(
                project_id=project["id"],
                analysis_version_id=row["analysis_version_id"],
                source_id=row["source_id"],
                reference_doc_label=approved.reference_doc_label,
                extracted_prior_elements=[
                    e.model_dump(mode="json") for e in approved.prior_elements
                ],
                comparison_matrix=[
                    r.model_dump(mode="json") for r in approved.comparison_matrix
                ],
                distinguishing_candidates=[
                    c.model_dump(mode="json") for c in approved.distinguishing_candidates
                ],
                status="approved",
                approved_by=actor_id,
                version_number=approved.version_number,
            )
            conn.commit()
        return saved

    def _specification_context(
        self,
        repo: PostgresProjectRepository,
        project: dict[str, Any],
        analysis_row: dict[str, Any],
    ) -> tuple[tuple[VisualDrawingAnalysis, ...], tuple[PriorArtComparisonReport, ...]]:
        """Figures of the invention and current prior-art comparisons for one analysis."""
        invention_ids = {
            int(x["id"]) for x in latest_sources(repo.list_sources(project_id=project["id"]))
        }
        visuals = tuple(
            VisualDrawingAnalysis.model_validate(
                {
                    "source_id": str(v["source_id"]),
                    "source_sha256": v.get("source_sha256") or "",
                    "source_version": int(v.get("source_version") or 1),
                    "figure_number": v["figure_number"],
                    "observations": v["observations"] or [],
                    "relations": v["visual_relations"] or [],
                    "cross_modal_findings": v["cross_modal_findings"] or [],
                },
                strict=False,
            )
            for v in repo.list_visual_analyses(project_id=project["id"])
            if v.get("source_sha256") and int(v["source_id"]) in invention_ids
        )
        comparisons = tuple(
            PriorArtComparisonReport.model_validate(
                {
                    "project_key": project["project_key"],
                    "analysis_version": analysis_row["version_number"],
                    "reference_doc_label": p["reference_doc_label"],
                    "prior_elements": p["extracted_prior_elements"],
                    "comparison_matrix": p["comparison_matrix"],
                    "distinguishing_candidates": p["distinguishing_candidates"],
                    "status": p["status"],
                    "approved_by": p["approved_by"],
                    "version_number": p["version_number"],
                },
                strict=False,
            )
            for p in repo.list_prior_art_analyses(project_id=project["id"])
            if p["analysis_version_id"] == analysis_row["id"] and p["status"] != "stale"
        )
        return visuals, comparisons

    def _document_texts(
        self, repo: PostgresProjectRepository, project: dict[str, Any]
    ) -> tuple[tuple[SourceSpan, ...], tuple[SourceSpan, ...]]:
        """The whole documents: what describes the invention, and the known solutions."""
        sources = repo.list_sources(project_id=project["id"])
        parsed = repo.list_parsed_documents(project_id=project["id"])
        invention = self._invention_spans(sources, parsed)
        return invention, self._prior_art_spans(sources, parsed, invention)

    def _source_text(self, repo: PostgresProjectRepository, project: dict[str, Any]) -> str:
        return "\n".join(s.text for part in self._document_texts(repo, project) for s in part)

    def _drawings(
        self, repo: PostgresProjectRepository, project: dict[str, Any]
    ) -> tuple[FigureInput, ...]:
        """The drawings in the order that gives them their figure numbers."""
        sources = latest_sources(repo.list_sources(project_id=project["id"]))
        return load_figures(repo.list_visual_analyses(project_id=project["id"]), sources)

    def _strategy_inputs(
        self, repo: PostgresProjectRepository, project: dict[str, Any]
    ) -> tuple[
        TechnicalKnowledgeSnapshot | None,
        dict[str, Any] | None,
        tuple[PriorArtComparisonReport, ...],
    ]:
        """Same reviewed inputs for the graph node and the direct API."""
        latest = repo.get_latest_analysis_version(project_id=project["id"])
        if latest is None or latest["status"] != "approved":
            return None, None, ()
        snapshot = TechnicalKnowledgeSnapshot.model_validate(
            latest["knowledge_snapshot"], strict=False
        )
        report = self._current_report(
            repo, project["id"], repo.list_sources(project_id=project["id"])
        )
        _visuals, comparisons = self._specification_context(repo, project, latest)
        return snapshot, report, tuple(c for c in comparisons if c.status == "approved")

    def _strategy_warnings(
        self, repo: PostgresProjectRepository, project_id: int
    ) -> list[str]:
        """Open points the expert must know before approving a protection scope."""
        report = self._current_report(repo, project_id, repo.list_sources(project_id=project_id))
        if report is None:
            return [
                "Güncel Araştırma Raporu yok; koruma kapsamı uzman araştırmasına "
                "dayandırılmadan öneriliyor."
            ]
        warnings = [f"Raporda açık nokta: {u}" for u in report["uncertainties"]]
        if not (
            report["independent_claim_features"]
            or report["protected_features"]
            or report["distinguishing_features"]
        ):
            warnings.append(
                "Araştırma Raporunda savunulacak özellik bulunamadı; raporu veya rolünü "
                "kontrol edin."
            )
        return warnings

    def get_strategy_alternatives(
        self, *, project_key: str, actor_id: str
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "strategy_alternatives")
            snapshot, report, comparisons = self._strategy_inputs(repo, project)
            if snapshot is None:
                return {"alternatives": [], "warnings": [], "notes": [], "planned": False}
            warnings = self._strategy_warnings(repo, project["id"])
            latest = repo.get_latest_analysis_version(project_id=project["id"])
            assert latest is not None
            saved = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="strategy_alternatives"
            )
            current = self._strategy_agent.current_fingerprint(
                snapshot, **self._planning_context(repo, project, latest, report)
            )
        payload = (saved or {}).get("payload") or {}
        if current and payload.get("plan_fingerprint") == current:
            return {
                "alternatives": payload["alternatives"],
                "warnings": warnings,
                "notes": payload.get("notes", []),
                "planned": True,
            }
        if self._strategy_agent.plans_with_model:
            warnings = [
                *warnings,
                *(payload.get("notes") or []),
                "Bu bilgilere göre yazılmış bir istem planı yok. “İstem planını yaz” ile "
                "hazırlayabilirsiniz; aşağıdakiler sabit kurallarla kurulan basit seçeneklerdir.",
            ]
        alternatives, _env = self._strategy_agent.propose_alternatives(
            snapshot=snapshot,
            prior_art_reports=comparisons,
            research_report_conclusions=report,
            actor_id=actor_id,
            classification=DataClassification(project["data_classification"]),
        )
        return {
            "alternatives": [a.model_dump(mode="json") for a in alternatives],
            "warnings": list(dict.fromkeys(warnings)),
            "notes": [],
            "planned": False,
            "can_plan": self._strategy_agent.plans_with_model,
        }

    def _planning_context(
        self,
        repo: PostgresProjectRepository,
        project: dict[str, Any],
        analysis: dict[str, Any],
        report: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Approved terms, documents and report: all that a claim plan is made from."""
        return {
            "terms": approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=int(analysis["id"]),
            ),
            "documents": self._invention_spans(
                repo.list_sources(project_id=project["id"]),
                repo.list_parsed_documents(project_id=project["id"]),
            ),
            "research_report_conclusions": report,
        }

    def plan_claims(
        self,
        *,
        project_key: str,
        actor_id: str,
        feedback: str = "",
        renew: bool = True,
    ) -> dict[str, Any]:
        """Write the claim plan, or keep the saved one while nothing it rests on has changed."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "plan_claims")
            snapshot, report, comparisons = self._strategy_inputs(repo, project)
            if snapshot is None:
                raise ValueError("Approved technical analysis is required before a claim plan.")
            latest = repo.get_latest_analysis_version(project_id=project["id"])
            assert latest is not None
            context = self._planning_context(repo, project, latest, report)
            saved = repo.get_latest_agent_artifact(
                project_id=project["id"], artifact_type="strategy_alternatives"
            )
        payload = (saved or {}).get("payload") or {}
        current = self._strategy_agent.current_fingerprint(snapshot, **context)
        is_current = bool(current) and payload.get("plan_fingerprint") == current
        if is_current and not renew:
            return {**payload, "reused": True}
        previous = None
        if is_current and feedback.strip():
            previous = ProtectionStrategyAlternative.model_validate(
                payload["alternatives"][0], strict=False
            )
        proposal, env = self._strategy_agent.propose(
            snapshot=snapshot,
            **context,
            prior_art_reports=comparisons,
            feedback=feedback,
            previous=previous,
            actor_id=actor_id,
            classification=DataClassification(project["data_classification"]),
        )
        if is_current and not proposal.plan_fingerprint:
            # A failed attempt must not take the good plan away.
            raise ValueError(
                (proposal.notes or ("İstem planı yazılamadı.",))[0] + " Önceki plan duruyor."
            )
        payload = {
            "alternatives": [a.model_dump(mode="json") for a in proposal.alternatives],
            "count": len(proposal.alternatives),
            "notes": list(proposal.notes),
            "plan_fingerprint": proposal.plan_fingerprint,
        }
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            repo.save_agent_artifact(
                project_id=project["id"],
                analysis_version_id=int(latest["id"]),
                artifact_type="strategy_alternatives",
                artifact_key="active",
                agent_id=self._strategy_agent.AGENT_ID,
                config_fingerprint=env.configuration_fingerprint,
                payload=payload,
            )
            conn.commit()
        return {**payload, "reused": False}

    def _claim_context(
        self, repo: PostgresProjectRepository, project: dict[str, Any]
    ) -> tuple[ClaimDraft, TechnicalKnowledgeSnapshot, ProtectionStrategy, dict[str, str]]:
        """Load the newest claim draft with the exact inputs it is bound to."""
        row = repo.get_latest_claim_draft(project_id=project["id"])
        if row is None:
            raise ValueError("No claim draft exists.")
        analysis = repo.get_analysis_version_by_id(
            project_id=project["id"], analysis_version_id=row["analysis_version_id"]
        )
        strategy_row = repo.get_strategy_by_id(
            project_id=project["id"], strategy_version_id=row["strategy_version_id"]
        )
        assert analysis is not None and strategy_row is not None
        snapshot = TechnicalKnowledgeSnapshot.model_validate(
            analysis["knowledge_snapshot"], strict=False
        )
        draft = self._draft_from_row(
            project["project_key"], snapshot, int(strategy_row["version_number"]), row
        )
        assert draft is not None
        strategy = ProtectionStrategy.model_validate(
            {
                "project_key": project["project_key"],
                "analysis_version": snapshot.version_number,
                "version_number": strategy_row["version_number"],
                "targets": strategy_row["targets"],
                "status": strategy_row["status"],
                "approved_by": strategy_row["approved_by"],
            },
            strict=False,
        )
        terms = approved_term_map(
            repo.list_terminology_decisions(project_id=project["id"]),
            analysis_version_id=int(analysis["id"]),
        )
        return draft, snapshot, strategy, terms

    def list_claim_expressions(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        """Up to four validated, sourced wording options for every claim module."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "claim_expressions")
            if repo.get_latest_claim_draft(project_id=project["id"]) is None:
                return {"draft_version": None, "modules": []}
            draft, snapshot, strategy, terms = self._claim_context(repo, project)
            runs = repo.list_retrieval_runs(project_id=project["id"])
        sources = term_sources_from_runs(runs, terms)
        modules: list[dict[str, Any]] = []
        for claim in draft.claims:
            for module in claim.modules:
                valid = []
                for option in build_expression_options(
                    module, snapshot=snapshot, terms=terms, term_sources=sources
                ):
                    candidate = replace_module_text(
                        draft,
                        claim_id=claim.claim_id,
                        module_id=module.module_id,
                        new_text=option.text,
                        title=snapshot.title,
                    )
                    report = self._validator.validate(
                        draft=candidate,
                        snapshot=snapshot,
                        strategy=strategy,
                        approved_terms=terms,
                    )
                    if not any(
                        issue.severity == "error" and issue.claim_id == claim.claim_id
                        for issue in report.issues
                    ):
                        valid.append(
                            {
                                **option.model_dump(mode="json"),
                                "has_uncorporate_terms": option.has_uncorporate_terms,
                            }
                        )
                modules.append(
                    {
                        "claim_id": claim.claim_id,
                        "claim_number": claim.claim_number,
                        "module_id": module.module_id,
                        "current_text": module.text,
                        "options": valid,
                    }
                )
        return {"draft_version": draft.version_number, "modules": modules}

    def select_claim_expression(
        self,
        *,
        project_key: str,
        payload: SelectExpressionRequest,
        actor_id: str,
    ) -> dict[str, Any]:
        """Apply the expert's choice and record whether the suggestion was used unchanged."""
        listing = self.list_claim_expressions(project_key=project_key, actor_id=actor_id)
        module, option = next(
            (
                (m, o)
                for m in listing["modules"]
                for o in m["options"]
                if o["option_id"] == payload.option_id
            ),
            (None, None),
        )
        if module is None or option is None:
            raise KeyError(f"Expression option '{payload.option_id}' not found.")
        text = (payload.edited_text or option["text"]).strip()
        result: dict[str, Any] = {"draft": None, "unchanged": True}
        if text != module["current_text"]:
            result = self.edit_claim_module(
                project_key=project_key,
                claim_id=module["claim_id"],
                payload=ClaimModuleEditRequest(module_id=module["module_id"], new_text=text),
                actor_id=actor_id,
            )
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "select_expression")
            repo.save_agent_artifact(
                project_id=project["id"],
                artifact_type="expert_selection",
                artifact_key=f"expression:{module['module_id']}:v{listing['draft_version']}",
                agent_id="expert",
                approval_status="selected",
                approved_by=actor_id,
                payload={
                    "kind": "claim_expression",
                    "module_id": module["module_id"],
                    "option_id": payload.option_id,
                    "origin": option["origin"],
                    "suggestion_shown": True,
                    "accepted_as_is": text == option["text"].strip(),
                },
            )
            conn.commit()
        return result

    def get_quality_metrics(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        """Acceptance and term consistency measured on this project's own decisions."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "quality_metrics")
            selections = [
                a["payload"]
                for a in repo.list_agent_artifacts(
                    project_id=project["id"], artifact_type="expert_selection"
                )
            ]
            has_draft = repo.get_latest_claim_draft(project_id=project["id"]) is not None
            context = self._claim_context(repo, project) if has_draft else None
        out: dict[str, Any] = {
            "acceptance_rate": acceptance_rate(selections).to_dict(),
            "acceptance_rate_by_kind": {
                kind: acceptance_rate(s for s in selections if s.get("kind") == kind).to_dict()
                for kind in ("terminology", "claim_expression")
            },
            "term_consistency": None,
            "term_violations": [],
            "part_function_accuracy": None,
            "notes": [
                "Parça-işlev doğruluğu uzman etiketli örnek gerektirir; sistem çıktısından "
                "hesaplanmaz."
            ],
        }
        if context is not None:
            draft, snapshot, _strategy, terms = context
            ratio, violations = term_consistency(
                (c.assembled_text for c in draft.claims),
                approved_terms=terms,
                competing_names={
                    e.element_id: (e.canonical_name, *e.aliases) for e in snapshot.elements
                },
            )
            out["term_consistency"] = ratio.to_dict()
            out["term_violations"] = list(violations)
        return out

    def generate_specification(
        self,
        *,
        project_key: str,
        jurisdiction: str = "TR-SMK",
        actor_id: str,
        fencing_guard=None,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "generate_specification")
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            if latest_an is None or latest_an["status"] != "approved":
                raise ValueError("Approved technical analysis is required.")
            if latest_draft is None or latest_draft["status"] == "stale":
                raise ValueError("Current claim draft is required before specification generation.")
            bound_strat = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=latest_draft["strategy_version_id"],
            )
            assert bound_strat is not None
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            claim_draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": latest_an["version_number"],
                    "strategy_version": bound_strat["version_number"],
                    "version_number": latest_draft["version_number"],
                    "claims": latest_draft["claims"],
                    "status": latest_draft["status"],
                    "approved_by": latest_draft["approved_by"],
                },
                strict=False,
            )
            approved_terms = approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=int(latest_an["id"]),
            )

            vis_objs, pa_objs = self._specification_context(
                repo, project, latest_an
            )
            prev_spec = repo.get_latest_specification(project_id=project["id"])
            documents, prior_documents = self._document_texts(repo, project)
            drawings = self._drawings(repo, project) if self._spec_agent.sees_figures else ()

        # Generation may call a language model, so it runs outside any database transaction
        spec, _spec_env = self._spec_agent.draft(
            snapshot=snapshot,
            claim_draft=claim_draft,
            terminology_map=approved_terms,
            visual_analyses=vis_objs,
            prior_art_reports=pa_objs,
            jurisdiction=jurisdiction,  # type: ignore[arg-type]
            documents=documents,
            prior_documents=prior_documents,
            figures=drawings,
            actor_id=actor_id,
            classification=DataClassification(project["data_classification"]),
        )
        preserved: tuple[str, ...] = ()
        if prev_spec is not None and prev_spec["jurisdiction"] == jurisdiction:
            sections, preserved = preserve_section_edits(
                spec.sections,
                tuple(
                    SpecificationSection.model_validate(sec, strict=False)
                    for sec in prev_spec["sections"]
                ),
            )
            spec = spec.model_copy(update={"sections": sections})
        next_ver = (prev_spec["version_number"] if prev_spec else 0) + 1
        spec = PatentSpecificationDraft.model_validate(
            {**spec.model_dump(mode="python"), "version_number": next_ver}
        )
        validation = self._spec_validator.validate(
            spec=spec,
            claim_draft=claim_draft,
            snapshot=snapshot,
            approved_terms=approved_terms,
            prior_art_reports=pa_objs,
            visual_analyses=vis_objs,
            source_text="\n".join(x.text for x in (*documents, *prior_documents)),
        )

        with connect_database(self._settings, autocommit=False) as conn:
            if fencing_guard is not None:
                fencing_guard(conn)
            repo = PostgresProjectRepository(conn)
            current_draft = repo.get_latest_claim_draft(project_id=project["id"])
            if current_draft is None or int(current_draft["id"]) != int(latest_draft["id"]):
                raise ValueError(
                    "Claim draft changed while the specification was generated; try again."
                )
            saved = repo.save_specification(
                project_id=project["id"],
                analysis_version_id=latest_an["id"],
                claim_draft_id=latest_draft["id"],
                jurisdiction=spec.jurisdiction,
                rule_version=spec.rule_version,
                version_number=spec.version_number,
                sections=[s.model_dump(mode="json") for s in spec.sections],
                validation_summary=validation.model_dump(mode="json"),
                status="in_review",
                approved_by=None,
            )
            sync_section_nodes(repo, project_id=project["id"], sections=spec.sections)
            conn.commit()
        return {
            "specification": saved,
            "validation": validation.model_dump(mode="json"),
            "preserved_sections": list(preserved),
        }

    def get_specification(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "read_specification")
            latest = repo.get_latest_specification(project_id=project["id"])
        return {"specification": latest}

    def edit_specification_section(
        self,
        *,
        project_key: str,
        section_key: str,
        content: str,
        actor_id: str,
    ) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "edit_specification")
            latest = repo.get_latest_specification(project_id=project["id"])
            if latest is None:
                raise ValueError("No specification exists to edit.")
            an_row = repo.get_analysis_version_by_id(
                project_id=project["id"],
                analysis_version_id=latest["analysis_version_id"],
            )
            draft_row = repo.get_latest_claim_draft(project_id=project["id"])
            assert an_row is not None and draft_row is not None
            if latest["status"] == "stale" or int(latest["claim_draft_id"]) != int(
                draft_row["id"]
            ):
                raise ValueError(
                    "The specification belongs to an older claim draft; regenerate it first. "
                    "Edited sections whose inputs did not change are kept."
                )
            strat_row = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=draft_row["strategy_version_id"],
            )
            assert strat_row is not None

            updated_secs: list[SpecificationSection] = []
            found = False
            for raw_sec in latest["sections"]:
                sec = SpecificationSection.model_validate(raw_sec, strict=False)
                if sec.section_key == section_key:
                    found = True
                    updated_secs.append(
                        SpecificationSection.model_validate(
                            {**sec.model_dump(mode="python"), "content": content, "stale": False}
                        )
                    )
                else:
                    updated_secs.append(sec)
            if not found:
                raise KeyError(f"Section '{section_key}' not found.")

            new_spec = PatentSpecificationDraft(
                project_key=project_key,
                analysis_version=an_row["version_number"],
                claim_draft_version=draft_row["version_number"],
                jurisdiction=latest["jurisdiction"],
                rule_version=latest["rule_version"],
                version_number=latest["version_number"] + 1,
                sections=tuple(updated_secs),
                status="in_review",
                approved_by=None,
            )
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                an_row["knowledge_snapshot"], strict=False
            )
            claim_draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": an_row["version_number"],
                    "strategy_version": strat_row["version_number"],
                    "version_number": draft_row["version_number"],
                    "claims": draft_row["claims"],
                    "status": draft_row["status"],
                    "approved_by": draft_row["approved_by"],
                },
                strict=False,
            )
            visuals, comparisons = self._specification_context(repo, project, an_row)
            validation = self._spec_validator.validate(
                spec=new_spec,
                claim_draft=claim_draft,
                snapshot=snapshot,
                approved_terms=approved_term_map(
                    repo.list_terminology_decisions(project_id=project["id"]),
                    analysis_version_id=int(an_row["id"]),
                ),
                prior_art_reports=comparisons,
                visual_analyses=visuals,
                source_text=self._source_text(repo, project),
            )
            saved = repo.save_specification(
                project_id=project["id"],
                analysis_version_id=latest["analysis_version_id"],
                claim_draft_id=latest["claim_draft_id"],
                jurisdiction=new_spec.jurisdiction,
                rule_version=new_spec.rule_version,
                version_number=new_spec.version_number,
                sections=[s.model_dump(mode="json") for s in new_spec.sections],
                validation_summary=validation.model_dump(mode="json"),
                status="in_review",
                approved_by=None,
            )
            conn.commit()
        return {"specification": saved, "validation": validation.model_dump(mode="json")}

    def approve_specification(self, *, project_key: str, actor_id: str) -> dict[str, Any]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "approve_specification")
            latest = repo.get_latest_specification(project_id=project["id"])
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            if latest is None or latest_an is None or latest_draft is None:
                raise ValueError("No specification available to approve.")
            if latest["status"] == "stale":
                raise ValueError("Cannot approve a stale specification; regenerate first.")
            if latest["analysis_version_id"] != latest_an["id"]:
                raise ValueError("Specification targets an outdated analysis version.")
            if latest["claim_draft_id"] != latest_draft["id"]:
                raise ValueError("Specification targets an outdated claim draft.")

            strat_row = repo.get_strategy_by_id(
                project_id=project["id"],
                strategy_version_id=latest_draft["strategy_version_id"],
            )
            assert strat_row is not None
            snapshot = TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )
            claim_draft = ClaimDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": latest_an["version_number"],
                    "strategy_version": strat_row["version_number"],
                    "version_number": latest_draft["version_number"],
                    "claims": latest_draft["claims"],
                    "status": latest_draft["status"],
                    "approved_by": latest_draft["approved_by"],
                },
                strict=False,
            )
            spec = PatentSpecificationDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": latest_an["version_number"],
                    "claim_draft_version": latest_draft["version_number"],
                    "jurisdiction": latest["jurisdiction"],
                    "rule_version": latest["rule_version"],
                    "version_number": latest["version_number"],
                    "sections": latest["sections"],
                    "status": latest["status"],
                    "approved_by": latest["approved_by"],
                },
                strict=False,
            )
            approved_terms = approved_term_map(
                repo.list_terminology_decisions(project_id=project["id"]),
                analysis_version_id=int(latest_an["id"]),
            )
            vis_objs_app, pa_objs_app = self._specification_context(
                repo, project, latest_an
            )
            validation = self._spec_validator.validate(
                spec=spec,
                claim_draft=claim_draft,
                snapshot=snapshot,
                approved_terms=approved_terms,
                prior_art_reports=pa_objs_app,
                visual_analyses=vis_objs_app,
                source_text=self._source_text(repo, project),
                require_approved_claims=True,
            )
            if not validation.passed:
                raise ValueError(
                    "Specification failed validation: "
                    + "; ".join(
                        i.rule_id for i in validation.issues if i.severity == "error"
                    )
                )
            approved = spec.approve(expert_id=actor_id)
            saved = repo.save_specification(
                project_id=project["id"],
                analysis_version_id=latest_an["id"],
                claim_draft_id=latest_draft["id"],
                jurisdiction=approved.jurisdiction,
                rule_version=approved.rule_version,
                version_number=approved.version_number,
                sections=[s.model_dump(mode="json") for s in approved.sections],
                validation_summary=validation.model_dump(mode="json"),
                status="approved",
                approved_by=actor_id,
            )
            self._save_final_stage(
                repo,
                project=project,
                fallback_stage="final_expert_review",
                claims_approved=latest_draft["status"] == "approved",
                specification_approved=True,
            )
            repo.record_audit(
                project_id=project["id"],
                actor_id=actor_id,
                action="approve_specification",
                target_type="patent_specification",
                target_id=str(saved["version_number"]),
            )
            conn.commit()
        return saved

    def export_full_patent_docx(
        self,
        *,
        project_key: str,
        actor_id: str,
        allow_unapproved_preview: bool = False,
    ) -> Path:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "export_specification")
            latest = repo.get_latest_specification(project_id=project["id"])
            latest_an = repo.get_latest_analysis_version(project_id=project["id"])
            latest_draft = repo.get_latest_claim_draft(project_id=project["id"])
            if latest is None or latest_an is None or latest_draft is None:
                raise ValueError("No patent specification available to export.")
            if not allow_unapproved_preview:
                if latest["status"] == "stale":
                    raise ValueError("Stale specification cannot be exported as final DOCX.")
                if latest["analysis_version_id"] != latest_an["id"]:
                    raise ValueError("Specification targets an outdated analysis version.")
                if latest["claim_draft_id"] != latest_draft["id"]:
                    raise ValueError("Specification targets an outdated claim draft.")
                if latest_draft["status"] != "approved" or not latest_draft["approved_by"]:
                    raise ValueError(
                        "Cannot export final full-patent DOCX while bound claim draft "
                        "is unapproved."
                    )
            spec = PatentSpecificationDraft.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": latest_an["version_number"],
                    "claim_draft_version": latest_draft["version_number"],
                    "jurisdiction": latest["jurisdiction"],
                    "rule_version": latest["rule_version"],
                    "version_number": latest["version_number"],
                    "sections": latest["sections"],
                    "status": latest["status"],
                    "approved_by": latest["approved_by"],
                },
                strict=False,
            )
            if not allow_unapproved_preview:
                bound_strat = repo.get_strategy_by_id(
                    project_id=project["id"],
                    strategy_version_id=latest_draft["strategy_version_id"],
                )
                assert bound_strat is not None
                snap_exp = TechnicalKnowledgeSnapshot.model_validate(
                    latest_an["knowledge_snapshot"], strict=False
                )
                draft_exp = ClaimDraft.model_validate(
                    {
                        "project_key": project_key,
                        "analysis_version": latest_an["version_number"],
                        "strategy_version": bound_strat["version_number"],
                        "version_number": latest_draft["version_number"],
                        "claims": latest_draft["claims"],
                        "status": latest_draft["status"],
                        "approved_by": latest_draft["approved_by"],
                    },
                    strict=False,
                )
                terms_exp = approved_term_map(
                    repo.list_terminology_decisions(project_id=project["id"]),
                    analysis_version_id=int(latest_an["id"]),
                )
                vis_exp, pa_exp = self._specification_context(
                    repo, project, latest_an
                )
                val_exp = self._spec_validator.validate(
                    spec=spec,
                    claim_draft=draft_exp,
                    snapshot=snap_exp,
                    approved_terms=terms_exp,
                    prior_art_reports=pa_exp,
                    visual_analyses=vis_exp,
                    source_text=self._source_text(repo, project),
                    require_approved_claims=True,
                )
                if not val_exp.passed:
                    raise ValueError(
                        "Final specification export blocked by validation: "
                        + "; ".join(
                            i.rule_id for i in val_exp.issues if i.severity == "error"
                        )
                    )
            drawings = tuple(
                Drawing(
                    data=base64.b64decode(f.attachment.base64_data),
                    extension="png" if f.attachment.media_type == "image/png" else "jpg",
                )
                for f in self._drawings(repo, project)
            )
        out_dir = Path(tempfile.mkdtemp(prefix="patent_full_docx_"))
        out_path = out_dir / f"{project_key}_full_patent_v{spec.version_number}.docx"
        export_full_patent_docx(
            spec,
            out_path,
            drawings=drawings,
            allow_unapproved_preview=allow_unapproved_preview,
        )
        return out_path

    def list_recompute_events(self, *, project_key: str, actor_id: str) -> list[dict[str, Any]]:
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "list_recompute")
            return repo.list_recompute_events(project_id=project["id"])

    def get_workflow_topology(self) -> dict[str, Any]:
        """Return the real compiled 26-node LangGraph topology and generated Mermaid diagram."""
        graph = build_patent_drafting_graph()
        topo = get_compiled_graph_topology(graph)
        topo["mermaid"] = export_compiled_graph_mermaid(graph)
        return topo

    def advance_workflow_via_langgraph(
        self,
        *,
        project_key: str,
        actor_id: str,
        decision_id: str | None = None,
        options: AdvanceWorkflowRequest | None = None,
    ) -> dict[str, Any]:
        """Execute the real 26-node Multi-Agent LangGraph backed by PostgreSQL checkpoints."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "advance_workflow")
            project_id = int(project["id"])
            cp = repo.get_workflow_checkpoint(project_id=project_id)
            sources = repo.list_sources(project_id=project_id)
            parsed_docs = repo.list_parsed_documents(project_id=project_id)
            visuals = repo.list_visual_analyses(project_id=project_id)
        classification = DataClassification(project["data_classification"])
        options = options or AdvanceWorkflowRequest()

        latest_an: dict[str, Any] | None = None
        cur_an_id: int | None = None
        ret_runs: list[dict[str, Any]] = []
        prior_arts: list[dict[str, Any]] = []
        latest_strat: dict[str, Any] | None = None
        latest_draft: dict[str, Any] | None = None
        latest_spec: dict[str, Any] | None = None
        term_decisions: dict[str, dict[str, Any]] = {}
        approved_terms: dict[str, str] = {}
        stale_dep_keys: tuple[str, ...] = ()
        claim_stale_keys: tuple[str, ...] = ()

        def _reload() -> None:
            """Read every versioned artifact again; handlers never reason on an old copy."""
            nonlocal latest_an, cur_an_id, ret_runs, prior_arts, latest_strat, latest_draft
            nonlocal latest_spec, term_decisions, approved_terms, stale_dep_keys
            nonlocal claim_stale_keys
            with connect_database(self._settings, autocommit=False) as conn_l:
                repo_l = PostgresProjectRepository(conn_l)
                latest_an = repo_l.get_latest_analysis_version(project_id=project_id)
                ret_runs = repo_l.list_retrieval_runs(project_id=project_id)
                prior_arts = repo_l.list_prior_art_analyses(project_id=project_id)
                decisions = repo_l.list_terminology_decisions(project_id=project_id)
                latest_strat = repo_l.get_latest_strategy(project_id=project_id)
                latest_draft = repo_l.get_latest_claim_draft(project_id=project_id)
                latest_spec = repo_l.get_latest_specification(project_id=project_id)
                nodes = repo_l.list_dependency_nodes(project_id=project_id)
            cur_an_id = int(latest_an["id"]) if latest_an else None
            # A rejection that follows an approval replaces it.
            term_decisions = (
                effective_decisions(decisions, analysis_version_id=cur_an_id)
                if cur_an_id is not None
                else {}
            )
            approved_terms = (
                approved_term_map(decisions, analysis_version_id=cur_an_id)
                if cur_an_id is not None
                else {}
            )
            stale_dep_keys = tuple(n["node_key"] for n in nodes if n["stale"])
            claim_stale_keys = claim_blocking_stale_keys(nodes)

        def _strategy_ok() -> bool:
            return bool(
                latest_strat
                and cur_an_id is not None
                and int(latest_strat["analysis_version_id"]) == cur_an_id
                and latest_strat["status"] == "approved"
                and latest_strat["approved_by"]
                and "strategy:active" not in stale_dep_keys
            )

        def _draft_is_current() -> bool:
            return bool(
                latest_draft
                and latest_draft["status"] != "stale"
                and cur_an_id is not None
                and latest_strat is not None
                and int(latest_draft["analysis_version_id"]) == cur_an_id
                and int(latest_draft["strategy_version_id"]) == int(latest_strat["id"])
                and "claim_draft:active" not in stale_dep_keys
            )

        def _spec_is_current() -> bool:
            return bool(
                latest_spec
                and latest_spec["status"] != "stale"
                and cur_an_id is not None
                and latest_draft is not None
                and int(latest_spec["analysis_version_id"]) == cur_an_id
                and int(latest_spec["claim_draft_id"]) == int(latest_draft["id"])
            )

        def _gate_state() -> DraftingGraphState:
            """Expert gates come only from version-checked rows in PostgreSQL."""
            an_ok = bool(
                latest_an and latest_an["status"] == "approved" and latest_an["approved_by"]
            )
            # Every verified element needs an approved term, not just one of them.
            snap = _current_snapshot()
            required = verified_element_ids(snap) if an_ok and snap is not None else set()
            term_ok = bool(approved_terms) and required.issubset(approved_terms)
            strat_ok = _strategy_ok()
            claims_valid = bool(
                latest_draft and (latest_draft.get("validation_summary") or {}).get("passed")
            )
            draft_ok = bool(
                _draft_is_current()
                and latest_draft
                and latest_draft["status"] == "approved"
                and latest_draft["approved_by"]
                and claims_valid
            )
            spec_ok = bool(
                _spec_is_current()
                and latest_spec
                and latest_spec["status"] == "approved"
                and latest_spec["approved_by"]
                and (latest_spec.get("validation_summary") or {}).get("passed")
            )
            return {
                "analysis_approved_by": latest_an["approved_by"] if an_ok and latest_an else None,
                "terminology_approved_by": (
                    str(term_decisions[min(approved_terms)]["approved_by"]) if term_ok else None
                ),
                "strategy_approved_by": (
                    latest_strat["approved_by"] if strat_ok and latest_strat else None
                ),
                "draft_approved_by": (
                    latest_draft["approved_by"] if draft_ok and latest_draft else None
                ),
                "specification_approved_by": (
                    latest_spec["approved_by"] if spec_ok and latest_spec else None
                ),
                "verified_approvals": {
                    "expert_technical_review": an_ok,
                    "terminology_review": term_ok,
                    "protection_strategy_review": strat_ok,
                    "final_expert_review": draft_ok and spec_ok,
                },
                "validation_passed": claims_valid,
            }

        def _refreshed(st: DraftingGraphState) -> DraftingGraphState:
            """After a handler wrote something: approvals of older versions stop counting."""
            _reload()
            return {**st, **_gate_state()}

        def _current_snapshot() -> TechnicalKnowledgeSnapshot | None:
            if not latest_an or not latest_an.get("knowledge_snapshot"):
                return None
            return TechnicalKnowledgeSnapshot.model_validate(
                latest_an["knowledge_snapshot"], strict=False
            )

        def _bound_strategy(snap: TechnicalKnowledgeSnapshot) -> ProtectionStrategy:
            assert latest_strat is not None
            return ProtectionStrategy.model_validate(
                {
                    "project_key": project_key,
                    "analysis_version": snap.version_number,
                    "version_number": latest_strat["version_number"],
                    "targets": latest_strat["targets"],
                    "status": latest_strat["status"],
                    "approved_by": latest_strat["approved_by"],
                },
                strict=False,
            )

        _reload()
        def _entry_stage(saved: str) -> str:
            """Resume at the earliest stage whose output is no longer current."""
            position = MULTI_AGENT_NODES.index(saved)
            gates = _gate_state()["verified_approvals"]
            for last_valid, is_current, restart in (
                (
                    "expert_technical_review",
                    gates["expert_technical_review"],
                    "expert_technical_review",
                ),
                ("terminology_review", gates["terminology_review"], "corporate_retrieval"),
                (
                    "protection_strategy_review",
                    gates["protection_strategy_review"],
                    "prior_art_analysis",
                ),
                ("claim_assembly", _draft_is_current(), "claim_generation"),
                ("specification_generation", _spec_is_current(), "specification_generation"),
            ):
                if position > MULTI_AGENT_NODES.index(last_valid) and not is_current:
                    return restart
            if saved == "completed" and not gates["final_expert_review"]:
                return "final_consistency_review"
            return saved

        cp_payload = dict(cp["state_payload"] or {}) if cp else {}
        init_state: DraftingGraphState = {
            "project_key": project_key,
            "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
            "current_stage": _entry_stage(
                migrate_legacy_checkpoint_stage(
                    cp["current_stage"] if cp else "source_registration"
                )
            ),
            "waiting_for_expert": bool(cp["waiting_for_expert"]) if cp else False,
            "waiting_for_input": False,
            "completed_stages": list(cp_payload.get("completed_stages") or []),
            "stage_statuses": dict(cp_payload.get("stage_statuses") or {}),
            "stage_notes": dict(cp_payload.get("stage_notes") or {}),
            "node_execution_modes": dict(cp_payload.get("node_execution_modes") or {}),
            # Loop limits protect one run; an expert may return to a stage any number of times.
            "step_count": 0,
            "max_steps": 80,
            "repair_attempts": 0,
            "max_repair_attempts": 3,
            "processed_decision_ids": list(cp_payload.get("processed_decision_ids") or []),
            "incoming_decision_id": decision_id,
            "require_specification_approval": True,
            "paraphrase_claims_requested": options.paraphrase_claims,
            "paraphrase_spec_requested": options.paraphrase_specification,
            **_gate_state(),
        }

        # Shared downstream artifact bus for this graph invocation (backed by PostgreSQL
        # workspace.agent_artifacts so suggestions/proposals survive restarts!)
        run_artifacts: dict[str, Any] = {}

        def _persist_artifact(
            *,
            artifact_type: str,
            artifact_key: str,
            agent_id: str,
            payload: dict[str, Any],
            execution_mode: str = "executed",
            input_fingerprint: str = "",
            config_fingerprint: str = "",
        ) -> None:
            with connect_database(self._settings, autocommit=False) as conn_art:
                PostgresProjectRepository(conn_art).save_agent_artifact(
                    project_id=project_id,
                    analysis_version_id=cur_an_id,
                    artifact_type=artifact_type,
                    artifact_key=artifact_key,
                    agent_id=agent_id,
                    execution_mode=execution_mode,
                    input_fingerprint=input_fingerprint,
                    config_fingerprint=config_fingerprint,
                    payload=payload,
                )
                conn_art.commit()

        def _mark(
            st: DraftingGraphState,
            stage: str,
            status: str,
            note: str,
            *,
            mode: str | None = None,
        ) -> DraftingGraphState:
            statuses = dict(st.get("stage_statuses", {}))
            notes = dict(st.get("stage_notes", {}))
            modes = dict(st.get("node_execution_modes", {}))
            statuses[stage] = status  # type: ignore[assignment]
            notes[stage] = note
            if mode is not None:
                modes[stage] = mode  # type: ignore[assignment]
            return {
                **st,
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
            }

        def _h_source_reg(st: DraftingGraphState) -> DraftingGraphState:
            if not sources:
                return _mark(
                    st,
                    "source_registration",
                    "waiting_for_input",
                    "No project sources registered.",
                    mode="waiting_for_input",
                )
            return _mark(
                st,
                "source_registration",
                "completed",
                f"{len(sources)} source(s) verified.",
                mode="reused",
            )

        def _h_parsing(st: DraftingGraphState) -> DraftingGraphState:
            if not parsed_docs:
                return _mark(
                    st,
                    "document_parsing",
                    "waiting_for_input",
                    "No parsed documents persisted.",
                    mode="waiting_for_input",
                )
            return _mark(
                st,
                "document_parsing",
                "completed",
                f"{len(parsed_docs)} parsed document record(s) verified.",
                mode="reused",
            )

        def _h_invention_analysis(st: DraftingGraphState) -> DraftingGraphState:
            if not parsed_docs:
                return _mark(
                    st,
                    "invention_analysis",
                    "waiting_for_input",
                    "No parsed documents available.",
                    mode="waiting_for_input",
                )
            all_spans = self._invention_spans(sources, parsed_docs)
            img_sources = [
                s
                for s in latest_sources(sources)
                if s["file_name"].lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            if not all_spans and img_sources:
                return _mark(
                    st,
                    "invention_analysis",
                    "not_applicable",
                    "Drawing-only invention input (no text spans); proceeding to visual analysis.",
                    mode="not_applicable",
                )
            if not all_spans:
                return _mark(
                    st,
                    "invention_analysis",
                    "waiting_for_input",
                    "No text spans or drawings available for invention analysis.",
                    mode="waiting_for_input",
                )
            art, env = self._invention_agent.analyze(
                project_key=project_key,
                title=project["title"],
                technical_field=project["technical_field"] or "genel",
                spans=all_spans,
                actor_id=actor_id,
                classification=classification,
            )
            run_artifacts["invention_analysis"] = art
            _persist_artifact(
                artifact_type="invention_analysis",
                artifact_key="active",
                agent_id=env.agent_id,
                execution_mode="executed" if env.status == "completed" else env.status,
                config_fingerprint=env.configuration_fingerprint,
                payload=art.model_dump(mode="json"),
            )
            return _mark(
                st,
                "invention_analysis",
                env.status,
                (
                    f"InventionAnalysisAgent ({env.agent_id}) grounded "
                    f"{len(art.statements)} statement(s) across {len(all_spans)} span(s)."
                ),
                mode="executed" if env.status == "completed" else env.status,
            )

        def _h_visual(st: DraftingGraphState) -> DraftingGraphState:
            nonlocal visuals
            # Newest version of each invention figure; prior-art figures never enter here.
            img_sources = [
                s
                for s in latest_sources(sources)
                if s["file_name"].lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            if not img_sources:
                return _mark(
                    st,
                    "visual_analysis",
                    "not_applicable",
                    "No standalone or extracted invention drawing present; skipped explicitly.",
                    mode="not_applicable",
                )
            figure_meta = _figure_metadata(parsed_docs)
            analyzed_keys = {str(v.get("source_id")) for v in visuals}
            ran_new = False
            for idx, img_src in enumerate(img_sources, start=1):
                if str(img_src["id"]) in analyzed_keys:
                    continue
                meta = figure_meta.get(int(img_src["id"]), {})
                try:
                    self.run_visual_analysis(
                        project_key=project_key,
                        source_id=img_src["source_key"],
                        figure_number=str(meta.get("figure_number") or idx),
                        caption_or_hints=str(meta.get("caption") or ""),
                        actor_id=actor_id,
                    )
                except ModelError as exc:
                    return _mark(
                        st,
                        "visual_analysis",
                        "waiting_for_input",
                        f"Vision model unavailable for '{img_src['file_name']}': {exc}",
                        mode="waiting_for_input",
                    )
                ran_new = True
            if ran_new:
                with connect_database(self._settings, autocommit=False) as conn_v:
                    visuals = PostgresProjectRepository(conn_v).list_visual_analyses(
                        project_id=project_id
                    )
            run_artifacts["visual_analyses"] = visuals
            return _mark(
                st,
                "visual_analysis",
                "completed",
                f"VisualAnalysisAgent persisted {len(visuals)} drawing analysis record(s).",
                mode="executed" if ran_new else "reused",
            )

        def _h_extract(st: DraftingGraphState) -> DraftingGraphState:
            if not parsed_docs and not visuals:
                return _mark(
                    st,
                    "technical_extraction",
                    "waiting_for_input",
                    "No parsed spans or visual analyses available.",
                    mode="waiting_for_input",
                )
            active_sources = latest_sources(sources)
            active_inv_ids = {int(x["id"]) for x in active_sources}
            active_vis = [v for v in visuals if int(v["source_id"]) in active_inv_ids]
            current_src_fp = self._compute_invention_source_fingerprint(
                active_sources, active_vis
            )
            with connect_database(self._settings, autocommit=False) as conn_ep:
                ext_prov = PostgresProjectRepository(conn_ep).get_latest_agent_artifact(
                    project_id=project_id,
                    artifact_type="extraction_provenance",
                    artifact_key="active",
                )
            if (
                latest_an is not None
                and ext_prov is not None
                and ext_prov.get("freshness") == "current"
                and ext_prov.get("input_fingerprint") == current_src_fp
                and ext_prov.get("analysis_version_id") == latest_an["id"]
            ):
                return _mark(
                    st,
                    "technical_extraction",
                    "completed",
                    f"Reused verified current analysis v{latest_an['version_number']}.",
                    mode="reused",
                )
            ext_out = self.run_extraction(project_key=project_key, actor_id=actor_id)
            st = _refreshed(st)
            run_artifacts["extraction"] = ext_out
            return _mark(
                st,
                "technical_extraction",
                "completed",
                f"TechnicalExtractionAgent persisted analysis v{ext_out['analysis_version']}.",
                mode="executed",
            )

        def _h_reconcile(st: DraftingGraphState) -> DraftingGraphState:
            snap = _current_snapshot()
            if snap is None:
                return _mark(
                    st,
                    "reconciliation",
                    "waiting_for_input",
                    "No analysis snapshot available for reconciliation.",
                    mode="waiting_for_input",
                )
            issues, questions, has_blocking, env = self._reconciliation_agent.run(
                snapshot=snap,
                actor_id=actor_id,
                classification=classification,
            )
            run_artifacts["reconciliation_issues"] = issues
            run_artifacts["reconciliation_questions"] = questions
            run_artifacts["reconciliation_has_blocking"] = has_blocking
            _persist_artifact(
                artifact_type="reconciliation",
                artifact_key="active",
                agent_id=env.agent_id,
                config_fingerprint=env.configuration_fingerprint,
                payload={
                    "issue_count": len(issues),
                    "question_count": len(questions),
                    "has_blocking": has_blocking,
                    "issues": [
                        {
                            "issue_id": i.issue_id,
                            "kind": i.kind,
                            "description": i.description,
                        }
                        for i in issues
                    ],
                },
            )
            return _mark(
                st,
                "reconciliation",
                "completed",
                (
                    f"ReconciliationAndMissingInfoAgent ({env.agent_id}) identified "
                    f"{len(issues)} issue(s) and {len(questions)} gap question(s)."
                ),
                mode="executed",
            )

        def _h_missing_info(st: DraftingGraphState) -> DraftingGraphState:
            if not latest_an:
                return _mark(
                    st,
                    "missing_information",
                    "waiting_for_input",
                    "No analysis snapshot available for missing-information check.",
                    mode="waiting_for_input",
                )
            q_info = self.list_or_generate_questions(project_key=project_key, actor_id=actor_id)
            run_artifacts["missing_info_questions"] = q_info
            if q_info["has_blocking_gaps"]:
                return _mark(
                    st,
                    "missing_information",
                    "waiting_for_expert",
                    "High-priority missing technical information requires expert Q&A.",
                    mode="waiting_for_expert",
                )
            return _mark(
                st,
                "missing_information",
                "completed",
                f"No blocking gaps ({len(q_info.get('questions', []))} total question(s)).",
                mode="executed",
            )

        def _h_retrieval(st: DraftingGraphState) -> DraftingGraphState:
            representation = str(ret_runs[0]["representation_type"]) if ret_runs else "B"
            last = (ret_runs[0]["query_payload"] or {}) if ret_runs else {}
            wanted = last.get("search_scope")
            try:
                out = self.run_corporate_retrieval(
                    project_key=project_key,
                    actor_id=actor_id,
                    representation_type=representation,
                    search_scope=wanted if wanted in ("chosen", "all") else "nearest",
                    patent_count=int(last.get("patent_count") or SELECTED_PATENTS),
                    chosen_patents=tuple(
                        p["file_name"] for p in last.get("selected_patents") or ()
                    ),
                )
            except (ValueError, ModelError) as exc:
                return _mark(
                    st,
                    "corporate_retrieval",
                    "waiting_for_input",
                    f"Corporate retrieval unavailable: {exc}",
                    mode="waiting_for_input",
                )
            st = _refreshed(st)
            covered = {*out["recomputed_elements"], *out["reused_elements"]}
            runs_by_element: dict[str, dict[str, Any]] = {}
            for run in ret_runs:  # newest first
                if run["representation_type"] == representation and run["element_id"] in covered:
                    runs_by_element.setdefault(str(run["element_id"]), run)
            if not runs_by_element:
                return _mark(
                    st,
                    "corporate_retrieval",
                    "waiting_for_input",
                    "Corporate retrieval found no verified element to search for.",
                    mode="waiting_for_input",
                )
            run_artifacts["retrieval_runs"] = runs_by_element
            return _mark(
                st,
                "corporate_retrieval",
                "completed",
                (
                    f"{out['method']}: {len(out['recomputed_elements'])} element(s) searched, "
                    f"{len(out['reused_elements'])} unchanged run(s) reused."
                ),
                mode="executed" if out["recomputed_elements"] else "reused",
            )

        def _research_of(
            element_id: str, name: str
        ) -> tuple[ResearcherResult, tuple[CorporateElementSuggestion, ...]]:
            """Rebuild the researcher's output of one element from its stored run."""
            by_element = run_artifacts.get("retrieval_runs")
            if by_element is None:
                by_element = {}
                for run in ret_runs:  # newest first
                    by_element.setdefault(str(run["element_id"]), run)
                run_artifacts["retrieval_runs"] = by_element
            run = by_element.get(element_id)
            query = dict(run["query_payload"] or {}) if run else {}
            found = tuple(
                CorporateElementSuggestion.model_validate(r, strict=False)
                for r in ((run["results"] or []) if run else [])
            )
            representation = str(run["representation_type"]) if run else "B"
            corpus_fp = str(run["corpus_fingerprint"] or "") if run else ""
            return (
                ResearcherResult(
                    element_id=element_id,
                    query_text=str(query.get("query_text") or name),
                    query_variation="combined_context",
                    corpus_representation=representation,  # type: ignore[arg-type]
                    retrieval_method=str(run["method"]) if run else "not_run",
                    corpus_fingerprint=corpus_fp,
                    candidates=tuple(
                        ResearcherCandidateRecord(
                            definition_id=s.definition_id,
                            representation_id=s.representation_id,
                            element_name=s.suggested_term,
                            definition_text=s.corporate_definition,
                            patent_title=s.patent_title,
                            source_file_name=s.source_file_name,
                            excel_sheet_name=s.excel_sheet_name,
                            excel_row_number=s.excel_row_number,
                            corpus_fingerprint=corpus_fp,
                            representation_type=representation,  # type: ignore[arg-type]
                            retrieval_method=s.retrieval_method,
                            lexical_rank=s.lexical_rank,
                            lexical_score=s.lexical_score,
                            dense_rank=s.dense_rank,
                            dense_similarity=s.dense_similarity,
                            fused_score=s.fused_score,
                            suitability_label=s.suitability_verdict,
                            suitability_rationale=s.suitability_rationale,
                        )
                        for s in found
                    ),
                    no_suitable_match=bool(query.get("no_suitable_match", not found)),
                ),
                found,
            )

        def _h_element_suggestion(st: DraftingGraphState) -> DraftingGraphState:
            snap = _current_snapshot()
            if snap is None:
                return _mark(
                    st,
                    "element_suggestion",
                    "waiting_for_input",
                    "No analysis snapshot available for element suggestions.",
                    mode="waiting_for_input",
                )
            all_suggestions: dict[str, Any] = {}
            unmatched: list[str] = []
            total_sugs = 0
            for el in snap.elements:
                if el.status != EpistemicStatus.VERIFIED:
                    continue
                research, _found = _research_of(el.element_id, el.canonical_name)
                if research.no_suitable_match:
                    unmatched.append(el.element_id)
                sugs, _env = self._suggestion_agent.suggest(
                    element=el,
                    research_result=research,
                    snapshot=snap,
                    actor_id=actor_id,
                    classification=classification,
                )
                all_suggestions[el.element_id] = [s.model_dump(mode="json") for s in sugs]
                total_sugs += len(sugs)
            _persist_artifact(
                artifact_type="element_suggestions",
                artifact_key="active",
                agent_id=self._suggestion_agent.AGENT_ID,
                payload={
                    "suggestions_by_element": all_suggestions,
                    "total": total_sugs,
                    "without_corporate_source": unmatched,
                },
            )
            return _mark(
                st,
                "element_suggestion",
                "completed",
                (
                    f"ElementSuggestionAgent produced {total_sugs} naming suggestion(s) across "
                    f"{len(all_suggestions)} element(s); {len(unmatched)} without a suitable "
                    "corporate source."
                ),
                mode="executed",
            )

        def _h_element_definition(st: DraftingGraphState) -> DraftingGraphState:
            snap = _current_snapshot()
            if snap is None:
                return _mark(
                    st,
                    "element_definition",
                    "waiting_for_input",
                    "No analysis snapshot available for element definitions.",
                    mode="waiting_for_input",
                )
            jobs = [
                DefinitionJob(el, *_research_of(el.element_id, el.canonical_name))
                for el in snap.elements
                if el.status == EpistemicStatus.VERIFIED
            ]
            shown = (
                load_figures(visuals, latest_sources(sources))
                if self._definition_agent.writes_with_model and self._definition_agent.sees_figures
                else ()
            )
            with connect_database(self._settings, autocommit=False) as conn_def:
                earlier = PostgresProjectRepository(conn_def).get_latest_agent_artifact(
                    project_id=project_id, artifact_type="element_definitions"
                )
            proposals, new_requests = write_definitions(
                self._definition_agent,
                jobs,
                snapshot=snap,
                documents=self._invention_spans(sources, parsed_docs),
                earlier=earlier["payload"] if earlier else None,
                figures=shown,
                actor_id=actor_id,
                classification=classification,
            )
            _persist_artifact(
                artifact_type="element_definitions",
                artifact_key="active",
                agent_id=self._definition_agent.AGENT_ID,
                payload={
                    "definitions_by_element": {
                        i: p.model_dump(mode="json") for i, p in proposals.items()
                    },
                    "count": len(proposals),
                },
            )
            if cur_an_id is not None:
                with connect_database(self._settings, autocommit=False) as conn_def:
                    offer_definitions(
                        PostgresProjectRepository(conn_def),
                        project_id=project_id,
                        analysis_version_id=cur_an_id,
                        proposals=proposals,
                    )
                    conn_def.commit()
            missing = sum(
                1
                for p in proposals.values()
                if self._definition_agent.writes_with_model and not p.proposed_definition
            )
            return _mark(
                st,
                "element_definition",
                "completed",
                f"{len(proposals)} definition(s), {new_requests} with new model requests, "
                f"{missing} without a usable model wording.",
                mode="executed",
            )

        def _h_prior_art(st: DraftingGraphState) -> DraftingGraphState:
            references = latest_sources(
                sources, roles=frozenset({DocumentRole.PRIOR_ART_REFERENCE.value})
            )
            current = [
                p
                for p in prior_arts
                if cur_an_id is not None
                and int(p["analysis_version_id"]) == cur_an_id
                and p["status"] != "stale"
            ]
            compared = {int(p["source_id"]) for p in current if p.get("source_id")}
            pending = [s for s in references if int(s["id"]) not in compared]
            if not references and not current:
                return _mark(
                    st,
                    "prior_art_analysis",
                    "not_applicable",
                    "No prior-art reference document uploaded; stage marked not_applicable.",
                    mode="not_applicable",
                )
            unreadable: list[str] = []
            for source in pending:
                try:
                    self.run_prior_art_analysis_for_source(
                        project_key=project_key,
                        source_key=source["source_key"],
                        actor_id=actor_id,
                    )
                except ValueError as exc:  # e.g. a scanned document without a text layer
                    unreadable.append(f"{source['file_name']}: {exc}")
            if pending:
                st = _refreshed(st)
            note = (
                f"{len(pending) - len(unreadable)} reference(s) compared, "
                f"{len(current)} current report(s) reused."
            )
            if unreadable:
                note += " Not compared: " + "; ".join(unreadable)
            return _mark(
                st,
                "prior_art_analysis",
                "completed",
                note,
                mode="executed" if pending else "reused",
            )

        def _h_protection_strategy(st: DraftingGraphState) -> DraftingGraphState:
            if _strategy_ok() and latest_strat is not None:
                return _mark(
                    st,
                    "protection_strategy",
                    "completed",
                    f"Reused approved protection strategy v{latest_strat['version_number']}.",
                    mode="reused",
                )
            with connect_database(self._settings, autocommit=False) as conn_rr:
                repo_rr = PostgresProjectRepository(conn_rr)
                snap, _report, _comparisons = self._strategy_inputs(repo_rr, project)
                warnings = self._strategy_warnings(repo_rr, project_id)
            if snap is None:
                return _mark(
                    st,
                    "protection_strategy",
                    "waiting_for_input",
                    "An approved analysis is required for the protection strategy.",
                    mode="waiting_for_input",
                )
            plan = self.plan_claims(project_key=project_key, actor_id=actor_id, renew=False)
            run_artifacts["strategy_alternatives"] = plan["alternatives"]
            return _mark(
                st,
                "protection_strategy",
                "completed" if plan["alternatives"] else "waiting_for_expert",
                " ".join(
                    [
                        f"ProtectionStrategyAgent proposed {len(plan['alternatives'])} "
                        "strategy alternative(s).",
                        *warnings,
                        *plan["notes"],
                    ]
                ),
                mode="reused" if plan["reused"] else "executed",
            )

        def _h_claim_generation(st: DraftingGraphState) -> DraftingGraphState:
            if not _strategy_ok() or latest_strat is None:
                return _mark(
                    st,
                    "claim_generation",
                    "waiting_for_expert",
                    "Approved protection strategy for current analysis version is required.",
                    mode="waiting_for_expert",
                )
            repairing = st.get("repair_target") == "claim_generation"
            if _draft_is_current() and latest_draft is not None and not repairing:
                return _mark(
                    st,
                    "claim_generation",
                    "completed",
                    f"Reused current claim draft v{latest_draft['version_number']}.",
                    mode="reused",
                )
            snap = _current_snapshot()
            assert snap is not None  # an approved strategy is bound to this snapshot
            gen_draft, env = self._claim_gen_agent.generate(
                snapshot=snap,
                strategy=_bound_strategy(snap),
                terminology_map=approved_terms,
                documents=self._invention_spans(sources, parsed_docs),
                actor_id=actor_id,
                classification=classification,
            )
            run_artifacts["generated_claim_draft"] = gen_draft
            return _mark(
                st,
                "claim_generation",
                "completed" if gen_draft.claims else "failed",
                (
                    f"ClaimGenerationAgent ({env.agent_id}) generated "
                    f"{len(gen_draft.claims)} claim(s) for strategy "
                    f"v{latest_strat['version_number']}."
                ),
                mode="executed" if gen_draft.claims else "failed",
            )

        def _h_claim_assembly(st: DraftingGraphState) -> DraftingGraphState:
            gen_draft = run_artifacts.pop("generated_claim_draft", None)
            if gen_draft is None and _draft_is_current() and latest_draft is not None:
                return _mark(
                    st,
                    "claim_assembly",
                    "completed",
                    f"Reused persisted claim draft v{latest_draft['version_number']}.",
                    mode="reused",
                )
            snap = _current_snapshot()
            if gen_draft is None or snap is None or latest_strat is None or cur_an_id is None:
                return _mark(
                    st,
                    "claim_assembly",
                    "waiting_for_input",
                    "No generated claim draft available to assemble and persist.",
                    mode="waiting_for_input",
                )
            strategy = _bound_strategy(snap)
            draft, preserved = preserve_expert_wording(
                gen_draft,
                self._draft_from_row(
                    project_key, snap, int(strategy.version_number), latest_draft
                ),
                title=snap.title,
            )
            draft = draft.model_copy(
                update={
                    "version_number": (
                        int(latest_draft["version_number"]) if latest_draft else 0
                    )
                    + 1
                }
            )
            validation = self._validator.validate(
                draft=draft, snapshot=snap, strategy=strategy, approved_terms=approved_terms
            )
            # The critic may call a language model, so it runs outside any transaction.
            critic_out = self._critic.critique(
                draft=draft,
                snapshot=snap,
                strategy=strategy,
                actor_id=actor_id,
                classification=classification,
            )
            with connect_database(self._settings, autocommit=False) as conn_c:
                repo_c = PostgresProjectRepository(conn_c)
                repo_c.save_claim_draft(
                    project_id=project_id,
                    analysis_version_id=cur_an_id,
                    strategy_version_id=int(latest_strat["id"]),
                    version_number=draft.version_number,
                    claims=[c.model_dump(mode="json") for c in draft.claims],
                    validation_summary=validation.model_dump(mode="json"),
                    critic_summary=critic_out.model_dump(mode="json"),
                    status="in_review",
                    approved_by=None,
                )
                sync_claim_nodes(repo_c, project_id=project_id, strategy=strategy, draft=draft)
                repo_c.mark_specifications_stale(project_id=project_id)
                self._mark_section_nodes_stale(repo_c, project_id, ("claims",))
                conn_c.commit()
            return _mark(
                _refreshed(st),
                "claim_assembly",
                "completed",
                (
                    f"Assembled and persisted claim draft v{draft.version_number}; "
                    f"{len(preserved)} expert-worded module(s) kept."
                ),
                mode="executed",
            )

        def _paraphrase_all(
            st: DraftingGraphState,
            stage: str,
            artifact_type: str,
            version: int,
            items: list[tuple[str, str, tuple[str, ...]]],
            kind: str,
        ) -> DraftingGraphState:
            """Store rewordings as proposals; the reviewed text itself is never replaced."""
            proposals: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            for item_id, text, element_ids in items:
                lowered = text.lower()
                result, _env = self._paraphrase_agent.paraphrase(
                    project_key=project_key,
                    artifact_kind=kind,  # type: ignore[arg-type]
                    artifact_id=item_id,
                    original_version=version,
                    original_text=text,
                    element_ids=element_ids,
                    required_terms=tuple(
                        approved_terms[e]
                        for e in element_ids
                        if e in approved_terms and approved_terms[e].lower() in lowered
                    ),
                    actor_id=actor_id,
                    classification=classification,
                )
                if not result.passed_invariant_check:
                    rejected.append(
                        {"artifact_id": item_id, "drift_warnings": list(result.drift_warnings)}
                    )
                elif result.proposed_text != result.original_text:
                    proposals.append(result.model_dump(mode="json"))
            _persist_artifact(
                artifact_type=artifact_type,
                artifact_key=f"v{version}",
                agent_id=self._paraphrase_agent.AGENT_ID,
                payload={"version": version, "proposals": proposals, "rejected": rejected},
            )
            return _mark(
                st,
                stage,
                "completed",
                (
                    f"ParaphraseAgent checked {len(items)} text(s): {len(proposals)} "
                    f"alternative(s) for expert choice, {len(rejected)} rejected for "
                    "changed meaning."
                ),
                mode="executed",
            )

        def _h_claim_paraphrase(st: DraftingGraphState) -> DraftingGraphState:
            if not latest_draft:
                return _mark(
                    st,
                    "claim_paraphrase",
                    "waiting_for_input",
                    "No claim draft available for paraphrasing.",
                    mode="waiting_for_input",
                )
            return _paraphrase_all(
                st,
                "claim_paraphrase",
                "claim_paraphrases",
                int(latest_draft["version_number"]),
                [
                    (str(m["module_id"]), str(m["text"]), tuple(m.get("element_ids") or ()))
                    for c in latest_draft["claims"]
                    for m in c["modules"]
                ],
                "claim_module",
            )

        def _h_validation(st: DraftingGraphState) -> DraftingGraphState:
            stage = "deterministic_claim_validation"
            snap = _current_snapshot()
            if not latest_draft or snap is None or latest_strat is None:
                return _mark(
                    st, stage, "waiting_for_input", "No claim draft available.",
                    mode="waiting_for_input",
                )
            draft = self._draft_from_row(
                project_key, snap, int(latest_strat["version_number"]), latest_draft
            )
            assert draft is not None
            # Validate against today's facts; the stored summary may be older than they are.
            result = self._validator.validate(
                draft=draft,
                snapshot=snap,
                strategy=_bound_strategy(snap),
                approved_terms=approved_terms,
                stale_node_keys=claim_stale_keys,
            )
            if result.passed:
                return _mark(
                    st, stage, "completed", "Deterministic claim validation passed.",
                    mode="executed",
                )
            errors = [i for i in result.issues if i.severity == "error"]
            summary = "; ".join(sorted({f"{i.rule_id}: {i.message}" for i in errors}))
            expert_worded = {
                c.claim_id
                for c in draft.claims
                for m in c.modules
                if m.baseline_sha256 and fingerprint_text(m.text) != m.baseline_sha256
            }
            target = claim_repair_target({i.rule_id for i in errors}, claim_stale_keys)
            if target == "claim_generation" and any(i.claim_id in expert_worded for i in errors):
                # Regeneration keeps the expert's wording, so only the expert can fix it.
                return _mark(
                    st,
                    stage,
                    "waiting_for_expert",
                    f"Expert-worded claim text needs correction. {summary}",
                    mode="waiting_for_expert",
                )
            return {
                **_mark(
                    st, stage, "failed", f"Routing to {target}. {summary}", mode="failed"
                ),
                "needs_repair": True,
                "repair_target": target,
            }

        def _h_critic(st: DraftingGraphState) -> DraftingGraphState:
            snap = _current_snapshot()
            if not latest_draft or snap is None or latest_strat is None:
                return _mark(
                    st,
                    "claim_critic",
                    "waiting_for_input",
                    "No current claim draft available for critic.",
                    mode="waiting_for_input",
                )
            draft = self._draft_from_row(
                project_key, snap, int(latest_strat["version_number"]), latest_draft
            )
            assert draft is not None
            stored = latest_draft.get("critic_summary") or {}
            findings, env = self._critic_agent.review_claims(
                draft=draft,
                snapshot=snap,
                strategy=_bound_strategy(snap),
                critic_output=(
                    CriticOutput.model_validate(stored, strict=False)
                    if "suggestions" in stored
                    else None
                ),
                actor_id=actor_id,
                classification=classification,
            )
            key = f"v{draft.version_number}"
            with connect_database(self._settings, autocommit=False) as conn_k:
                seen = any(
                    a["artifact_key"] == key
                    for a in PostgresProjectRepository(conn_k).list_agent_artifacts(
                        project_id=project_id, artifact_type="critic_findings"
                    )
                )
            blocking = [x for x in findings if x.requires_expert_intervention]
            if blocking and not (seen and decision_id):
                if not seen:
                    _persist_artifact(
                        artifact_type="critic_findings",
                        artifact_key=key,
                        agent_id=env.agent_id,
                        config_fingerprint=env.configuration_fingerprint,
                        payload={"findings": [x.model_dump(mode="json") for x in findings]},
                    )
                # The critic is advisory: it can ask for a look, never reject a claim itself.
                return _mark(
                    st,
                    "claim_critic",
                    "waiting_for_expert",
                    (
                        f"{len(blocking)} critic finding(s) need an expert decision: edit the "
                        "claim, or continue with a decision id. "
                        + " | ".join(x.rationale for x in blocking)
                    ),
                    mode="waiting_for_expert",
                )
            return _mark(
                st,
                "claim_critic",
                "completed",
                f"CriticAgent reported {len(findings)} advisory finding(s).",
                mode="executed",
            )

        def _h_spec(st: DraftingGraphState) -> DraftingGraphState:
            repairing = st.get("repair_target") == "specification_generation"
            if _spec_is_current() and latest_spec is not None and not repairing:
                return _mark(
                    st,
                    "specification_generation",
                    "completed",
                    f"Reused persisted 12-section specification v{latest_spec['version_number']}.",
                    mode="reused",
                )
            if (
                not _draft_is_current()
                or latest_draft is None
                or not (latest_draft.get("validation_summary") or {}).get("passed")
            ):
                return _mark(
                    st,
                    "specification_generation",
                    "waiting_for_input",
                    "Validated current claim draft required before specification generation.",
                    mode="waiting_for_input",
                )
            out = self.generate_specification(
                project_key=project_key,
                actor_id=actor_id,
                jurisdiction=latest_spec["jurisdiction"] if latest_spec else "TR-SMK",
            )
            st = _refreshed(st)
            return _mark(
                st,
                "specification_generation",
                "completed",
                (
                    f"SpecificationAgent persisted spec v{out['specification']['version_number']}"
                    f"; {len(out['preserved_sections'])} expert-edited section(s) kept."
                ),
                mode="executed",
            )

        def _h_spec_paraphrase(st: DraftingGraphState) -> DraftingGraphState:
            if not latest_spec:
                return _mark(
                    st,
                    "specification_paraphrase",
                    "waiting_for_input",
                    "No specification available for paraphrasing.",
                    mode="waiting_for_input",
                )
            return _paraphrase_all(
                st,
                "specification_paraphrase",
                "specification_paraphrases",
                int(latest_spec["version_number"]),
                [
                    (
                        str(s["section_key"]),
                        str(s["content"]),
                        tuple(s.get("element_ids") or ()),
                    )
                    for s in latest_spec["sections"]
                    # Claims are legal text; numerals and drawing lists are references.
                    if s["section_key"]
                    not in ("claims", "reference_numerals", "brief_description_of_drawings")
                ],
                "specification_section",
            )

        def _h_spec_val(st: DraftingGraphState) -> DraftingGraphState:
            stage = "specification_validation"
            if not latest_spec:
                return _mark(
                    st, stage, "waiting_for_input", "No specification available.",
                    mode="waiting_for_input",
                )
            summary = latest_spec.get("validation_summary") or {}
            if summary.get("passed"):
                return _mark(
                    st, stage, "completed", "Specification consistency validation passed.",
                    mode="executed",
                )
            problems = "; ".join(
                str(i.get("message") or i.get("rule_id") or i)
                for i in summary.get("issues") or []
                if i.get("severity") != "warning"
            )
            if int(st.get("repair_attempts", 0)) > 0:
                # One clean regeneration did not solve it: the text itself needs the expert.
                return _mark(
                    st,
                    stage,
                    "waiting_for_expert",
                    f"Specification needs expert correction: {problems}",
                    mode="waiting_for_expert",
                )
            return {
                **_mark(
                    st,
                    stage,
                    "failed",
                    f"Regenerating the specification: {problems}",
                    mode="failed",
                ),
                "needs_repair": True,
                "repair_target": "specification_generation",
            }

        def _h_final_consistency(st: DraftingGraphState) -> DraftingGraphState:
            if not latest_draft or not latest_spec or not latest_an or not latest_strat:
                return _mark(
                    st,
                    "final_consistency_review",
                    "waiting_for_input",
                    "Current analysis, strategy, claim draft, and specification are required.",
                    mode="waiting_for_input",
                )
            version_mismatch = (
                int(latest_draft["analysis_version_id"]) != int(latest_an["id"])
                or int(latest_draft["strategy_version_id"]) != int(latest_strat["id"])
                or int(latest_spec["analysis_version_id"]) != int(latest_an["id"])
                or int(latest_spec["claim_draft_id"]) != int(latest_draft["id"])
            )
            claim_val_ok = bool((latest_draft.get("validation_summary") or {}).get("passed"))
            spec_val_ok = bool((latest_spec.get("validation_summary") or {}).get("passed"))
            if version_mismatch or stale_dep_keys or not claim_val_ok or not spec_val_ok:
                return {
                    **_mark(
                        st,
                        "final_consistency_review",
                        "failed",
                        "Cross-artifact version, stale dependency, or validation mismatch.",
                        mode="failed",
                    ),
                    "needs_repair": True,
                    "repair_target": "specification_generation",
                }
            return _mark(
                st,
                "final_consistency_review",
                "completed",
                (
                    f"Verified consistency: analysis v{latest_an['version_number']}, "
                    f"strategy v{latest_strat['version_number']}, "
                    f"claims v{latest_draft['version_number']}, "
                    f"spec v{latest_spec['version_number']}."
                ),
                mode="executed",
            )

        handlers = {
            "source_registration": _h_source_reg,
            "document_parsing": _h_parsing,
            "invention_analysis": _h_invention_analysis,
            "visual_analysis": _h_visual,
            "technical_extraction": _h_extract,
            "reconciliation": _h_reconcile,
            "missing_information": _h_missing_info,
            "corporate_retrieval": _h_retrieval,
            "element_suggestion": _h_element_suggestion,
            "element_definition": _h_element_definition,
            "prior_art_analysis": _h_prior_art,
            "protection_strategy": _h_protection_strategy,
            "claim_generation": _h_claim_generation,
            "claim_assembly": _h_claim_assembly,
            "claim_paraphrase": _h_claim_paraphrase,
            "deterministic_claim_validation": _h_validation,
            "claim_critic": _h_critic,
            "specification_generation": _h_spec,
            "specification_paraphrase": _h_spec_paraphrase,
            "specification_validation": _h_spec_val,
            "final_consistency_review": _h_final_consistency,
        }
        graph = build_patent_drafting_graph(
            stage_handlers={
                stage: run_trace.traced_node(stage, handler)
                for stage, handler in handlers.items()
            }
        )
        result = graph.invoke(
            init_state,
            config={"configurable": {"thread_id": project_key}},
        )
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            saved = repo.save_workflow_checkpoint(
                project_id=project_id,
                thread_id=project_key,
                current_stage=result["current_stage"],
                waiting_for_expert=bool(result["waiting_for_expert"]),
                state_payload={
                    **cp_payload,
                    "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
                    "completed_stages": result.get("completed_stages", []),
                    "stage_statuses": result.get("stage_statuses", {}),
                    "stage_notes": result.get("stage_notes", {}),
                    "node_execution_modes": result.get("node_execution_modes", {}),
                    "step_count": result.get("step_count", 0),
                    "repair_attempts": result.get("repair_attempts", 0),
                    "processed_decision_ids": result.get("processed_decision_ids", []),
                },
            )
            conn.commit()
        return saved

    def return_workflow_stage(
        self,
        *,
        project_key: str,
        stage: WorkflowStage,
        actor_id: str,
    ) -> dict[str, Any]:
        """Return to an earlier stage (NEVER allow manual forward-jump bypass past gates!)."""
        with connect_database(self._settings, autocommit=False) as conn:
            repo = PostgresProjectRepository(conn)
            project = self._require_project(repo, project_key, actor_id, "return_stage")
            prev_cp = repo.get_workflow_checkpoint(project_id=project["id"])
            prev_payload = dict(prev_cp["state_payload"] or {}) if prev_cp else {}
            cur_stage = migrate_legacy_checkpoint_stage(
                prev_cp["current_stage"] if prev_cp else "source_registration"
            )
            target_stage = migrate_legacy_checkpoint_stage(stage)
            if MULTI_AGENT_NODES.index(target_stage) > MULTI_AGENT_NODES.index(cur_stage):
                raise ValueError(
                    f"Cannot advance forward from '{cur_stage}' to '{target_stage}' via "
                    "return_workflow_stage; use workflow/advance with required approvals."
                )
            wf = PatentDraftingWorkflow(WorkflowCheckpoint(project_key=project_key))
            cp = wf.return_to_stage(target_stage)
            saved = repo.save_workflow_checkpoint(
                project_id=project["id"],
                thread_id=project_key,
                current_stage=cp.current_stage,
                waiting_for_expert=cp.waiting_for_expert,
                state_payload={**prev_payload, "returned_by": actor_id},
            )
            conn.commit()
        return saved

    def _require_project(
        self,
        repo: PostgresProjectRepository,
        project_key: str,
        actor_id: str,
        action: str,
    ) -> dict[str, Any]:
        project = repo.get_project_by_key(project_key)
        if project is None:
            raise KeyError(f"Unknown project: {project_key}")
        self._governance.check_project_access(
            actor_id=actor_id,
            project_owner_id=project["owner_id"],
            project_key=project_key,
            action=action,
        )
        return project

    @staticmethod
    def _format_project(
        project: dict[str, Any],
        *,
        checkpoint_stage: str,
        waiting: bool,
    ) -> dict[str, Any]:
        return {
            "project_key": project["project_key"],
            "title": project["title"],
            "owner_id": project["owner_id"],
            "technical_field": project["technical_field"],
            "data_classification": project["data_classification"],
            "lifecycle_state": project["lifecycle_state"],
            "workflow_stage": checkpoint_stage,
            "waiting_for_expert": waiting,
        }


def create_app(
    *,
    settings: DatabaseSettings | None = None,
    auth: AuthBoundary | None = None,
    storage_root: Path | None = None,
    cors_origins: list[str] | None = None,
    embedding_gateway: ModelGateway | None = None,
    embedding_model_key: str | None = None,
) -> FastAPI:
    """Create the real PostgreSQL-backed FastAPI ASGI application."""
    db_settings = settings or load_database_settings(
        Path(".env"),
        allow_missing_env_file=True,
    )
    auth_boundary = auth or AuthBoundary()
    resolved_storage = storage_root or Path(
        os.getenv("PATENT_STORAGE_ROOT", "storage/projects")
    )
    service = PersistentWorkspaceService(
        db_settings,
        storage_root=resolved_storage,
        embedding_gateway=embedding_gateway,
        embedding_model_key=embedding_model_key,
    )

    app = FastAPI(title="Patent Drafting API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["http://127.0.0.1:3000", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    recording = is_tracing_enabled()

    @app.middleware("http")
    async def follow_action(request: Request, call_next):
        """Let a page watch a long action; with recording on, keep what the action did."""
        parts = request.url.path.strip("/").split("/")
        if request.method in ("GET", "OPTIONS") or len(parts) < 3 or parts[0] != "projects":
            return await call_next(request)
        project_key = unquote(parts[1])
        trace = run_trace.begin(f"{request.method} {'/'.join(parts[2:])}", project_key)
        status_code = CLIENT_LEFT
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            run_trace.finish(trace, project_key)
            # The work goes on when the page is closed or reloaded; so does its record.
            if recording and status_code not in (401, 403, 404):
                payload = trace.payload(status_code=status_code)
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(
                        service.save_run_trace, project_key=project_key, payload=payload
                    )

    def get_actor(
        authorization: str | None = Header(default=None),
    ) -> AuthenticatedActor:
        try:
            return auth_boundary.authenticate(authorization)
        except AuthenticationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None

    ActorDep = Annotated[AuthenticatedActor, Depends(get_actor)]
    UploadDep = Annotated[UploadFile, File(...)]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return HealthResponse(status="ok").model_dump()

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        db_ok = service.check_db_ready()
        if not db_ok:
            raise HTTPException(status_code=503, detail="Database is not reachable.")
        return {"status": "ready", "database": "connected", "auth_mode": auth_boundary.mode}

    @app.get("/system/runtime")
    def system_runtime() -> dict[str, Any]:
        return {
            **service.get_runtime_info(),
            "auth_mode": auth_boundary.mode,
        }

    @app.post("/projects")
    def create_project(payload: CreateProjectRequest, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.create_project(payload, actor_id=actor.actor_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.get("/projects")
    def list_projects(actor: ActorDep) -> dict[str, Any]:
        return {"projects": service.list_projects(actor_id=actor.actor_id)}

    @app.get("/projects/{project_key}")
    def get_project(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.get_project(project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.get("/projects/{project_key}/progress")
    def project_progress(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            service.get_project(project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        return run_trace.progress(project_key)

    @app.get("/projects/{project_key}/sources")
    def list_sources(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.list_sources(project_key=project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/sources")
    async def upload_source(
        project_key: str,
        file: UploadDep,
        actor: ActorDep,
        source_role: str | None = None,
    ) -> dict[str, Any]:
        content = await file.read()
        try:
            return service.upload_and_parse_source(
                project_key=project_key,
                file_name=file.filename or "upload.txt",
                content=content,
                actor_id=actor.actor_id,
                source_role=source_role,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/sources/{source_key}/image")
    def source_image(project_key: str, source_key: str, actor: ActorDep) -> FileResponse:
        try:
            path, media_type = service.source_image(
                project_key=project_key, source_key=source_key, actor_id=actor.actor_id
            )
            return FileResponse(path, media_type=media_type)
        except KeyError:
            raise HTTPException(status_code=404, detail="Image not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.get("/projects/{project_key}/artifacts")
    def list_artifacts(
        project_key: str,
        actor: ActorDep,
        artifact_type: str | None = None,
    ) -> dict[str, Any]:
        try:
            return {
                "artifacts": service.list_agent_artifacts(
                    project_key=project_key,
                    actor_id=actor.actor_id,
                    artifact_type=artifact_type,
                )
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.get("/projects/{project_key}/runs")
    def list_runs(
        project_key: str,
        actor: ActorDep,
        limit: Annotated[int, Query(ge=1, le=200)] = 60,
    ) -> dict[str, Any]:
        try:
            return {
                "recording": is_tracing_enabled(),
                "runs": service.list_run_traces(
                    project_key=project_key, actor_id=actor.actor_id, limit=limit
                ),
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/corporate-promotions")
    def promote_to_corporate(
        project_key: str,
        payload: CorporatePromotionRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.promote_to_corporate_memory(
                project_key=project_key,
                payload=payload,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/corporate-promotions")
    def list_corporate_promotions(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return {
                "promotions": service.list_corporate_promotions(
                    project_key=project_key, actor_id=actor.actor_id
                )
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/extract")
    def run_extraction(
        project_key: str, actor: ActorDep, payload: ExtractionFeedback | None = None
    ) -> dict[str, Any]:
        try:
            return service.run_extraction(
                project_key=project_key,
                actor_id=actor.actor_id,
                feedback=payload.feedback if payload else "",
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/analysis")
    def get_analysis(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.get_analysis(project_key=project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/analysis/review")
    def review_analysis(
        project_key: str,
        payload: AnalysisReviewRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.review_analysis(
                project_key=project_key,
                review=payload,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/analysis/approve")
    def approve_analysis(
        project_key: str,
        payload: Annotated[dict[str, Any], Body(...)],
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            snapshot = TechnicalKnowledgeSnapshot.model_validate(payload, strict=False)
            return service.approve_analysis(
                project_key=project_key,
                snapshot=snapshot,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/nearest-patents")
    def nearest_patents(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.nearest_patents(project_key=project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/retrieval")
    def run_retrieval(
        project_key: str,
        actor: ActorDep,
        top_k: int = 5,
        representation_type: str = "B",
        search_scope: SearchScope = "nearest",
        patent_count: Annotated[int, Query(ge=1, le=LISTED_PATENTS)] = SELECTED_PATENTS,
        patent: Annotated[list[str] | None, Query()] = None,
    ) -> dict[str, Any]:
        def _search(_state: dict[str, Any]) -> dict[str, Any]:
            found = service.run_corporate_retrieval(
                project_key=project_key,
                actor_id=actor.actor_id,
                top_k=top_k,
                representation_type=representation_type,
                search_scope=search_scope,
                patent_count=patent_count,
                chosen_patents=tuple(patent or ()),
            )
            return {**found, "stage_statuses": {"corporate_retrieval": "completed"}}

        try:
            # The search the expert starts is the same step as the one in the workflow.
            found = run_trace.traced_node("corporate_retrieval", _search)({})
            found.pop("stage_statuses")
            return found
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/retrieval")
    def list_retrieval(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.list_retrieval_and_terminology(
                project_key=project_key,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/terminology/review")
    def review_terminology(
        project_key: str,
        payload: TerminologyReviewRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.review_terminology(
                project_key=project_key,
                payload=payload,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/strategy/plan")
    def plan_claims(
        project_key: str, payload: ClaimPlanRequest, actor: ActorDep
    ) -> dict[str, Any]:
        try:
            return service.plan_claims(
                project_key=project_key, actor_id=actor.actor_id, feedback=payload.feedback
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/strategy/assemble")
    def assemble_claims(
        project_key: str,
        payload: Annotated[dict[str, Any], Body(...)],
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            parsed = StrategyApprovalRequest.model_validate(payload, strict=False)
            return service.approve_strategy_and_assemble(
                project_key=project_key,
                targets=parsed.targets,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/claims")
    def get_claims(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.get_claims(project_key=project_key, actor_id=actor.actor_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.put("/projects/{project_key}/claims/{claim_id}/modules")
    def edit_claim_module(
        project_key: str,
        claim_id: str,
        payload: ClaimModuleEditRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.edit_claim_module(
                project_key=project_key,
                claim_id=claim_id,
                payload=payload,
                actor_id=actor.actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/claims/approve")
    def approve_claims(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.approve_final_draft(
                project_key=project_key,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/claims/export")
    def export_claims_docx(
        project_key: str,
        actor: ActorDep,
        preview: bool = False,
    ):
        try:
            out_path = service.export_docx(
                project_key=project_key,
                actor_id=actor.actor_id,
                allow_unapproved_preview=preview,
            )
            return FileResponse(
                path=out_path,
                media_type=(
                    "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document"
                ),
                filename=out_path.name,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/jobs")
    def enqueue_job(
        project_key: str,
        payload: EnqueueJobRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.enqueue_project_job(
                project_key=project_key,
                request=payload,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/jobs")
    def list_jobs(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            jobs = service.list_project_jobs(
                project_key=project_key,
                actor_id=actor.actor_id,
            )
            return {"jobs": jobs}
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/visual-analyses")
    def run_visual_analysis(
        project_key: str,
        payload: VisualAnalysisRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.run_visual_analysis(
                project_key=project_key,
                source_id=payload.source_id,
                figure_number=payload.figure_number,
                caption_or_hints=payload.caption_or_hints,
                actor_id=actor.actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/visual-analyses")
    def list_visual_analyses(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            items = service.list_visual_analyses(
                project_key=project_key, actor_id=actor.actor_id
            )
            return {"visual_analyses": items}
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.get("/projects/{project_key}/questions")
    def list_questions(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.list_or_generate_questions(
                project_key=project_key, actor_id=actor.actor_id
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/questions/{question_key}/answer")
    def answer_question(
        project_key: str,
        question_key: str,
        payload: QuestionAnswerRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.answer_question(
                project_key=project_key,
                question_key=question_key,
                answer_text=payload.answer_text,
                actor_id=actor.actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/prior-art")
    def run_prior_art(
        project_key: str,
        payload: PriorArtAnalysisRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.run_prior_art_analysis(
                project_key=project_key,
                reference_doc_label=payload.reference_doc_label,
                reference_text=payload.reference_text,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/prior-art")
    def list_prior_art(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            items = service.list_prior_art_analyses(
                project_key=project_key, actor_id=actor.actor_id
            )
            return {"prior_art_analyses": items}
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/prior-art/{prior_art_id}/approve")
    def approve_prior_art(
        project_key: str,
        prior_art_id: int,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.approve_prior_art_analysis(
                project_key=project_key,
                prior_art_id=prior_art_id,
                actor_id=actor.actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/strategy/alternatives")
    def strategy_alternatives(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.get_strategy_alternatives(
                project_key=project_key, actor_id=actor.actor_id
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/specification")
    def generate_specification(
        project_key: str,
        payload: GenerateSpecificationRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.generate_specification(
                project_key=project_key,
                jurisdiction=payload.jurisdiction,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/specification")
    def get_specification(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.get_specification(
                project_key=project_key, actor_id=actor.actor_id
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.put("/projects/{project_key}/specification/sections")
    def edit_spec_section(
        project_key: str,
        payload: EditSpecSectionRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.edit_specification_section(
                project_key=project_key,
                section_key=payload.section_key,
                content=payload.content,
                actor_id=actor.actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/specification/approve")
    def approve_specification(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            return service.approve_specification(
                project_key=project_key, actor_id=actor.actor_id
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/projects/{project_key}/specification/export")
    def export_specification_docx(
        project_key: str,
        actor: ActorDep,
        preview: bool = False,
    ):
        try:
            out_path = service.export_full_patent_docx(
                project_key=project_key,
                actor_id=actor.actor_id,
                allow_unapproved_preview=preview,
            )
            return FileResponse(
                path=out_path,
                media_type=(
                    "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document"
                ),
                filename=out_path.name,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    def _guarded(action: Callable[..., Any], **kwargs: Any) -> Any:
        try:
            return action(**kwargs)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.patch("/projects/{project_key}/sources/{source_key}/role")
    def change_source_role(
        project_key: str, source_key: str, payload: SourceRoleRequest, actor: ActorDep
    ) -> dict[str, Any]:
        return _guarded(
            service.change_source_role,
            project_key=project_key,
            source_key=source_key,
            new_role=payload.source_role.value,
            reason=payload.reason,
            actor_id=actor.actor_id,
        )

    @app.post("/projects/{project_key}/questions/{question_key}/dismiss")
    def dismiss_question(
        project_key: str, question_key: str, payload: DismissQuestionRequest, actor: ActorDep
    ) -> dict[str, Any]:
        return _guarded(
            service.dismiss_question,
            project_key=project_key,
            question_key=question_key,
            reason=payload.reason,
            actor_id=actor.actor_id,
        )

    @app.get("/projects/{project_key}/claims/expressions")
    def list_claim_expressions(project_key: str, actor: ActorDep) -> dict[str, Any]:
        return _guarded(
            service.list_claim_expressions, project_key=project_key, actor_id=actor.actor_id
        )

    @app.post("/projects/{project_key}/claims/expressions/select")
    def select_claim_expression(
        project_key: str, payload: SelectExpressionRequest, actor: ActorDep
    ) -> dict[str, Any]:
        return _guarded(
            service.select_claim_expression,
            project_key=project_key,
            payload=payload,
            actor_id=actor.actor_id,
        )

    @app.get("/projects/{project_key}/metrics")
    def quality_metrics(project_key: str, actor: ActorDep) -> dict[str, Any]:
        return _guarded(
            service.get_quality_metrics, project_key=project_key, actor_id=actor.actor_id
        )

    @app.post("/projects/{project_key}/corporate-promotions/{promotion_id}/reject")
    def reject_corporate_promotion(
        project_key: str, promotion_id: int, payload: DismissQuestionRequest, actor: ActorDep
    ) -> dict[str, Any]:
        return _guarded(
            service.reject_corporate_promotion,
            project_key=project_key,
            promotion_id=promotion_id,
            notes=payload.reason,
            actor_id=actor.actor_id,
        )

    @app.get("/projects/{project_key}/recompute-events")
    def list_recompute_events(project_key: str, actor: ActorDep) -> dict[str, Any]:
        try:
            events = service.list_recompute_events(
                project_key=project_key, actor_id=actor.actor_id
            )
            return {"recompute_events": events}
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    @app.post("/projects/{project_key}/workflow/advance")
    def advance_workflow(
        project_key: str,
        actor: ActorDep,
        decision_id: str | None = None,
        payload: AdvanceWorkflowRequest | None = None,
    ) -> dict[str, Any]:
        try:
            return service.advance_workflow_via_langgraph(
                project_key=project_key,
                actor_id=actor.actor_id,
                decision_id=decision_id,
                options=payload,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/projects/{project_key}/workflow/return")
    def return_stage(
        project_key: str,
        payload: ReturnStageRequest,
        actor: ActorDep,
    ) -> dict[str, Any]:
        try:
            return service.return_workflow_stage(
                project_key=project_key,
                stage=payload.stage,
                actor_id=actor.actor_id,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
        except SecurityPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

    return app
