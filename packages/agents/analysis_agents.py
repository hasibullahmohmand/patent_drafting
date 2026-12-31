"""Analysis-phase agents: InventionAnalysis (6.1), VisualAnalysis (6.2), Reconciliation (6.4)."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import Field

from packages.agents.contracts import (
    AgentExecutionEnvelope,
    AgentRoleConfig,
    GroundedStatement,
    locality_to_execution_source,
)
from packages.documents.parsing import (
    RegisteredProjectSource,
    SourceSpan,
    VisualAnalysisService,
    VisualDrawingAnalysis,
)
from packages.documents.reading import NumberedText
from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType
from packages.governance.security import DataClassification
from packages.knowledge.reconciliation import (
    MissingInfoQuestion,
    MissingInfoQuestionService,
    ReconciliationIssue,
    reconcile_knowledge,
)
from packages.knowledge.representation import TechnicalKnowledgeSnapshot
from packages.models.errors import ModelError
from packages.models.llm_gateway import LLMGateway, LLMRequest
from packages.prompts import load_prompt

# ---------------------------------------------------------------------------
# 6.1 Invention Analysis Agent
# ---------------------------------------------------------------------------


class _InventionStatementLLM(DomainModel):
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = Field(min_length=1)
    evidence_type: EvidenceType = EvidenceType.EXPLICIT_TEXT


class PartName(DomainModel):
    """What the text calls one part: the foreign word it uses and the Turkish name it gives."""

    source_name: str = ""
    name: str = Field(min_length=1)
    reference_number: str | None = None


class InventionAnalysisLLMOutput(DomainModel):
    invention_title: str = Field(min_length=1)
    technical_field: str = Field(min_length=1)
    # Asked for first: the summary has to use these names.
    part_names: tuple[PartName, ...] = ()
    invention_summary: str = ""
    technical_problem: _InventionStatementLLM | None = None
    stated_limitations: tuple[_InventionStatementLLM, ...] = ()
    proposed_solution: _InventionStatementLLM | None = None
    operating_principle: _InventionStatementLLM | None = None
    system_architecture: _InventionStatementLLM | None = None
    main_components: tuple[str, ...] = ()
    inputs_and_outputs: tuple[str, ...] = ()
    operating_conditions: tuple[_InventionStatementLLM, ...] = ()
    technical_effects: tuple[_InventionStatementLLM, ...] = ()
    alternative_embodiments: tuple[_InventionStatementLLM, ...] = ()
    process_steps: tuple[_InventionStatementLLM, ...] = ()
    explicit_uncertainties: tuple[_InventionStatementLLM, ...] = ()


class InventionAnalysisArtifact(DomainModel):
    """Unverified, source-grounded whole-invention analysis artifact."""

    project_key: str = Field(min_length=1)
    invention_title: str = Field(min_length=1)
    technical_field: str = Field(min_length=1)
    summary: str = ""
    part_names: tuple[PartName, ...] = ()
    main_components: tuple[str, ...] = ()
    inputs_and_outputs: tuple[str, ...] = ()
    statements: tuple[GroundedStatement, ...] = ()
    is_verified: bool = False


def _supported_numbers(
    parts: tuple[PartName, ...], spans: tuple[SourceSpan, ...]
) -> tuple[PartName, ...]:
    """Drop a reference number that the text never writes in brackets."""
    text = " ".join(s.text for s in spans)
    written = {
        n.strip()
        for group in re.findall(r"\(([^)]*)\)", text)
        for n in re.split(r"[,;/]|\bve(?:ya)?\b", group)
    }
    return tuple(
        part
        if part.reference_number in written
        else part.model_copy(update={"reference_number": None})
        for part in parts
    )


def _joined_summary(statements: list[GroundedStatement]) -> str:
    """Summary made of the sources' own sentences when no model wrote one."""
    wanted = ("technical_problem", "operating_principle", "technical_effect")
    return " ".join(dict.fromkeys(s.text for kind in wanted for s in statements if s.kind == kind))


class InventionAnalysisAgent:
    """Understand the invention holistically with per-statement provenance (Section 6.1)."""

    AGENT_ID = "invention_analysis_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._prompt = load_prompt("invention_analysis")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="invention_analysis",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            mode="llm" if gateway is not None else "deterministic",
        )

    def _run_deterministic(
        self,
        *,
        project_key: str,
        title: str,
        technical_field: str,
        spans: tuple[SourceSpan, ...],
    ) -> InventionAnalysisArtifact:
        statements: list[GroundedStatement] = []
        components: list[str] = []
        idx = 0
        for sp in spans:
            txt = sp.text.strip()
            low = txt.lower()
            for m in re.finditer(r"([A-ZÇĞİÖŞÜa-zçğıöşü\s]{2,40})\(\s*(\d{1,4})\s*\)", txt):
                comp = m.group(1).strip().split(",")[-1].strip()
                if comp and comp not in components:
                    components.append(comp)
            kind = None
            if any(k in low for k in ("problem", "sorun", "dezavantaj", "kısıt")):
                kind = "technical_problem"
            elif any(k in low for k in ("etki", "avantaj", "kararlılık", "azalt")):
                kind = "technical_effect"
            elif any(k in low for k in ("alternatif", "yerine", "olabilir")):
                kind = "alternative_embodiment"
            elif any(k in low for k in ("henüz", "belirlenmemiştir", "belirsiz", "eksik")):
                kind = "uncertainty"
            elif any(k in low for k in ("çalışma", "adım", "iletir", "hesaplar", "ayarlar")):
                kind = "operating_principle"
            elif any(k in low for k in ("°c", "bar", "mm", "v dc", "koşul", "altında", "üzerinde")):
                kind = "operating_condition"
            if kind is not None:
                idx += 1
                statements.append(
                    GroundedStatement(
                        statement_id=f"inv-stmt-{idx}",
                        kind=kind,  # type: ignore[arg-type]
                        text=txt[:400],
                        evidence_type=EvidenceType.EXPLICIT_TEXT,
                        source_ids=(sp.source_id,),
                        span_ids=(sp.span_id,),
                        excerpt=txt[:240],
                        is_verified=False,
                    )
                )
        return InventionAnalysisArtifact(
            project_key=project_key,
            invention_title=title,
            technical_field=technical_field or "genel teknik alan",
            summary=_joined_summary(statements),
            main_components=tuple(components),
            statements=tuple(statements),
            is_verified=False,
        )

    def analyze(
        self,
        *,
        project_key: str,
        title: str,
        technical_field: str,
        spans: tuple[SourceSpan, ...],
        actor_id: str,
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[InventionAnalysisArtifact, AgentExecutionEnvelope]:
        if not spans:
            art = InventionAnalysisArtifact(
                project_key=project_key,
                invention_title=title,
                technical_field=technical_field or "genel",
            )
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=project_key,
                actor_id=actor_id,
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                status="waiting_for_input",
                warnings=("No parsed source spans available for invention analysis.",),
            )
            return art, env

        if self._role_config.mode == "deterministic" or self._gateway is None:
            art = self._run_deterministic(
                project_key=project_key,
                title=title,
                technical_field=technical_field,
                spans=spans,
            )
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=project_key,
                actor_id=actor_id,
                input_artifact_ids=tuple(dict.fromkeys(s.source_id for s in spans)),
                input_versions={"span_count": len(spans)},
                input_content_hashes=tuple(dict.fromkeys(s.excerpt_sha256 for s in spans))[:10],
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                output_artifact_ids=tuple(st.statement_id for st in art.statements),
                status="completed",
            )
            return art, env

        span_by_id = {sp.span_id: sp for sp in spans}
        document = NumberedText(spans)
        req = LLMRequest(
            prompt_version=self._role_config.prompt_version,
            system_prompt=self._prompt.text,
            user_prompt=document.text,
            output_schema_name="InventionAnalysisLLMOutput",
            max_output_tokens=self._role_config.max_output_tokens,
            temperature=self._role_config.temperature,
            seed=self._role_config.seed,
        )
        parsed, raw = self._gateway.invoke_structured(
            provider_key=self._provider_key,
            request=req,
            response_model=InventionAnalysisLLMOutput,
            actor_id=actor_id,
            project_key=project_key,
            classification=classification,
            explicit_external_authorization=explicit_external_authorization,
        )

        statements: list[GroundedStatement] = []
        counter = 0

        def _add(kind: str, item: _InventionStatementLLM | None) -> None:
            nonlocal counter
            if item is None:
                return
            known = tuple(sid for sid in document.ids(item.span_ids) if sid in span_by_id)
            if not known:
                return  # An invented paragraph id supports nothing.
            counter += 1
            first_sp = span_by_id[known[0]]
            statements.append(
                GroundedStatement(
                    statement_id=f"inv-stmt-{counter}",
                    kind=kind,  # type: ignore[arg-type]
                    text=item.text,
                    evidence_type=item.evidence_type,
                    source_ids=tuple(dict.fromkeys(span_by_id[s].source_id for s in known)),
                    span_ids=known,
                    excerpt=first_sp.text[:240],
                    is_verified=False,
                )
            )

        _add("technical_problem", parsed.technical_problem)
        for it in parsed.stated_limitations:
            _add("limitation", it)
        _add("proposed_solution", parsed.proposed_solution)
        _add("operating_principle", parsed.operating_principle)
        _add("architecture", parsed.system_architecture)
        for it in parsed.operating_conditions:
            _add("operating_condition", it)
        for it in parsed.technical_effects:
            _add("technical_effect", it)
        for it in parsed.alternative_embodiments:
            _add("alternative_embodiment", it)
        for it in parsed.process_steps:
            _add("process_step", it)
        for it in parsed.explicit_uncertainties:
            _add("uncertainty", it)

        art = InventionAnalysisArtifact(
            project_key=project_key,
            invention_title=parsed.invention_title,
            technical_field=parsed.technical_field,
            part_names=_supported_numbers(parsed.part_names, spans),
            summary=parsed.invention_summary.strip() or _joined_summary(statements),
            main_components=parsed.main_components,
            inputs_and_outputs=parsed.inputs_and_outputs,
            statements=tuple(statements),
            is_verified=False,
        )
        spec = self._gateway._registry.resolve(self._provider_key).spec
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=project_key,
            actor_id=actor_id,
            input_artifact_ids=tuple(dict.fromkeys(s.source_id for s in spans)),
            input_versions={"span_count": len(spans)},
            input_content_hashes=tuple(dict.fromkeys(s.excerpt_sha256 for s in spans))[:10],
            provider_id=raw.provider_id,
            model_id=raw.model_id,
            actual_provider=raw.actual_provider,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=locality_to_execution_source(spec.locality),
            output_artifact_ids=tuple(st.statement_id for st in art.statements),
            status="completed",
        )
        return art, env


# ---------------------------------------------------------------------------
# 6.2 Visual Analysis Agent (analyzes ALL current figures, never silently skips)
# ---------------------------------------------------------------------------


class VisualAnalysisAgent:
    """Process ALL current visual sources via VisualAnalysisService (Section 6.2)."""

    AGENT_ID = "visual_analysis_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        visual_service: VisualAnalysisService,
        *,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._service = visual_service
        self._prompt = load_prompt("visual_analysis")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="visual_analysis",
            prompt_version=self._prompt.label,
            requires_vision=True,
        )

    def analyze_figure(self, **request: Any) -> VisualDrawingAnalysis:
        """Analyze one registered figure; a model failure reaches the caller unchanged."""
        return self._service.analyze_drawing(**request)

    def analyze_all_figures(
        self,
        *,
        project_key: str,
        visual_sources: tuple[tuple[RegisteredProjectSource, str], ...],  # (source, figure_number)
        known_elements: tuple[dict[str, Any], ...] = (),
        actor_id: str,
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[tuple[VisualDrawingAnalysis, ...], AgentExecutionEnvelope]:
        if not visual_sources:
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=project_key,
                actor_id=actor_id,
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                status="not_applicable",
                warnings=("No visual drawing sources uploaded; visual analysis not_applicable.",),
            )
            return (), env

        analyses: list[VisualDrawingAnalysis] = []
        warnings: list[str] = []
        try:
            for src, fig_num in visual_sources:
                res = self._service.analyze_drawing(
                    project_key=project_key,
                    actor_id=actor_id,
                    classification=classification,
                    source_id=src.source_id,
                    source_sha256=src.sha256,
                    file_name=src.file_name,
                    storage_ref=src.storage_ref,
                    source_version=src.version,
                    figure_number=fig_num,
                    known_elements=known_elements,
                )
                analyses.append(res)
        except ModelError as exc:
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=project_key,
                actor_id=actor_id,
                input_artifact_ids=tuple(src.source_id for src, _ in visual_sources),
                input_content_hashes=tuple(src.sha256 for src, _ in visual_sources),
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="external_model",
                status="blocked",
                warnings=(f"Visual model unavailable or incompatible: {exc}",),
            )
            return tuple(analyses), env

        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=project_key,
            actor_id=actor_id,
            input_artifact_ids=tuple(src.source_id for src, _ in visual_sources),
            input_versions={src.source_id: src.version for src, _ in visual_sources},
            input_content_hashes=tuple(src.sha256 for src, _ in visual_sources),
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source="external_model",
            output_artifact_ids=tuple(f"{a.source_id}:fig:{a.figure_number}" for a in analyses),
            warnings=tuple(warnings),
            status="completed",
        )
        return tuple(analyses), env


# ---------------------------------------------------------------------------
# 6.4 Reconciliation & Missing Information Agent
# ---------------------------------------------------------------------------


class _SemanticGapItem(DomainModel):
    question_key: str = Field(min_length=1)
    related_element_id: str | None = None
    priority: str = "medium"
    question_text: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    blocks_next_stage: bool = False


class SemanticReconciliationLLMOutput(DomainModel):
    additional_questions: tuple[_SemanticGapItem, ...] = ()
    ambiguity_notes: tuple[str, ...] = ()


class ReconciliationAndMissingInfoAgent:
    """Deterministic reconciliation + bounded semantic ambiguity/gap detection (Section 6.4)."""

    AGENT_ID = "reconciliation_missing_info_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._q_service = MissingInfoQuestionService()
        self._prompt = load_prompt("reconciliation")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="reconciliation_missing_info",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            mode="deterministic" if gateway is None else "llm",
        )

    def run(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str,
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[
        tuple[ReconciliationIssue, ...],
        tuple[MissingInfoQuestion, ...],
        bool,
        AgentExecutionEnvelope,
    ]:
        issues = reconcile_knowledge(snapshot.elements, snapshot.propositions)
        asks_with_model = self._role_config.mode == "llm" and self._gateway is not None
        questions = list(
            self._q_service.generate_questions(
                snapshot=snapshot, issues=issues, ask_from_templates=not asks_with_model
            )
        )
        seen_keys = {q.question_key for q in questions}
        exec_source = "deterministic"
        model_id = None
        provider_id = None

        if self._role_config.mode == "llm" and self._gateway is not None:
            payload = {
                "title": snapshot.title,
                "elements": [
                    {
                        "id": e.element_id,
                        "name": e.canonical_name,
                        "refs": list(e.reference_numbers),
                        "function": e.technical_function,
                        "props": [f"{p.name}={p.value}" for p in e.properties],
                    }
                    for e in snapshot.elements
                ],
                "propositions": [
                    {
                        "id": p.proposition_id,
                        "subject": p.subject_element_id,
                        "predicate": p.predicate,
                        "object": p.object_value,
                        "target": p.target_element_id,
                    }
                    for p in snapshot.propositions
                ],
                "deterministic_issue_count": len(issues),
            }
            req = LLMRequest(
                prompt_version=self._role_config.prompt_version,
                system_prompt=self._prompt.text,
                user_prompt=json.dumps(payload, ensure_ascii=False),
                output_schema_name="SemanticReconciliationLLMOutput",
                max_output_tokens=self._role_config.max_output_tokens,
                temperature=self._role_config.temperature,
                seed=self._role_config.seed,
            )
            parsed, raw = self._gateway.invoke_structured(
                provider_key=self._provider_key,
                request=req,
                response_model=SemanticReconciliationLLMOutput,
                actor_id=actor_id,
                project_key=snapshot.project_key,
                classification=classification,
                explicit_external_authorization=explicit_external_authorization,
            )
            spec = self._gateway._registry.resolve(self._provider_key).spec
            exec_source = locality_to_execution_source(spec.locality)
            model_id = raw.model_id
            provider_id = raw.provider_id
            for item in parsed.additional_questions:
                if item.question_key in seen_keys:
                    continue
                seen_keys.add(item.question_key)
                prio = (
                    item.priority
                    if item.priority in ("critical", "high", "medium", "low")
                    else "medium"
                )
                questions.append(
                    MissingInfoQuestion(
                        question_key=item.question_key,
                        priority=prio,  # type: ignore[arg-type]
                        question_text=item.question_text,
                        rationale=item.rationale,
                        element_id=item.related_element_id,
                    )
                )

        has_blocking = any(q.priority in ("critical", "high") for q in questions)
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={"analysis_version": snapshot.version_number},
            provider_id=provider_id,
            model_id=model_id,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=exec_source,  # type: ignore[arg-type]
            output_artifact_ids=tuple(q.question_key for q in questions),
            status="waiting_for_expert" if has_blocking else "completed",
        )
        return tuple(issues), tuple(questions), has_blocking, env
