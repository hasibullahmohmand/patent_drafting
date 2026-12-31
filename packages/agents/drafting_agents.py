"""Drafting & review agents: Strategy, ClaimGen, Paraphrase, Spec, Critic (6.9–6.13)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from packages.agents.claim_planning import (
    ClaimGenerationLLMOutput,
    ClaimMaterial,
    ClaimPlanLLMOutput,
    ask_until_right,
    claims_to_write,
    plan_fingerprint,
    plan_problems,
    plan_to_strategy,
    report_findings,
    wording_problems,
)
from packages.agents.contracts import (
    AgentExecutionEnvelope,
    AgentRoleConfig,
    locality_to_execution_source,
)
from packages.agents.extraction import FigureInput
from packages.agents.specification_writing import SpecificationWriter
from packages.documents.parsing import SourceSpan, VisualDrawingAnalysis
from packages.domain.base import DomainModel
from packages.drafting.claims import (
    ClaimDraft,
    ModularClaimAssembler,
    ProtectionStrategy,
    ProtectionStrategyAlternative,
    generate_strategy_alternatives,
    replace_module_text,
)
from packages.drafting.prior_art import PriorArtComparisonReport
from packages.drafting.specification import (
    PatentSpecificationDraft,
    PatentSpecificationGenerator,
)
from packages.governance.security import DataClassification
from packages.knowledge.representation import (
    TechnicalKnowledgeSnapshot,
)
from packages.models.errors import ModelError, reason_for_expert
from packages.models.llm_gateway import LLMGateway, LLMRequest, LLMResponse
from packages.prompts import load_prompt
from packages.validation.claim_validator import (
    ClaimCriticService,
    CriticOutput,
    DeterministicClaimValidator,
)

# One writing and one correction of the claims that broke a rule.
_WRITING_ROUNDS = 2
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NEGATION_TOKENS = (
    "değil",
    "olmayan",
    "yoktur",
    "içermez",
    "ölçmez",
    "açmaz",
    "kapatmaz",
    "not ",
    "without ",
)
_MANDATORY_TOKENS = ("zorunlu", "mutlaka", "must", "shall", "gereklidir")
_OPTIONAL_TOKENS = ("olabilir", "tercihen", "opsiyonel", "may", "optionally", "alternatif")


# ---------------------------------------------------------------------------
# 6.9 Protection Strategy Agent
# ---------------------------------------------------------------------------


class StrategyProposal(DomainModel):
    """The strategies on offer, with what the expert should know about them."""

    alternatives: tuple[ProtectionStrategyAlternative, ...] = ()
    notes: tuple[str, ...] = ()
    # Tells an unchanged plan from an outdated one; empty when no model wrote a plan.
    plan_fingerprint: str = ""


class ProtectionStrategyAgent:
    """Propose what each claim protects, strictly separated from technical facts (6.9).

    With a model the proposal is one plan made after reading the whole documents. Without one,
    or when the model gives no usable plan, fixed rules offer simple alternatives.
    """

    AGENT_ID = "protection_strategy_agent"
    AGENT_VERSION = "2.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._prompt = load_prompt("claim_planning")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="claim_planning",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            mode="llm" if gateway is not None else "deterministic",
        )

    @property
    def plans_with_model(self) -> bool:
        return self._gateway is not None and self._role_config.mode != "deterministic"

    def _material(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        terms: Mapping[str, str] | None,
        documents: Sequence[SourceSpan],
        report: Mapping[str, Any] | None,
    ) -> ClaimMaterial:
        return ClaimMaterial(snapshot, terms=terms, documents=documents, report=report)

    def current_fingerprint(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        *,
        terms: Mapping[str, str] | None = None,
        documents: Sequence[SourceSpan] = (),
        research_report_conclusions: Mapping[str, Any] | None = None,
    ) -> str:
        if not self.plans_with_model:
            return ""
        return plan_fingerprint(
            self._material(snapshot, terms, documents, research_report_conclusions),
            self._prompt.label,
            self._provider_key,
        )

    def propose_alternatives(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        prior_art_reports: tuple[PriorArtComparisonReport, ...] = (),
        research_report_conclusions: dict[str, Any] | None = None,
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
    ) -> tuple[tuple[ProtectionStrategyAlternative, ...], AgentExecutionEnvelope]:
        """Alternatives by fixed rules; needs no model."""
        proposal, env = self.propose(
            snapshot=snapshot,
            prior_art_reports=prior_art_reports,
            research_report_conclusions=research_report_conclusions,
            actor_id=actor_id,
            classification=classification,
            ask_model=False,
        )
        return proposal.alternatives, env

    def propose(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        terms: Mapping[str, str] | None = None,
        documents: Sequence[SourceSpan] = (),
        prior_art_reports: tuple[PriorArtComparisonReport, ...] = (),
        research_report_conclusions: dict[str, Any] | None = None,
        feedback: str = "",
        previous: ProtectionStrategyAlternative | None = None,
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
        ask_model: bool = True,
        explicit_external_authorization: bool = False,
    ) -> tuple[StrategyProposal, AgentExecutionEnvelope]:
        response: LLMResponse | None = None
        notes: tuple[str, ...] = ()
        material = self._material(snapshot, terms, documents, research_report_conclusions)
        if not material.elements:
            return StrategyProposal(), self._envelope(
                snapshot,
                actor_id,
                classification,
                status="waiting_for_expert",
                warnings=("No approved eligible technical elements for protection strategy.",),
            )
        if ask_model and self.plans_with_model:
            more: dict[str, Any] = {}
            found = report_findings(research_report_conclusions or {})
            if found:
                more["rapor_sonuçları"] = found
            if previous is not None and feedback.strip():
                more["şimdiki_plan"] = claims_to_write(previous.targets, material)
            question = material.request(**more)
            if feedback.strip():
                question += f"\n\nUzman geri bildirimi: {feedback.strip()}"

            def _ask(correction: str) -> ClaimPlanLLMOutput:
                nonlocal response
                assert self._gateway is not None
                parsed, response = self._gateway.invoke_structured(
                    provider_key=self._provider_key,
                    request=LLMRequest(
                        prompt_version=self._role_config.prompt_version,
                        system_prompt=self._prompt.text,
                        user_prompt=f"{question}\n\n{correction}".strip(),
                        output_schema_name="ClaimPlanLLMOutput",
                        max_output_tokens=self._role_config.max_output_tokens,
                        temperature=self._role_config.temperature,
                        seed=self._role_config.seed,
                    ),
                    response_model=ClaimPlanLLMOutput,
                    actor_id=actor_id,
                    project_key=snapshot.project_key,
                    classification=classification,
                    explicit_external_authorization=explicit_external_authorization,
                )
                return parsed

            try:
                plan, _left = ask_until_right(_ask, lambda p: plan_problems(p, material))
                strategy, notes = plan_to_strategy(plan, material)
            except ModelError as error:
                strategy = None
                notes = (f"İstem planı yazılamadı: {reason_for_expert(error)}.",)
            if strategy is not None:
                proposal = StrategyProposal(
                    alternatives=(strategy,),
                    notes=notes,
                    plan_fingerprint=self.current_fingerprint(
                        snapshot,
                        terms=terms,
                        documents=documents,
                        research_report_conclusions=research_report_conclusions,
                    ),
                )
                return proposal, self._envelope(
                    snapshot,
                    actor_id,
                    classification,
                    response=response,
                    outputs=(strategy.alternative_id,),
                    warnings=notes,
                )
            notes = (
                *notes,
                "Aşağıdaki seçenekler sabit kurallarla hazırlandı; istem planı için bu adımı "
                "yeniden çalıştırın.",
            )

        targets = tuple(
            t
            for r in prior_art_reports
            if r.status == "approved"
            for t in r.to_protection_targets()
        )
        alternatives = generate_strategy_alternatives(
            snapshot=snapshot,
            prior_art_targets=targets,
            research_report_conclusions=research_report_conclusions,
        )
        return StrategyProposal(alternatives=alternatives, notes=notes), self._envelope(
            snapshot,
            actor_id,
            classification,
            response=response,
            outputs=tuple(a.alternative_id for a in alternatives),
            warnings=notes,
            prior_art_count=len(prior_art_reports),
        )

    def _envelope(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str,
        classification: DataClassification,
        *,
        response: LLMResponse | None = None,
        outputs: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        status: str = "completed",
        prior_art_count: int = 0,
    ) -> AgentExecutionEnvelope:
        source = "deterministic"
        if response is not None and self._gateway is not None:
            source = locality_to_execution_source(
                self._gateway._registry.resolve(self._provider_key).spec.locality
            )
        return AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={
                "analysis_version": snapshot.version_number,
                "prior_art_count": prior_art_count,
            },
            provider_id=response.provider_id if response else None,
            model_id=response.model_id if response else None,
            actual_provider=response.actual_provider if response else None,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=source,  # type: ignore[arg-type]
            output_artifact_ids=outputs,
            warnings=warnings,
            status=status,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 6.10 Claim Generation Agent (Semantic LLM proposals + Deterministic Assembler)
# ---------------------------------------------------------------------------


class ClaimGenerationAgent:
    """Word the approved claims; numbers, dependencies and legal form stay in code (6.10)."""

    AGENT_ID = "claim_generation_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        assembler: ModularClaimAssembler | None = None,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._assembler = assembler or ModularClaimAssembler()
        self._validator = DeterministicClaimValidator()
        self._prompt = load_prompt("claim_generation")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="claim_generation",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            mode="llm" if gateway is not None else "deterministic",
        )

    def generate(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        strategy: ProtectionStrategy,
        terminology_map: dict[str, str] | None = None,
        documents: Sequence[SourceSpan] = (),
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[ClaimDraft, AgentExecutionEnvelope]:
        # Always build the authoritative deterministic DAG & numbering baseline first
        base_draft = self._assembler.assemble(
            snapshot=snapshot,
            strategy=strategy,
            terminology_map=terminology_map,
        )
        if self._role_config.mode == "deterministic" or self._gateway is None:
            val = self._validator.validate(
                draft=base_draft,
                snapshot=snapshot,
                strategy=strategy,
                approved_terms=terminology_map,
            )
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=snapshot.project_key,
                actor_id=actor_id,
                input_versions={
                    "analysis_version": snapshot.version_number,
                    "strategy_version": strategy.version_number,
                },
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                output_artifact_ids=tuple(c.claim_id for c in base_draft.claims),
                output_version=base_draft.version_number,
                validation_findings=tuple(i.rule_id for i in val.issues),
                status="completed" if val.passed else "failed",
            )
            return base_draft, env

        material = ClaimMaterial(snapshot, terms=terminology_map, documents=documents)
        by_id = {t.target_id: t for t in strategy.targets}
        entries = claims_to_write(strategy.targets, material)
        target_of = {
            e["claim_id"]: t for e, t in zip(entries, strategy.targets, strict=True)
        }
        question = material.request(istemler=entries)
        raw: LLMResponse | None = None
        findings: list[str] = []
        texts: dict[str, str] = {}
        # A method claim consists of its verified steps; there is nothing to word.
        waiting = {i: "" for i, t in target_of.items() if not t.process_steps}
        for _round in range(_WRITING_ROUNDS):
            if not waiting:
                break
            again = "\n".join(f"- {i}: {why}" for i, why in waiting.items() if why)
            prompt = question
            if again:
                prompt += (
                    "\n\nBu istemlerin önceki hâli kurala uymadı. Yalnızca bunları yeniden "
                    f"yaz:\n{again}"
                )
            try:
                parsed, raw = self._gateway.invoke_structured(
                    provider_key=self._provider_key,
                    request=LLMRequest(
                        prompt_version=self._role_config.prompt_version,
                        system_prompt=self._prompt.text,
                        user_prompt=prompt,
                        output_schema_name="ClaimGenerationLLMOutput",
                        max_output_tokens=self._role_config.max_output_tokens,
                        temperature=self._role_config.temperature,
                        seed=self._role_config.seed,
                    ),
                    response_model=ClaimGenerationLLMOutput,
                    actor_id=actor_id,
                    project_key=snapshot.project_key,
                    classification=classification,
                    explicit_external_authorization=explicit_external_authorization,
                )
            except ModelError as error:
                if raw is None:
                    raise
                findings.append(f"REPAIR_FAILED:{reason_for_expert(error)}")
                break
            written = {c.claim_id: c.text for c in parsed.claims}
            for claim_id in list(waiting):
                text = written.get(claim_id, "")
                target = target_of[claim_id]
                wrong = (
                    wording_problems(text, target, by_id, material)
                    if text
                    else ["yazılmamış"]
                )
                if wrong:
                    waiting[claim_id] = "; ".join(wrong) + (f". Metin: {text}" if text else "")
                else:
                    texts[target.target_id] = material.render(text)
                    del waiting[claim_id]
        findings.extend(f"WORDING_NOT_USED:{i}:{why}" for i, why in waiting.items())

        subject_titles = {c.claim_id: c.subject or snapshot.title for c in base_draft.claims}
        enriched_draft = base_draft
        for claim in base_draft.claims:
            for module in claim.modules:
                text = " ".join(texts[t] for t in module.target_ids if t in texts)
                if not text:
                    continue
                enriched_draft = replace_module_text(
                    enriched_draft,
                    claim_id=claim.claim_id,
                    module_id=module.module_id,
                    new_text=text,
                    title=subject_titles[claim.claim_id],
                    generated=True,
                )
        enriched_draft = enriched_draft.model_copy(update={"status": base_draft.status})
        val = self._validator.validate(
            draft=enriched_draft,
            snapshot=snapshot,
            strategy=strategy,
            approved_terms=terminology_map,
        )
        all_findings = (*tuple(i.rule_id for i in val.issues), *findings)
        spec = self._gateway._registry.resolve(self._provider_key).spec
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={
                "analysis_version": snapshot.version_number,
                "strategy_version": strategy.version_number,
            },
            provider_id=raw.provider_id if raw else None,
            model_id=raw.model_id if raw else None,
            actual_provider=raw.actual_provider if raw else None,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=locality_to_execution_source(spec.locality),
            output_artifact_ids=tuple(c.claim_id for c in enriched_draft.claims),
            output_version=enriched_draft.version_number,
            warnings=tuple(findings),
            validation_findings=all_findings,
            status="completed" if val.passed else "failed",
        )
        return enriched_draft, env


# ---------------------------------------------------------------------------
# 6.11 Paraphrase Agent (Independent conditional agent with drift detection)
# ---------------------------------------------------------------------------


class ParaphraseLLMOutput(DomainModel):
    proposed_text: str = Field(min_length=1)
    detected_changes: tuple[str, ...] = ()


class ParaphraseResult(DomainModel):
    """Candidate paraphrase result — NEVER overwrites the original approved artifact."""

    artifact_kind: Literal[
        "claim_module", "element_definition", "specification_paragraph", "specification_section"
    ]
    artifact_id: str = Field(min_length=1)
    original_version: int = Field(default=1, ge=1)
    original_text: str = Field(min_length=1)
    proposed_text: str = Field(min_length=1)
    preserved_element_ids: tuple[str, ...] = ()
    preserved_evidence_ids: tuple[str, ...] = ()
    detected_changes: tuple[str, ...] = ()
    drift_warnings: tuple[str, ...] = ()
    passed_invariant_check: bool = True
    requires_critic_or_expert_review: bool = False


class ParaphraseAgent:
    """Alternative technical wording without semantic or protection-scope drift (Section 6.11)."""

    AGENT_ID = "paraphrase_agent"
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
        self._prompt = load_prompt("paraphrase")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="paraphrase",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            mode="llm" if gateway is not None else "deterministic",
        )

    @staticmethod
    def check_semantic_invariants(
        *,
        original_text: str,
        proposed_text: str,
        required_terms: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        """Deterministic invariant checks: numbers, negation, modality, required terms."""
        warnings: list[str] = []
        orig_nums = set(_NUM_RE.findall(original_text))
        prop_nums = set(_NUM_RE.findall(proposed_text))
        if orig_nums != prop_nums:
            warnings.append(
                f"NUMERIC_DRIFT: original={sorted(orig_nums)} vs proposed={sorted(prop_nums)}"
            )

        orig_low = original_text.lower()
        prop_low = proposed_text.lower()
        orig_neg = any(t in orig_low for t in _NEGATION_TOKENS)
        prop_neg = any(t in prop_low for t in _NEGATION_TOKENS)
        if orig_neg != prop_neg:
            warnings.append("NEGATION_POLARITY_DRIFT")

        orig_opt = any(t in orig_low for t in _OPTIONAL_TOKENS)
        prop_mand = any(t in prop_low for t in _MANDATORY_TOKENS)
        orig_mand = any(t in orig_low for t in _MANDATORY_TOKENS)
        if orig_opt and prop_mand and not orig_mand:
            warnings.append("MODALITY_DRIFT: optional wording turned mandatory")

        for term in required_terms:
            t_clean = term.strip().lower()
            if len(t_clean) >= 3 and t_clean not in prop_low:
                warnings.append(f"MISSING_REQUIRED_TERM:{term}")

        return tuple(warnings)

    def paraphrase(
        self,
        *,
        project_key: str,
        artifact_kind: Literal[
            "claim_module",
            "element_definition",
            "specification_paragraph",
            "specification_section",
        ],
        artifact_id: str,
        original_text: str,
        original_version: int = 1,
        element_ids: tuple[str, ...] = (),
        evidence_ids: tuple[str, ...] = (),
        required_terms: tuple[str, ...] = (),
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[ParaphraseResult, AgentExecutionEnvelope]:
        proposed = original_text
        changes: tuple[str, ...] = ()
        provider_id = None
        model_id = None
        actual_provider = None
        exec_source = "deterministic"

        if self._role_config.mode == "llm" and self._gateway is not None:
            req = LLMRequest(
                prompt_version=self._role_config.prompt_version,
                system_prompt=self._prompt.text,
                user_prompt=json.dumps(
                    {
                        "artifact_kind": artifact_kind,
                        "original_text": original_text,
                        "required_terms": list(required_terms),
                    },
                    ensure_ascii=False,
                ),
                output_schema_name="ParaphraseLLMOutput",
                max_output_tokens=self._role_config.max_output_tokens,
                temperature=self._role_config.temperature,
                seed=self._role_config.seed,
            )
            parsed, raw = self._gateway.invoke_structured(
                provider_key=self._provider_key,
                request=req,
                response_model=ParaphraseLLMOutput,
                actor_id=actor_id,
                project_key=project_key,
                classification=classification,
                explicit_external_authorization=explicit_external_authorization,
            )
            proposed = parsed.proposed_text.strip()
            changes = parsed.detected_changes
            spec = self._gateway._registry.resolve(self._provider_key).spec
            exec_source = locality_to_execution_source(spec.locality)
            provider_id = raw.provider_id
            model_id = raw.model_id
            actual_provider = raw.actual_provider

        drift_warnings = self.check_semantic_invariants(
            original_text=original_text,
            proposed_text=proposed,
            required_terms=required_terms,
        )
        passed = len(drift_warnings) == 0
        res = ParaphraseResult(
            artifact_kind=artifact_kind,
            artifact_id=artifact_id,
            original_version=original_version,
            original_text=original_text,
            proposed_text=proposed,
            preserved_element_ids=element_ids,
            preserved_evidence_ids=evidence_ids,
            detected_changes=changes,
            drift_warnings=drift_warnings,
            passed_invariant_check=passed,
            requires_critic_or_expert_review=(not passed or proposed != original_text),
        )
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=project_key,
            actor_id=actor_id,
            input_artifact_ids=(artifact_id,),
            input_versions={"original_version": original_version},
            provider_id=provider_id,
            model_id=model_id,
            actual_provider=actual_provider,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=exec_source,  # type: ignore[arg-type]
            output_artifact_ids=(f"paraphrase:{artifact_id}",),
            warnings=drift_warnings,
            validation_findings=drift_warnings,
            status="completed" if passed else "waiting_for_expert",
        )
        return res, env


# ---------------------------------------------------------------------------
# 6.12 Specification Agent (Grounded semantic drafting + 12-section baseline)
# ---------------------------------------------------------------------------


class SpecificationAgent:
    """Generate evidence-grounded 12-section patent specification drafts (Section 6.12)."""

    AGENT_ID = "specification_agent"
    AGENT_VERSION = "2.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        generator: PatentSpecificationGenerator | None = None,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._generator = generator or PatentSpecificationGenerator()
        self._prompt = load_prompt("specification")
        self._body_prompt = load_prompt("specification_body")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="specification_drafting",
            prompt_version=f"{self._prompt.label}+{self._body_prompt.label}",
            provider_key=provider_key,
            mode="deterministic" if gateway is None else "llm",
            max_output_tokens=16_000,
        )

    @property
    def sees_figures(self) -> bool:
        return self._gateway is not None and self._gateway.supports_vision(self._provider_key)

    def draft(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        claim_draft: ClaimDraft,
        terminology_map: dict[str, str] | None = None,
        prior_art_reports: tuple[PriorArtComparisonReport, ...] = (),
        visual_analyses: tuple[VisualDrawingAnalysis, ...] = (),
        jurisdiction: Literal["TR-SMK", "EP-EPC", "USPTO"] = "TR-SMK",
        documents: Sequence[SourceSpan] = (),
        prior_documents: Sequence[SourceSpan] = (),
        figures: Sequence[FigureInput] = (),
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> tuple[PatentSpecificationDraft, AgentExecutionEnvelope]:
        base_spec = self._generator.generate(
            snapshot=snapshot,
            claim_draft=claim_draft,
            terminology_map=terminology_map,
            prior_art_reports=prior_art_reports,
            visual_analyses=visual_analyses,
            jurisdiction=jurisdiction,
        )
        if self._role_config.mode == "deterministic" or self._gateway is None:
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=snapshot.project_key,
                actor_id=actor_id,
                input_versions={
                    "analysis_version": snapshot.version_number,
                    "claim_draft_version": claim_draft.version_number,
                },
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                output_artifact_ids=tuple(s.section_key for s in base_spec.sections),
                output_version=base_spec.version_number,
                status="completed",
            )
            return base_spec, env

        writer = SpecificationWriter(
            ClaimMaterial(
                snapshot, terms=terminology_map, documents=(*documents, *prior_documents)
            ),
            claim_draft,
            prior_spans=prior_documents,
            figures=figures if self.sees_figures else (),
        )
        raw: LLMResponse | None = None
        failures: list[str] = []

        def _ask(
            part: str,
            question: str,
            model: type[DomainModel],
            shown: tuple[FigureInput, ...],
        ) -> Any:
            nonlocal raw
            assert self._gateway is not None
            prompt = self._prompt if part == "intro" else self._body_prompt
            try:
                parsed, raw = self._gateway.invoke_structured(
                    provider_key=self._provider_key,
                    request=LLMRequest(
                        prompt_version=prompt.label,
                        system_prompt=prompt.text,
                        user_prompt=question,
                        output_schema_name=model.__name__,
                        images=tuple(f.attachment for f in shown),
                        max_output_tokens=self._role_config.max_output_tokens,
                        temperature=self._role_config.temperature,
                        seed=self._role_config.seed,
                    ),
                    response_model=model,
                    actor_id=actor_id,
                    project_key=snapshot.project_key,
                    classification=classification,
                    explicit_external_authorization=explicit_external_authorization,
                )
            except ModelError as error:
                failures.append(reason_for_expert(error))
                return None
            return parsed

        refined = writer.write(_ask, base_spec)
        if raw is None:
            # Nothing at all was written: the expert must not take the fixed text for a draft.
            raise ModelError(f"Tarifname yazılamadı: {'; '.join(dict.fromkeys(failures))}.")
        spec = self._gateway._registry.resolve(self._provider_key).spec
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={
                "analysis_version": snapshot.version_number,
                "claim_draft_version": claim_draft.version_number,
            },
            provider_id=raw.provider_id,
            model_id=raw.model_id,
            actual_provider=raw.actual_provider,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=locality_to_execution_source(spec.locality),
            output_artifact_ids=tuple(s.section_key for s in refined.sections),
            output_version=refined.version_number,
            warnings=tuple(dict.fromkeys(failures)),
            status="completed",
        )
        return refined, env


# ---------------------------------------------------------------------------
# 6.13 Critic Agent (Workflow-integrated advisory critic — NOT Eval Judge)
# ---------------------------------------------------------------------------


class StructuredCriticFinding(DomainModel):
    """Expanded structured finding linking artifact, severity, upstream stage & expert action."""

    finding_id: str = Field(min_length=1)
    affected_artifact: Literal["claim_draft", "specification", "paraphrase", "technical_analysis"]
    affected_version: int = Field(default=1, ge=1)
    affected_target_id: str = Field(min_length=1)
    severity: Literal["error", "warning", "info"] = "warning"
    violated_requirement: str = Field(min_length=1)
    evidence: str = ""
    rationale: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    responsible_upstream_stage: str = "claim_generation"
    requires_expert_intervention: bool = False
    can_override_deterministic_validator: bool = False  # Hard invariant: NEVER True


_CRITIC_STAGE = {
    "unsupported_feature": "expert_technical_review",
    "semantic_drift": "claim_generation",
    "ambiguity": "claim_generation",
    "terminology_mismatch": "terminology_review",
    "strategy_alignment": "protection_strategy_review",
}


class CriticAgent:
    """Workflow-integrated advisory Critic Agent wrapping ClaimCriticService (Section 6.13)."""

    AGENT_ID = "critic_agent"
    AGENT_VERSION = "1.0"

    def __init__(
        self,
        critic_service: ClaimCriticService,
        *,
        role_config: AgentRoleConfig | None = None,
    ) -> None:
        self._service = critic_service
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="claim_critic",
            prompt_version="1.0",
            provider_key=critic_service._provider_key,
        )

    def review_claims(
        self,
        *,
        draft: ClaimDraft,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str,
        strategy: ProtectionStrategy | None = None,
        critic_output: CriticOutput | None = None,
        classification: DataClassification = DataClassification.INTERNAL,
    ) -> tuple[tuple[StructuredCriticFinding, ...], AgentExecutionEnvelope]:
        """Structure the critic's advice; reuse `critic_output` instead of asking twice."""
        critic_out = critic_output or self._service.critique(
            draft=draft,
            snapshot=snapshot,
            strategy=strategy,
            actor_id=actor_id,
            classification=classification,
        )
        structured: list[StructuredCriticFinding] = []
        for idx, f in enumerate(critic_out.suggestions, start=1):
            serious = f.category in ("unsupported_feature", "semantic_drift")
            structured.append(
                StructuredCriticFinding(
                    finding_id=f"crit-{draft.version_number}-{idx}",
                    affected_artifact="claim_draft",
                    affected_version=draft.version_number,
                    affected_target_id=f.claim_id,
                    severity="error" if serious else "warning",
                    violated_requirement=f.category,
                    evidence=", ".join(f.evidence_refs),
                    rationale=f.rationale or f.suggestion,
                    suggested_action=f.suggestion,
                    responsible_upstream_stage=_CRITIC_STAGE[f.category],
                    requires_expert_intervention=serious,
                )
            )
        has_blocking = any(x.severity == "error" for x in structured)
        env = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_versions={
                "analysis_version": snapshot.version_number,
                "claim_draft_version": draft.version_number,
            },
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=locality_to_execution_source(
                self._service._gateway._registry.resolve(
                    self._service._provider_key
                ).spec.locality
            ),
            output_artifact_ids=tuple(x.finding_id for x in structured),
            validation_findings=tuple(x.finding_id for x in structured),
            status="waiting_for_expert" if has_blocking else "completed",
        )
        return tuple(structured), env
