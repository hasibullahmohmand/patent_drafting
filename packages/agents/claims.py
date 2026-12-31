"""Phase 5 agents for evidence-grounded Turkish patent claim generation (İstemler)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import time
from typing import Any, Callable, Literal, Mapping, Sequence
import uuid

from packages.agents.knowledge_aggregation import (
    StructuredOutputIncompatibleError,
    _aggregate_call_telemetry,
    _collect_call_records_owner,
    _emit_agent_event,
    check_structured_output_compatibility,
)
from packages.domain.claims import (
    CLAIM_FEATURE_ANALYSIS_SCHEMA_VERSION,
    CLAIM_PLAN_SCHEMA_VERSION,
    ClaimDependencyGraph,
    ClaimDraftingLLMOutput,
    ClaimFeatureAnalysisLLMOutput,
    ClaimFeatureAnalysisResult,
    ClaimGenerationInput,
    ClaimGenerationResult,
    ClaimPlan,
    ClaimPlanLLMOutput,
    ClaimReviewDecision,
    ClaimSemanticValidationLLMOutput,
    ClaimStyle,
    ClaimValidationIssue,
    ClaimValidationResult,
    DraftedClaim,
    build_claim_dependency_graph,
    get_claim_descendants,
    render_istemler_text,
    validate_claim_set_deterministic,
)
from packages.models.llms.base import StructuredChatModel
from packages.prompts.claim_generation import (
    DEFAULT_CLAIM_PROMPT_VERSION,
    build_claim_draft_revision_messages,
    build_claim_drafting_messages,
    build_claim_feature_analysis_messages,
    build_claim_planning_messages,
    build_claim_semantic_validation_messages,
    compute_claim_prompt_sha256,
)

CLAIM_FEATURE_ANALYSIS_AGENT_NAME = "Claim Feature Analysis Agent"
CLAIM_PLANNING_AGENT_NAME = "Claim Planning Agent"
CLAIM_DRAFTING_AGENT_NAME = "Claim Drafting Agent"
CLAIM_VALIDATION_AGENT_NAME = "Claim Semantic Validation Agent"

AgentEventCallback = Callable[[dict[str, Any]], None]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ClaimGenerationConfig:
    """Configuration for the Phase 5 Claim Generation pipeline."""

    provider: str = ""
    model: str = ""
    prompt_version: str = DEFAULT_CLAIM_PROMPT_VERSION
    claim_style: ClaimStyle = "ile_karakterize_edilen"
    enable_semantic_validation: bool = True
    max_structured_repair_retries: int = 2
    max_plan_revisions: int = 2
    max_draft_revisions: int = 2
    timeout_seconds: float = 180.0
    max_retries: int = 2
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_tokens: int | None = 16000

    def __post_init__(self) -> None:
        if self.max_structured_repair_retries < 0:
            raise ValueError("max_structured_repair_retries must be non-negative.")
        if self.max_plan_revisions < 0:
            raise ValueError("max_plan_revisions must be non-negative.")
        if self.max_draft_revisions < 0:
            raise ValueError("max_draft_revisions must be non-negative.")

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "claim_style": self.claim_style,
            "enable_semantic_validation": self.enable_semantic_validation,
            "max_structured_repair_retries": self.max_structured_repair_retries,
            "max_plan_revisions": self.max_plan_revisions,
            "max_draft_revisions": self.max_draft_revisions,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def _invoke_structured_with_repair(
    llm: StructuredChatModel,
    *,
    schema: type[Any],
    messages_builder: Callable[[Sequence[str] | None], list[Any]],
    agent_name: str,
    node_name: str,
    config: ClaimGenerationConfig,
    validator: Callable[[Any], list[str]] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> tuple[Any, dict[str, Any]]:
    check_structured_output_compatibility(
        llm,
        schema=schema,
        provider=config.provider,
        model=config.model,
    )
    records_owner = _collect_call_records_owner(llm)
    recs_before = len(records_owner) if records_owner is not None else 0

    _emit_agent_event(on_agent_event, status="started", agent_name=agent_name, node_name=node_name)
    t0 = time.perf_counter()
    max_attempts = 1 + config.max_structured_repair_retries
    attempts = 0
    repair_feedback: list[str] | None = None
    last_error: str | None = None
    parsed_result: Any = None
    runnable = llm.with_structured_output(schema)

    try:
        while attempts < max_attempts:
            attempts += 1
            messages = messages_builder(repair_feedback)
            try:
                raw_out = runnable.invoke(messages)
                parsed = raw_out if isinstance(raw_out, schema) else schema.model_validate(raw_out)
            except StructuredOutputIncompatibleError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                repair_feedback = [f"Structured output error: {last_error}"]
                continue

            if validator is not None:
                v_errors = validator(parsed)
                if v_errors:
                    parsed_result = parsed
                    last_error = "; ".join(v_errors[:5])
                    repair_feedback = list(v_errors[:10])
                    if attempts >= max_attempts:
                        break
                    continue

            parsed_result = parsed
            last_error = None
            break

        if parsed_result is None:
            raise RuntimeError(f"{agent_name} failed after {attempts} attempt(s): {last_error}")

        elapsed = time.perf_counter() - t0
        new_records = [
            r.to_dict() if hasattr(r, "to_dict") else dict(r)
            for r in (records_owner[recs_before:] if records_owner is not None else [])
        ]
        telemetry = _aggregate_call_telemetry(new_records)
        meta = {
            "provider": config.provider,
            "model": config.model,
            "prompt_version": config.prompt_version,
            "call_count": attempts,
            "retry_count": max(0, attempts - 1),
            "latency_seconds": round(elapsed, 4),
            "last_validation_error": last_error,
            **telemetry,
        }
        _emit_agent_event(
            on_agent_event,
            status="completed",
            agent_name=agent_name,
            node_name=node_name,
            latency_seconds=elapsed,
        )
        return parsed_result, meta
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=agent_name,
            node_name=node_name,
            latency_seconds=elapsed,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise


# ---------------------------------------------------------------------------
# Phase 5.1 — Claim Feature Analysis Agent
# ---------------------------------------------------------------------------

def run_claim_feature_analysis(
    claim_input: ClaimGenerationInput,
    llm: StructuredChatModel,
    *,
    config: ClaimGenerationConfig,
    on_agent_event: AgentEventCallback | None = None,
) -> ClaimFeatureAnalysisResult:
    """Extract and classify atomic Turkish technical features across all approved elements and Tanımlar."""
    approved_eids = {e.element_id for e in claim_input.approved_elements}
    valid_tanim_ids = {t.tanim_id for t in claim_input.tanims}
    valid_ev_ids = {ev.evidence_id for ev in claim_input.source_evidence}
    prompt_sha = compute_claim_prompt_sha256("claim_feature_analysis", config.prompt_version)

    def _validate(parsed: ClaimFeatureAnalysisLLMOutput) -> list[str]:
        errs: list[str] = []
        seen_fids: set[str] = set()
        if not parsed.features:
            errs.append("features list must not be empty.")
        for f in parsed.features:
            if f.feature_id in seen_fids:
                errs.append(f"Duplicate feature_id: {f.feature_id!r}.")
            seen_fids.add(f.feature_id)
            bad_e = [eid for eid in f.element_ids if eid not in approved_eids]
            if bad_e:
                errs.append(f"Feature {f.feature_id!r} references unknown element_ids: {bad_e}.")
            bad_t = [tid for tid in f.tanim_ids if tid not in valid_tanim_ids]
            if bad_t:
                errs.append(f"Feature {f.feature_id!r} references unknown tanim_ids: {bad_t}.")
            bad_ev = [ev for ev in f.evidence_ids if ev not in valid_ev_ids]
            if bad_ev:
                errs.append(f"Feature {f.feature_id!r} references unknown evidence_ids: {bad_ev}.")
        return errs

    parsed, meta = _invoke_structured_with_repair(
        llm,
        schema=ClaimFeatureAnalysisLLMOutput,
        messages_builder=lambda fb: build_claim_feature_analysis_messages(
            claim_input, version=config.prompt_version, repair_feedback=fb
        ),
        agent_name=CLAIM_FEATURE_ANALYSIS_AGENT_NAME,
        node_name="analyze_claim_features",
        config=config,
        validator=_validate,
        on_agent_event=on_agent_event,
    )
    meta["prompt_sha256"] = prompt_sha

    warnings: list[str] = []
    # Sanitize any residual invalid IDs after bounded retries so downstream sees warnings cleanly
    sanitized_features = []
    for f in parsed.features:
        f_bad_e = [eid for eid in f.element_ids if eid not in approved_eids]
        f_bad_t = [tid for tid in f.tanim_ids if tid not in valid_tanim_ids]
        f_bad_ev = [ev for ev in f.evidence_ids if ev not in valid_ev_ids]
        if f_bad_e or f_bad_t or f_bad_ev:
            warnings.append(
                f"Feature {f.feature_id} had filtered invalid refs (elements={f_bad_e}, tanims={f_bad_t}, ev={f_bad_ev})."
            )
            f = f.model_copy(
                update={
                    "element_ids": [eid for eid in f.element_ids if eid in approved_eids],
                    "tanim_ids": [tid for tid in f.tanim_ids if tid in valid_tanim_ids],
                    "evidence_ids": [ev for ev in f.evidence_ids if ev in valid_ev_ids],
                    "review_required": True,
                }
            )
        sanitized_features.append(f)

    return ClaimFeatureAnalysisResult(
        schema_version=CLAIM_FEATURE_ANALYSIS_SCHEMA_VERSION,
        run_id=f"cfa-{uuid.uuid4().hex[:10]}",
        invention_id=claim_input.invention_id,
        main_invention_subject_tr=parsed.main_invention_subject_tr,
        features=sanitized_features,
        analysis_notes=list(parsed.analysis_notes),
        validation_warnings=warnings,
        execution_metadata=meta,
        created_at=_utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# Phase 5.2 — Claim Planning Agent
# ---------------------------------------------------------------------------

def run_claim_planning(
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    llm: StructuredChatModel,
    *,
    config: ClaimGenerationConfig,
    revision_feedback: Sequence[str] | None = None,
    revision_number: int = 0,
    on_agent_event: AgentEventCallback | None = None,
) -> ClaimPlan:
    """Create a structured ClaimPlan before building the DAG or drafting Turkish text."""
    approved_eids = {e.element_id for e in claim_input.approved_elements}
    valid_ev_ids = {ev.evidence_id for ev in claim_input.source_evidence}
    valid_feat_ids = {f.feature_id for f in feature_analysis.features}
    prompt_sha = compute_claim_prompt_sha256("claim_planning", config.prompt_version)

    def _validate(parsed: ClaimPlanLLMOutput) -> list[str]:
        errs: list[str] = []
        if not parsed.planned_claims:
            errs.append("planned_claims must not be empty.")
        seen_cids: set[str] = set()
        ind_count = 0
        for pc in parsed.planned_claims:
            if pc.temp_claim_id in seen_cids:
                errs.append(f"Duplicate temp_claim_id: {pc.temp_claim_id!r}.")
            seen_cids.add(pc.temp_claim_id)
            if pc.claim_type == "independent":
                ind_count += 1
                if pc.parent_claim_ids:
                    errs.append(f"Independent claim {pc.temp_claim_id!r} must have empty parent_claim_ids.")
            elif not pc.parent_claim_ids:
                errs.append(f"Dependent claim {pc.temp_claim_id!r} must have at least one parent_claim_id.")
            bad_e = [eid for eid in pc.element_ids if eid not in approved_eids]
            if bad_e:
                errs.append(f"Claim {pc.temp_claim_id!r} references unknown element_ids: {bad_e}.")
            bad_ev = [ev for ev in pc.evidence_ids if ev not in valid_ev_ids]
            if bad_ev:
                errs.append(f"Claim {pc.temp_claim_id!r} references unknown evidence_ids: {bad_ev}.")
            bad_f = [fid for fid in pc.selected_feature_ids if fid not in valid_feat_ids]
            if bad_f:
                errs.append(f"Claim {pc.temp_claim_id!r} references unknown feature_ids: {bad_f}.")
        if ind_count == 0:
            errs.append("ClaimPlan must contain at least one independent claim.")
        return errs

    parsed, meta = _invoke_structured_with_repair(
        llm,
        schema=ClaimPlanLLMOutput,
        messages_builder=lambda fb: build_claim_planning_messages(
            claim_input,
            feature_analysis,
            version=config.prompt_version,
            revision_feedback=list(revision_feedback or []) + list(fb or []),
        ),
        agent_name=CLAIM_PLANNING_AGENT_NAME,
        node_name="plan_claims",
        config=config,
        validator=_validate,
        on_agent_event=on_agent_event,
    )
    meta["prompt_sha256"] = prompt_sha

    sanitized_claims = []
    for pc in parsed.planned_claims:
        sanitized_claims.append(
            pc.model_copy(
                update={
                    "element_ids": [eid for eid in pc.element_ids if eid in approved_eids],
                    "evidence_ids": [ev for ev in pc.evidence_ids if ev in valid_ev_ids],
                    "selected_feature_ids": [fid for fid in pc.selected_feature_ids if fid in valid_feat_ids],
                    "required_inherited_feature_ids": [
                        fid for fid in pc.required_inherited_feature_ids if fid in valid_feat_ids
                    ],
                }
            )
        )

    return ClaimPlan(
        schema_version=CLAIM_PLAN_SCHEMA_VERSION,
        run_id=f"cplan-{uuid.uuid4().hex[:10]}",
        invention_id=claim_input.invention_id,
        revision_number=revision_number,
        multi_independent_flag=parsed.multi_independent_flag,
        multi_independent_reason=parsed.multi_independent_reason,
        planned_claims=sanitized_claims,
        planning_notes=list(parsed.planning_notes),
        execution_metadata=meta,
        created_at=_utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# Phase 5.3 — Claim Dependency Graph Helper
# ---------------------------------------------------------------------------

def build_and_validate_claim_dependency_graph(
    claim_plan: ClaimPlan,
    feature_analysis: ClaimFeatureAnalysisResult,
) -> ClaimDependencyGraph:
    """Build and deterministically validate the DAG from a ClaimPlan."""
    return build_claim_dependency_graph(claim_plan, feature_analysis)


# ---------------------------------------------------------------------------
# Phase 5.4 — Turkish Claim Drafting Agent
# ---------------------------------------------------------------------------

def _normalize_drafted_items(
    parsed: ClaimDraftingLLMOutput,
    graph: ClaimDependencyGraph,
    claim_input: ClaimGenerationInput,
) -> list[DraftedClaim]:
    approved_eids = {e.element_id for e in claim_input.approved_elements}
    valid_ev_ids = {ev.evidence_id for ev in claim_input.source_evidence}
    node_by_id = {n.temp_claim_id: n for n in graph.nodes}
    out: list[DraftedClaim] = []
    for item in parsed.claims:
        gnode = node_by_id.get(item.temp_claim_id)
        eff_num = gnode.claim_number if gnode and gnode.claim_number > 0 else item.claim_number
        eff_type = gnode.claim_type if gnode else item.claim_type
        eff_deps = sorted(gnode.parent_claim_numbers) if gnode else sorted(item.depends_on_numbers)
        eff_mode = gnode.dependency_mode if gnode else item.dependency_mode
        out.append(
            DraftedClaim(
                temp_claim_id=item.temp_claim_id,
                claim_number=eff_num,
                claim_type=eff_type,
                depends_on=eff_deps,
                dependency_mode=eff_mode,
                element_ids=[eid for eid in item.element_ids if eid in approved_eids]
                or (list(gnode.element_ids) if gnode else []),
                feature_ids=list(item.feature_ids) or (list(gnode.introduced_feature_ids) if gnode else []),
                evidence_ids=[ev for ev in item.evidence_ids if ev in valid_ev_ids]
                or (list(gnode.evidence_ids) if gnode else []),
                claim_text=item.claim_text.strip(),
                review_required=item.review_required,
                review_notes=list(item.review_notes),
                review_status="pending",
                original_claim_text=item.claim_text.strip(),
            )
        )
    out.sort(key=lambda c: c.claim_number)
    return out


def run_claim_drafting(
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    claim_plan: ClaimPlan,
    dependency_graph: ClaimDependencyGraph,
    llm: StructuredChatModel,
    *,
    config: ClaimGenerationConfig,
    revision_feedback: Sequence[str] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> tuple[list[DraftedClaim], ClaimDraftingLLMOutput, dict[str, Any]]:
    """Draft formal Turkish patent claims strictly following the validated dependency graph."""
    if not dependency_graph.is_valid:
        raise ValueError(
            "Cannot draft claims from an invalid ClaimDependencyGraph: "
            + "; ".join(e.message for e in dependency_graph.errors)
        )
    prompt_sha = compute_claim_prompt_sha256("claim_drafting", config.prompt_version)
    expected_ids = set(dependency_graph.topological_order)

    def _validate(parsed: ClaimDraftingLLMOutput) -> list[str]:
        if parsed.plan_revision_requested:
            return []
        errs: list[str] = []
        got_ids = {c.temp_claim_id for c in parsed.claims}
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        if missing:
            errs.append(f"Missing drafted claims for planned IDs: {missing}.")
        if extra:
            errs.append(f"Unexpected claim IDs not in dependency graph: {extra}.")
        return errs

    parsed, meta = _invoke_structured_with_repair(
        llm,
        schema=ClaimDraftingLLMOutput,
        messages_builder=lambda fb: build_claim_drafting_messages(
            claim_input,
            feature_analysis,
            claim_plan,
            dependency_graph,
            version=config.prompt_version,
            revision_feedback=list(revision_feedback or []) + list(fb or []),
        ),
        agent_name=CLAIM_DRAFTING_AGENT_NAME,
        node_name="draft_claims",
        config=config,
        validator=_validate,
        on_agent_event=on_agent_event,
    )
    meta["prompt_sha256"] = prompt_sha
    drafted = [] if parsed.plan_revision_requested else _normalize_drafted_items(parsed, dependency_graph, claim_input)
    return drafted, parsed, meta


def run_claim_draft_revision(
    claims: Sequence[DraftedClaim],
    validation_result: ClaimValidationResult,
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    claim_plan: ClaimPlan,
    dependency_graph: ClaimDependencyGraph,
    llm: StructuredChatModel,
    *,
    config: ClaimGenerationConfig,
    on_agent_event: AgentEventCallback | None = None,
) -> tuple[list[DraftedClaim], dict[str, Any]]:
    """Revise drafted claims based on validation findings without altering the DAG."""
    prompt_sha = compute_claim_prompt_sha256("claim_drafting", config.prompt_version)
    expected_ids = set(dependency_graph.topological_order)

    def _validate(parsed: ClaimDraftingLLMOutput) -> list[str]:
        if parsed.plan_revision_requested:
            return []
        got_ids = {c.temp_claim_id for c in parsed.claims}
        missing = sorted(expected_ids - got_ids)
        return [f"Missing revised claims for planned IDs: {missing}."] if missing else []

    parsed, meta = _invoke_structured_with_repair(
        llm,
        schema=ClaimDraftingLLMOutput,
        messages_builder=lambda _fb: build_claim_draft_revision_messages(
            claims,
            validation_result,
            claim_input,
            feature_analysis,
            claim_plan,
            dependency_graph,
            version=config.prompt_version,
        ),
        agent_name=CLAIM_DRAFTING_AGENT_NAME,
        node_name="revise_draft",
        config=config,
        validator=_validate,
        on_agent_event=on_agent_event,
    )
    meta["prompt_sha256"] = prompt_sha
    if parsed.plan_revision_requested:
        return list(claims), {**meta, "plan_revision_requested": True, "plan_revision_reason": parsed.plan_revision_reason}
    return _normalize_drafted_items(parsed, dependency_graph, claim_input), meta


# ---------------------------------------------------------------------------
# Phase 5.5 — Combined Deterministic + Semantic Validation
# ---------------------------------------------------------------------------

def run_claim_validation(
    claims: Sequence[DraftedClaim],
    dependency_graph: ClaimDependencyGraph,
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    llm: StructuredChatModel | None = None,
    *,
    config: ClaimGenerationConfig,
    on_agent_event: AgentEventCallback | None = None,
) -> ClaimValidationResult:
    """Run deterministic checks and optional LLM semantic validation."""
    istemler_text = render_istemler_text(claims)
    det = validate_claim_set_deterministic(
        claims,
        dependency_graph,
        claim_input,
        istemler_text,
        feature_analysis=feature_analysis,
    )
    if not config.enable_semantic_validation or llm is None:
        return det

    prompt_sha = compute_claim_prompt_sha256("claim_semantic_validation", config.prompt_version)
    sem_out, _sem_meta = _invoke_structured_with_repair(
        llm,
        schema=ClaimSemanticValidationLLMOutput,
        messages_builder=lambda _fb: build_claim_semantic_validation_messages(
            claims,
            dependency_graph,
            claim_input,
            feature_analysis,
            version=config.prompt_version,
        ),
        agent_name=CLAIM_VALIDATION_AGENT_NAME,
        node_name="validate_claims",
        config=config,
        on_agent_event=on_agent_event,
    )
    _ = prompt_sha

    errors = list(det.errors)
    warnings = list(det.warnings)
    info = list(det.info)
    for issue in sem_out.issues:
        sem_issue = issue.model_copy(update={"source": "semantic"})
        if sem_issue.severity == "error":
            errors.append(sem_issue)
        elif sem_issue.severity == "warning":
            warnings.append(sem_issue)
        else:
            info.append(sem_issue)
    for note in sem_out.terminology_notes:
        info.append(
            ClaimValidationIssue(
                check_name="terminology_note",
                severity="info",
                source="semantic",
                message=note,
            )
        )

    is_valid = len(errors) == 0
    status: Literal["valid", "valid_with_warnings", "invalid"] = (
        "invalid" if not is_valid else ("valid_with_warnings" if warnings else "valid")
    )
    return ClaimValidationResult(
        is_valid=is_valid,
        blocks_export=(not is_valid),
        validation_status=status,
        errors=errors,
        warnings=warnings,
        info=info,
        deterministic_passed=det.deterministic_passed,
        semantic_passed=bool(sem_out.semantic_passed and not any(i.severity == "error" for i in sem_out.issues)),
        plan_revision_needed=sem_out.plan_revision_needed,
        revision_instructions=list(sem_out.revision_instructions),
    )


# ---------------------------------------------------------------------------
# Phase 5.6 — Human-in-the-Loop Review & Final Export
# ---------------------------------------------------------------------------

def _rebuild_graph_from_claims(
    claims: Sequence[DraftedClaim],
    base_graph: ClaimDependencyGraph,
    feature_analysis: ClaimFeatureAnalysisResult,
) -> ClaimDependencyGraph:
    from packages.domain.claims import ClaimPlan, PlannedClaim

    node_by_id = {n.temp_claim_id: n for n in base_graph.nodes}
    num_to_id = {c.claim_number: c.temp_claim_id for c in claims}
    planned: list[PlannedClaim] = []
    for c in sorted(claims, key=lambda x: x.claim_number):
        gn = node_by_id.get(c.temp_claim_id)
        p_ids = [num_to_id[d] for d in c.depends_on if d in num_to_id]
        # Preserve invalid references as literal strings so graph flags them cleanly
        for d in c.depends_on:
            if d not in num_to_id:
                p_ids.append(f"MISSING_{d}")
        planned.append(
            PlannedClaim(
                temp_claim_id=c.temp_claim_id,
                claim_type=c.claim_type,
                claim_subject=f"İstem {c.claim_number}",
                element_ids=list(c.element_ids),
                selected_feature_ids=list(c.feature_ids),
                required_inherited_feature_ids=list(gn.required_inherited_feature_ids) if gn else [],
                parent_claim_ids=p_ids,
                dependency_mode=c.dependency_mode,
                alternative_embodiment_group=gn.alternative_embodiment_group if gn else None,
                evidence_ids=list(c.evidence_ids),
                technical_justification="Updated via expert review.",
                review_required=c.review_required,
                review_notes=list(c.review_notes),
            )
        )
    temp_plan = ClaimPlan(
        run_id="review-rebuilt",
        invention_id=base_graph.invention_id,
        planned_claims=planned,
    )
    return build_claim_dependency_graph(temp_plan, feature_analysis)


def apply_claim_review_decision(
    result: ClaimGenerationResult,
    decision: ClaimReviewDecision,
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    *,
    llm: StructuredChatModel | None = None,
    config: ClaimGenerationConfig | None = None,
) -> ClaimGenerationResult:
    """Apply an expert/developer review decision, cascading revalidation to affected descendants."""
    claims = [c.model_copy(deep=True) for c in result.claims]
    by_num = {c.claim_number: c for c in claims}
    decisions = list(result.review_decisions) + [decision]
    graph = result.dependency_graph
    deps_changed = False
    affected_descendants: list[int] = []

    if decision.action == "approve_all":
        istemler = render_istemler_text(claims)
        val_res = validate_claim_set_deterministic(
            claims, graph, claim_input, istemler, feature_analysis=feature_analysis
        )
        if val_res.blocks_export:
            return result.model_copy(
                update={
                    "claims": claims,
                    "validation_result": val_res,
                    "validation_status": val_res.validation_status,
                    "review_status": "needs_review",
                    "review_decisions": decisions,
                    "istemler_text": istemler,
                }
            )
        for c in claims:
            if c.review_status != "edited":
                c.review_status = "accepted"
        return result.model_copy(
            update={
                "claims": claims,
                "validation_result": val_res,
                "validation_status": val_res.validation_status,
                "review_status": "expert_approved",
                "review_decisions": decisions,
                "istemler_text": istemler,
            }
        )

    if decision.claim_number is None or decision.claim_number not in by_num:
        raise ValueError(f"Review action {decision.action!r} requires a valid claim_number.")

    target = by_num[decision.claim_number]
    if decision.action == "accept":
        target.review_status = "accepted"
        target.review_required = False
    elif decision.action == "reject":
        target.review_status = "rejected"
        target.review_required = True
    elif decision.action == "edit":
        if not decision.edited_claim_text or not decision.edited_claim_text.strip():
            raise ValueError("edit action requires non-empty edited_claim_text.")
        if target.original_claim_text is None:
            target.original_claim_text = target.claim_text
        target.claim_text = decision.edited_claim_text.strip()
        target.review_status = "edited"
        if decision.updated_depends_on is not None:
            target.depends_on = sorted(decision.updated_depends_on)
            target.dependency_mode = decision.updated_dependency_mode or (
                None if not target.depends_on else ("single" if len(target.depends_on) == 1 else "alternative_or")
            )
            deps_changed = True
        affected_descendants = get_claim_descendants(graph, target.claim_number)
    elif decision.action == "modify_dependencies":
        if decision.updated_depends_on is None:
            raise ValueError("modify_dependencies action requires updated_depends_on.")
        target.depends_on = sorted(decision.updated_depends_on)
        target.claim_type = "independent" if not target.depends_on else "dependent"
        target.dependency_mode = (
            None
            if not target.depends_on
            else (
                decision.updated_dependency_mode
                or ("single" if len(target.depends_on) == 1 else "alternative_or")
            )
        )
        target.review_status = "edited"
        deps_changed = True
        affected_descendants = get_claim_descendants(graph, target.claim_number)
    elif decision.action == "regenerate":
        if llm is None or config is None:
            raise ValueError("regenerate action requires an LLM and ClaimGenerationConfig.")
        rev_notes = list(target.review_notes)
        if decision.feedback:
            rev_notes.append(f"Uzman geri bildirimi: {decision.feedback}")
        target.review_notes = rev_notes
        temp_val = ClaimValidationResult(
            is_valid=False,
            blocks_export=False,
            validation_status="valid_with_warnings",
            revision_instructions=[
                f"İstem {target.claim_number} için yeniden yazım talebi: {decision.feedback or 'Daha açık ve kanıta dayalı hale getir.'}"
            ],
        )
        # Lightweight single-pass regeneration using existing plan & graph
        from packages.domain.claims import ClaimPlan, PlannedClaim

        node_by_id = {n.temp_claim_id: n for n in graph.nodes}
        num_to_id = {c.claim_number: c.temp_claim_id for c in claims}
        temp_plan = ClaimPlan(
            run_id="regen-plan",
            invention_id=result.invention_id,
            planned_claims=[
                PlannedClaim(
                    temp_claim_id=c.temp_claim_id,
                    claim_type=c.claim_type,
                    claim_subject=f"İstem {c.claim_number}",
                    element_ids=list(c.element_ids),
                    selected_feature_ids=list(c.feature_ids),
                    required_inherited_feature_ids=(
                        list(node_by_id[c.temp_claim_id].required_inherited_feature_ids)
                        if c.temp_claim_id in node_by_id
                        else []
                    ),
                    parent_claim_ids=[num_to_id[d] for d in c.depends_on if d in num_to_id],
                    dependency_mode=c.dependency_mode,
                    evidence_ids=list(c.evidence_ids),
                    technical_justification="Regeneration from expert feedback.",
                )
                for c in claims
            ],
        )
        revised, _meta = run_claim_draft_revision(
            claims, temp_val, claim_input, feature_analysis, temp_plan, graph, llm, config=config
        )
        rev_by_num = {r.claim_number: r for r in revised}
        if target.claim_number in rev_by_num:
            if target.original_claim_text is None:
                target.original_claim_text = target.claim_text
            target.claim_text = rev_by_num[target.claim_number].claim_text
            target.review_status = "pending"
            target.review_required = True
        affected_descendants = get_claim_descendants(graph, target.claim_number)

    # Mark affected descendants for renewed review when parent/dependencies changed
    for desc_num in affected_descendants:
        if desc_num in by_num:
            d_claim = by_num[desc_num]
            d_claim.review_status = "pending"
            d_claim.review_required = True
            note = f"Üst istem {target.claim_number} güncellendiği için yeniden doğrulama/inceleme gerekiyor."
            if note not in d_claim.review_notes:
                d_claim.review_notes.append(note)

    if deps_changed:
        graph = _rebuild_graph_from_claims(claims, graph, feature_analysis)

    istemler = render_istemler_text(claims)
    val_res = validate_claim_set_deterministic(
        claims, graph, claim_input, istemler, feature_analysis=feature_analysis
    )
    overall_status = (
        "rejected"
        if decision.action == "reject"
        else ("needs_review" if val_res.blocks_export or affected_descendants or any(c.review_required for c in claims) else "validated_draft")
    )
    return result.model_copy(
        update={
            "claims": claims,
            "dependency_graph": graph,
            "validation_result": val_res,
            "validation_status": val_res.validation_status,
            "review_status": overall_status,
            "review_decisions": decisions,
            "istemler_text": istemler,
        }
    )


def export_final_istemler(result: ClaimGenerationResult) -> dict[str, str]:
    """Export deterministic İSTEMLER text, Markdown report, and JSON representations."""
    istemler_txt = render_istemler_text(result.claims)
    status_note = (
        "Uzman Onaylı"
        if result.review_status == "expert_approved"
        else f"Taslak ({result.review_status})"
    )
    md_lines = [
        f"# İSTEMLER — {result.invention_id}",
        "",
        f"- **Durum:** {status_note}",
        f"- **Doğrulama:** {result.validation_status}",
        f"- **Üslup:** `{result.claim_style}`",
        f"- **İstem Sayısı:** {len(result.claims)}",
        "",
        "## Numaralı İstem Metni",
        "",
    ]
    for c in sorted(result.claims, key=lambda x: x.claim_number):
        md_lines.append(f"**{c.claim_number}.** {c.claim_text}")
        md_lines.append("")
    if result.dependency_graph.mermaid_diagram:
        md_lines.extend(
            [
                "## İstem Bağımlılık Grafiği",
                "",
                "```mermaid",
                result.dependency_graph.mermaid_diagram,
                "```",
                "",
            ]
        )
    json_payload = result.model_copy(update={"istemler_text": istemler_txt}).model_dump()
    return {
        "txt": istemler_txt,
        "md": "\n".join(md_lines),
        "json": json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n",
    }
