"""Condition-aware reconciliation and strict per-item expert review (Package D / DEV-027–028)."""

import re
from dataclasses import dataclass
from typing import Any, Literal

from packages.domain.enums import EvidenceType, RelationType
from packages.knowledge.representation import (
    DEFAULT_CONTROLLED_VOCABULARY,
    ControlledVocabulary,
    EpistemicStatus,
    ExpertDecisionStatus,
    GroundedTechnicalStatement,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
    clean_hierarchy,
    make_expert_statement_evidence,
)


def verify_snapshot_evidence_integrity(
    snapshot: TechnicalKnowledgeSnapshot,
    *,
    persisted_sources: dict[str, dict[str, Any]],
    persisted_spans_by_source: dict[str, list[dict[str, Any]]],
    persisted_expert_statements: list[dict[str, Any]],
    persisted_visual_analyses: list[dict[str, Any]] | None = None,
) -> None:
    """Centralized evidence integrity validator for elements, properties & propositions.

    Enforces:
    - Exact project-persisted source_id, source_version, span_id, excerpt_sha256, and excerpt.
    - Wrong span_id or wrong excerpt_sha256 is NEVER accepted merely because text matches.
    - USER_STATEMENT evidence MUST match a persisted record in workspace.expert_statements.
    - VERIFIED TypedProperty MUST carry non-empty valid evidence.
    """
    visuals = persisted_visual_analyses or []

    def _verify_one(
        owner_label: str,
        ev,
        *,
        expected_element_id: str | None = None,
    ) -> None:
        if ev.evidence_type == EvidenceType.USER_STATEMENT:
            excerpt = (ev.excerpt or "").strip()
            if not excerpt:
                raise ValueError(
                    f"{owner_label} has USER_STATEMENT evidence with empty excerpt."
                )
            src_id = ev.source_reference.source_id
            orig_loc = ev.source_reference.original_location or ""
            matched_stmt = False
            for s in persisted_expert_statements:
                s_text = str(s.get("statement_text", "")).strip()
                s_key = str(s.get("statement_key", "")).strip()
                s_exp = str(s.get("expert_id", "")).strip()
                s_el = s.get("related_element_id")
                if s_text != excerpt:
                    continue
                if (
                    s_exp
                    and src_id.startswith("expert-statement:")
                    and src_id != f"expert-statement:{s_exp}"
                    and (not s_key or s_key not in src_id)
                ):
                    continue
                if (
                    expected_element_id is not None
                    and s_el is not None
                    and s_el != expected_element_id
                ):
                    continue
                matched_stmt = True
                break
            if not matched_stmt:
                raise ValueError(
                    f"{owner_label} references unpersisted or mismatched USER_STATEMENT "
                    f"evidence not matching workspace.expert_statements."
                )
            return

        if ev.evidence_type == EvidenceType.VISUAL_OBSERVATION:
            fig = ev.source_reference.figure_number
            src_id = ev.source_reference.source_id
            orig_loc = (ev.source_reference.original_location or "").strip()
            vis_hash_prefix: str | None = None
            if "|" in orig_loc:
                for part in orig_loc.split("|")[1:]:
                    if part.startswith("sha256:"):
                        vis_hash_prefix = part[len("sha256:") :].strip().lower()
                        if len(vis_hash_prefix) < 16:
                            raise ValueError(
                                f"{owner_label} visual sha256 prefix '{vis_hash_prefix}' "
                                "is too short (minimum 16 hex characters required)."
                            )
            matched_vis = False
            for v in visuals:
                v_sha = str(v.get("source_sha256") or "").lower()
                v_ver = int(v.get("source_version") or 1)
                if not v_sha:
                    continue
                if str(v.get("figure_number")) != str(fig):
                    continue
                if str(v.get("source_id")) != src_id and str(v.get("source_key", "")) != src_id:
                    continue
                if orig_loc.startswith("v") and "|" in orig_loc:
                    ver_tok = orig_loc.split("|", 1)[0][1:]
                    if ver_tok.isdigit() and int(ver_tok) != v_ver:
                        continue
                if vis_hash_prefix is not None and not v_sha.startswith(vis_hash_prefix):
                    continue
                matched_vis = True
                break
            if not matched_vis:
                raise ValueError(
                    f"{owner_label} references unpersisted or mismatched VISUAL_OBSERVATION "
                    f"(source='{src_id}', figure='{fig}')."
                )
            return

        src_id = ev.source_reference.source_id
        if src_id not in persisted_sources and src_id not in persisted_spans_by_source:
            raise ValueError(
                f"{owner_label} references unknown/unpersisted source '{src_id}'."
            )
        matching_spans = persisted_spans_by_source.get(src_id, [])
        if not matching_spans:
            raise ValueError(
                f"{owner_label} references source '{src_id}' which has no parsed spans."
            )

        orig_loc = (ev.source_reference.original_location or "").strip()
        expected_ver: int | None = None
        expected_span_id: str | None = None
        expected_hash_prefix: str | None = None

        if "|" in orig_loc:
            parts = orig_loc.split("|")
            if parts[0].startswith("v") and parts[0][1:].isdigit():
                expected_ver = int(parts[0][1:])
            if len(parts) >= 2 and parts[1]:
                expected_span_id = parts[1]
            for part in parts[2:]:
                if part.startswith("sha256:"):
                    expected_hash_prefix = part[len("sha256:") :].strip().lower()
                    if len(expected_hash_prefix) < 16:
                        raise ValueError(
                            f"{owner_label} sha256 prefix '{expected_hash_prefix}' is too "
                            "short (minimum 16 hex characters required)."
                        )
        elif orig_loc and ":" in orig_loc:
            if any(sp.get("span_id") == orig_loc for sp in matching_spans):
                expected_span_id = orig_loc
            elif orig_loc.startswith(f"{src_id}:"):
                expected_span_id = orig_loc

        matched = False
        for sp in matching_spans:
            if ev.excerpt and sp.get("text") != ev.excerpt:
                continue
            if (
                ev.source_reference.page_number is not None
                and sp.get("page_number") is not None
                and int(sp["page_number"]) != int(ev.source_reference.page_number)
            ):
                continue
            if expected_ver is not None and int(sp.get("source_version", 1)) != expected_ver:
                continue
            if expected_span_id is not None and sp.get("span_id") != expected_span_id:
                continue
            if expected_hash_prefix is not None:
                actual_hash = str(sp.get("excerpt_sha256") or "").lower()
                if not actual_hash or not actual_hash.startswith(expected_hash_prefix):
                    continue
            matched = True
            break

        if not matched:
            raise ValueError(
                f"{owner_label} evidence failed strict source/page/span/hash/excerpt verification "
                f"against persisted source '{src_id}'."
            )

    for el in snapshot.elements:
        for ev in el.evidence:
            _verify_one(f"Element '{el.element_id}'", ev, expected_element_id=el.element_id)
        for tp in el.properties:
            if tp.status == EpistemicStatus.VERIFIED and not tp.evidence:
                raise ValueError(
                    f"Property '{tp.property_id}' of element '{el.element_id}' cannot be "
                    "VERIFIED without supporting evidence."
                )
            for ev in tp.evidence:
                _verify_one(
                    f"Property '{tp.property_id}' of '{el.element_id}'",
                    ev,
                    expected_element_id=el.element_id,
                )

    for prop in snapshot.propositions:
        for ev in prop.evidence:
            _verify_one(
                f"Proposition '{prop.proposition_id}'",
                ev,
                expected_element_id=prop.subject_element_id,
            )

    for stmt in snapshot.grounded_statements:
        for ev in stmt.evidence:
            _verify_one(
                f"GroundedTechnicalStatement '{stmt.statement_id}' ({stmt.kind})",
                ev,
                expected_element_id=stmt.related_element_id,
            )

# Epistemic states that MUST NEVER be silently promoted to VERIFIED by bulk approval.
_NON_AUTO_VERIFIABLE_STATUSES = frozenset(
    {
        EpistemicStatus.NEGATED,
        EpistemicStatus.UNKNOWN,
        EpistemicStatus.CONFLICTING,
    }
)


@dataclass(frozen=True, slots=True)
class ReconciliationIssue:
    issue_id: str
    kind: Literal[
        "duplicate_element_candidate",
        "reference_number_mismatch",
        "contradictory_property",
        "missing_information",
    ]
    description: str
    related_element_ids: tuple[str, ...]
    requires_expert_resolution: bool = True


def _norm_condition(condition: str | None, alternative: str | None) -> tuple[str, str]:
    return (
        (condition or "").strip().lower(),
        (alternative or "").strip().lower(),
    )


def reconcile_knowledge(
    elements: tuple[UniversalElement, ...],
    propositions: tuple[QualifiedProposition, ...],
) -> tuple[ReconciliationIssue, ...]:
    """Detect conflicts and gaps while respecting conditions and alternative embodiments."""
    issues: list[ReconciliationIssue] = []

    by_name: dict[str, list[UniversalElement]] = {}
    by_ref: dict[str, list[UniversalElement]] = {}
    for el in elements:
        by_name.setdefault(el.canonical_name.strip().lower(), []).append(el)
        for ref in el.reference_numbers:
            by_ref.setdefault(ref.strip(), []).append(el)

    idx = 0
    for name_key, group in sorted(by_name.items()):
        if len(group) > 1:
            idx += 1
            issues.append(
                ReconciliationIssue(
                    issue_id=f"rec-{idx}",
                    kind="duplicate_element_candidate",
                    description=f"Multiple element candidates share canonical name '{name_key}'.",
                    related_element_ids=tuple(el.element_id for el in group),
                )
            )

    for ref_num, group in sorted(by_ref.items()):
        if len(group) > 1:
            idx += 1
            issues.append(
                ReconciliationIssue(
                    issue_id=f"rec-{idx}",
                    kind="reference_number_mismatch",
                    description=f"Reference number '{ref_num}' is assigned to multiple elements.",
                    related_element_ids=tuple(el.element_id for el in group),
                )
            )

    for el in elements:
        if not el.technical_function:
            idx += 1
            issues.append(
                ReconciliationIssue(
                    issue_id=f"rec-{idx}",
                    kind="missing_information",
                    description=(
                        f"Element '{el.canonical_name}' lacks a verified technical function."
                    ),
                    related_element_ids=(el.element_id,),
                )
            )

    # Condition-aware contradiction check: different conditions or alternative embodiments
    # are NOT contradictions!
    by_spc: dict[tuple[str, str, tuple[str, str]], list[QualifiedProposition]] = {}
    for prop in propositions:
        if prop.status == EpistemicStatus.UNKNOWN:
            continue
        cond_key = _norm_condition(prop.condition, prop.alternative_embodiment)
        key = (prop.subject_element_id, prop.predicate.strip().lower(), cond_key)
        by_spc.setdefault(key, []).append(prop)

    for (subj, pred, _cond), group in sorted(by_spc.items()):
        positive_vals = {
            p.object_value.strip().lower()
            for p in group
            # One part can carry, hold or touch several others; only values can disagree.
            if p.status != EpistemicStatus.NEGATED and p.target_element_id is None
        }
        denied = {
            p.object_value.strip().lower()
            for p in group
            if p.status == EpistemicStatus.NEGATED
        }
        stated = {
            p.object_value.strip().lower()
            for p in group
            if p.status != EpistemicStatus.NEGATED
        }
        if len(positive_vals) > 1 or (stated & denied):
            idx += 1
            issues.append(
                ReconciliationIssue(
                    issue_id=f"rec-{idx}",
                    kind="contradictory_property",
                    description=(
                        f"Conflicting propositions for ({subj}, {pred}) under identical condition."
                    ),
                    related_element_ids=(subj,),
                )
            )

    return tuple(issues)


@dataclass(frozen=True, slots=True)
class AddedProperty:
    """Technical property stated by the expert during review."""

    element_id: str
    name: str
    value: str
    property_type: str = "other"
    unit: str | None = None
    condition: str | None = None

    @property
    def statement(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        condition = f" (koşul: {self.condition})" if self.condition else ""
        return (
            f"Expert added property of {self.element_id}: "
            f"{self.name}={self.value}{unit}{condition}"
        )


@dataclass(frozen=True, slots=True)
class AddedProposition:
    """Technical relation stated by the expert during review."""

    subject_element_id: str
    predicate: str
    object_value: str
    target_element_id: str | None = None
    relation_type: str = "functional"
    condition: str | None = None

    @property
    def statement(self) -> str:
        condition = f" (koşul: {self.condition})" if self.condition else ""
        return (
            f"Expert added relation of {self.subject_element_id}: "
            f"{self.predicate} {self.object_value}{condition}"
        )


@dataclass(frozen=True, slots=True)
class AddedElement:
    """Element that the sources missed and the expert states explicitly."""

    element_id: str
    canonical_name: str
    technical_function: str
    category: str = "general_component"
    reference_number: str | None = None

    @property
    def statement(self) -> str:
        return (
            f"Expert added element {self.element_id}: "
            f"{self.canonical_name} - {self.technical_function}"
        )


def property_update_statement(property_id: str, value: str) -> str:
    return f"Expert updated property {property_id}: {value}"


def proposition_update_statement(proposition_id: str, value: str) -> str:
    return f"Expert updated proposition {proposition_id}: {value}"


class ExpertTechnicalReviewService:
    """Apply granular human-in-the-loop decisions without silent epistemic corruption.

    Never auto-converts NEGATED, UNKNOWN, or CONFLICTING items to VERIFIED, and
    always reconstructs validated domain models instead of bypassing validation
    via model_copy(update=...).
    """

    def approve_snapshot(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        *,
        expert_id: str,
        approved_element_ids: set[str] | None = None,
        rejected_element_ids: set[str] | None = None,
        approved_proposition_ids: set[str] | None = None,
        rejected_proposition_ids: set[str] | None = None,
        renamed_elements: dict[str, str] | None = None,
        updated_functions: dict[str, str] | None = None,
        updated_parents: dict[str, str | None] | None = None,
        added_elements: tuple[UniversalElement, ...] = (),
        updated_properties: dict[str, str] | None = None,
        updated_propositions: dict[str, str] | None = None,
        stated_elements: tuple[AddedElement, ...] = (),
        stated_properties: tuple[AddedProperty, ...] = (),
        stated_propositions: tuple[AddedProposition, ...] = (),
        rejected_statement_ids: set[str] | None = None,
    ) -> TechnicalKnowledgeSnapshot:
        """Create a newly validated snapshot reflecting explicit expert decisions."""
        if not expert_id.strip():
            raise ValueError("expert_id is required for approval.")
        snapshot = self._apply_expert_edits(
            snapshot,
            expert_id=expert_id,
            updated_properties=updated_properties or {},
            updated_propositions=updated_propositions or {},
            stated_elements=stated_elements,
            stated_properties=stated_properties,
            stated_propositions=stated_propositions,
        )

        rejected_els = rejected_element_ids or set()
        rejected_props = rejected_proposition_ids or set()
        renames = renamed_elements or {}
        functions = updated_functions or {}
        parents = updated_parents or {}

        reviewed_elements: list[UniversalElement] = []
        kept_ids: set[str] = set()

        for el in snapshot.elements:
            if el.element_id in rejected_els:
                continue

            is_explicitly_approved = (
                approved_element_ids is None or el.element_id in approved_element_ids
            )
            if is_explicitly_approved and el.status in _NON_AUTO_VERIFIABLE_STATUSES:
                if approved_element_ids is not None and el.element_id in approved_element_ids:
                    raise ValueError(
                        f"Element '{el.element_id}' has status '{el.status.value}' and "
                        "cannot be silently converted to VERIFIED."
                    )
                new_status = el.status
                new_decision = el.expert_decision
            elif is_explicitly_approved:
                new_status = EpistemicStatus.VERIFIED
                new_decision = (
                    ExpertDecisionStatus.EDITED
                    if (el.element_id in renames or el.element_id in functions)
                    else ExpertDecisionStatus.APPROVED
                )
            else:
                new_status = el.status
                new_decision = el.expert_decision

            new_evidence = list(el.evidence)
            if el.element_id in functions:
                new_evidence.append(
                    make_expert_statement_evidence(
                        expert_id=expert_id,
                        statement=(
                            f"Expert updated function of {el.element_id}: "
                            f"{functions[el.element_id]}"
                        ),
                    )
                )

            reviewed_props_for_el: list[TypedProperty] = []
            for tp in el.properties:
                # NEVER auto-verify a property that lacks its own supporting evidence!
                can_verify_tp = (
                    is_explicitly_approved
                    and bool(tp.evidence)
                    and tp.status not in _NON_AUTO_VERIFIABLE_STATUSES
                )
                tp_status = EpistemicStatus.VERIFIED if can_verify_tp else tp.status
                tp_decision = (
                    ExpertDecisionStatus.APPROVED
                    if tp_status == EpistemicStatus.VERIFIED and bool(tp.evidence)
                    else tp.expert_decision
                )
                reviewed_props_for_el.append(
                    TypedProperty.model_validate(
                        {
                            **tp.model_dump(mode="python"),
                            "status": tp_status,
                            "expert_decision": tp_decision,
                        }
                    )
                )

            reviewed_elements.append(
                UniversalElement.model_validate(
                    {
                        **el.model_dump(mode="python"),
                        "canonical_name": renames.get(el.element_id, el.canonical_name),
                        "technical_function": functions.get(
                            el.element_id, el.technical_function
                        ),
                        "parent_element_id": parents.get(el.element_id, el.parent_element_id),
                        "properties": tuple(reviewed_props_for_el),
                        "status": new_status,
                        "expert_decision": new_decision,
                        "evidence": tuple(new_evidence),
                    }
                )
            )
            kept_ids.add(el.element_id)

        for added in added_elements:
            reviewed_elements.append(UniversalElement.model_validate(added.model_dump(mode="python")))
            kept_ids.add(added.element_id)

        reviewed_propositions: list[QualifiedProposition] = []
        for prop in snapshot.propositions:
            if prop.proposition_id in rejected_props:
                continue
            if prop.subject_element_id not in kept_ids:
                continue
            if prop.target_element_id is not None and prop.target_element_id not in kept_ids:
                continue

            explicitly_requested = (
                approved_proposition_ids is not None
                and prop.proposition_id in approved_proposition_ids
            )
            if prop.status in _NON_AUTO_VERIFIABLE_STATUSES:
                if explicitly_requested:
                    raise ValueError(
                        f"Proposition '{prop.proposition_id}' has epistemic status "
                        f"'{prop.status.value}' and cannot be converted to VERIFIED."
                    )
                # Preserve NEGATED / UNKNOWN / CONFLICTING status untouched!
                prop_status = prop.status
                prop_decision = prop.expert_decision
            elif approved_proposition_ids is None or explicitly_requested:
                prop_status = EpistemicStatus.VERIFIED
                prop_decision = ExpertDecisionStatus.APPROVED
            else:
                prop_status = prop.status
                prop_decision = prop.expert_decision

            reviewed_propositions.append(
                QualifiedProposition.model_validate(
                    {
                        **prop.model_dump(mode="python"),
                        "status": prop_status,
                        "expert_decision": prop_decision,
                    }
                )
            )

        # Statements keep their own evidence through approval; a rejected statement also
        # disappears from the fact field that quotes it.
        rejected_stmts = rejected_statement_ids or set()
        unknown_stmts = rejected_stmts - {s.statement_id for s in snapshot.grounded_statements}
        if unknown_stmts:
            raise ValueError(f"Unknown statement ids: {sorted(unknown_stmts)}.")
        dropped_texts = {
            (s.kind, s.text)
            for s in snapshot.grounded_statements
            if s.statement_id in rejected_stmts
        }
        reviewed_statements: list[GroundedTechnicalStatement] = []
        for stmt in snapshot.grounded_statements:
            if stmt.statement_id in rejected_stmts:
                continue
            if stmt.related_element_id is not None and stmt.related_element_id not in kept_ids:
                continue
            if stmt.status in _NON_AUTO_VERIFIABLE_STATUSES:
                reviewed_statements.append(stmt)
                continue
            reviewed_statements.append(
                GroundedTechnicalStatement.model_validate(
                    {
                        **stmt.model_dump(mode="python"),
                        "status": EpistemicStatus.VERIFIED,
                        "expert_decision": (
                            stmt.expert_decision
                            if stmt.expert_decision == ExpertDecisionStatus.EDITED
                            else ExpertDecisionStatus.APPROVED
                        ),
                    }
                )
            )

        def _kept(kind: str, text: str | None) -> str | None:
            return None if text is None or (kind, text) in dropped_texts else text

        return TechnicalKnowledgeSnapshot.model_validate(
            {
                "project_key": snapshot.project_key,
                "version_number": snapshot.version_number + 1,
                "title": snapshot.title,
                "technical_field": snapshot.technical_field,
                "summary": snapshot.summary,
                "technical_problem": _kept("technical_problem", snapshot.technical_problem),
                "technical_effect": _kept("technical_effect", snapshot.technical_effect),
                "operating_principle": _kept(
                    "operating_principle", snapshot.operating_principle
                ),
                "process_steps": tuple(
                    s for s in snapshot.process_steps if ("process_step", s) not in dropped_texts
                ),
                "alternatives": tuple(
                    a
                    for a in snapshot.alternatives
                    if ("alternative_embodiment", a) not in dropped_texts
                ),
                "grounded_statements": tuple(reviewed_statements),
                "elements": clean_hierarchy(tuple(reviewed_elements)),
                "propositions": tuple(reviewed_propositions),
                "approved_by": expert_id,
            }
        )

    @staticmethod
    def _apply_expert_edits(
        snapshot: TechnicalKnowledgeSnapshot,
        *,
        expert_id: str,
        updated_properties: dict[str, str],
        updated_propositions: dict[str, str],
        stated_elements: tuple[AddedElement, ...],
        stated_properties: tuple[AddedProperty, ...],
        stated_propositions: tuple[AddedProposition, ...],
    ) -> TechnicalKnowledgeSnapshot:
        """Apply property, relation and element corrections with expert-statement evidence."""
        if not (
            updated_properties
            or updated_propositions
            or stated_elements
            or stated_properties
            or stated_propositions
        ):
            return snapshot

        def _evidence(statement: str):
            return make_expert_statement_evidence(expert_id=expert_id, statement=statement)

        known_props = {p.property_id for e in snapshot.elements for p in e.properties}
        known_pids = {p.proposition_id for p in snapshot.propositions}
        if missing := sorted(set(updated_properties) - known_props):
            raise ValueError(f"Unknown property ids: {missing}.")
        if missing := sorted(set(updated_propositions) - known_pids):
            raise ValueError(f"Unknown proposition ids: {missing}.")

        elements = [
            *snapshot.elements,
            *(
                UniversalElement(
                    element_id=added.element_id,
                    canonical_name=added.canonical_name,
                    category=added.category,
                    reference_numbers=(
                        (added.reference_number,) if added.reference_number else ()
                    ),
                    technical_function=added.technical_function,
                    evidence=(_evidence(added.statement),),
                )
                for added in stated_elements
            ),
        ]
        element_ids = {e.element_id for e in elements}
        for item in (*stated_properties,):
            if item.element_id not in element_ids:
                raise ValueError(f"Unknown element '{item.element_id}' for added property.")

        edited: list[UniversalElement] = []
        for el in elements:
            props: list[TypedProperty] = []
            for prop in el.properties:
                if prop.property_id not in updated_properties:
                    props.append(prop)
                    continue
                value = updated_properties[prop.property_id].strip()
                props.append(
                    TypedProperty.model_validate(
                        {
                            **prop.model_dump(mode="python"),
                            "value": value,
                            # The old number no longer describes the corrected value.
                            "quantity": None if value != prop.value else prop.quantity,
                            "status": EpistemicStatus.EXTRACTED_UNVERIFIED,
                            "evidence": (
                                _evidence(property_update_statement(prop.property_id, value)),
                            ),
                        }
                    )
                )
            for number, item in enumerate(
                (i for i in stated_properties if i.element_id == el.element_id), start=1
            ):
                props.append(
                    TypedProperty.model_validate(
                        {
                            "property_id": (
                                f"{el.element_id}-expert-v{snapshot.version_number}-{number}"
                            ),
                            "name": item.name,
                            "property_type": item.property_type,
                            "value": item.value,
                            "quantity": (
                                {"value": item.value, "unit": item.unit} if item.unit else None
                            ),
                            "condition": item.condition,
                            "evidence": (_evidence(item.statement),),
                        }
                    )
                )
            edited.append(
                el
                if tuple(props) == el.properties
                else UniversalElement.model_validate(
                    {**el.model_dump(mode="python"), "properties": tuple(props)}
                )
            )

        propositions = [
            prop
            if prop.proposition_id not in updated_propositions
            else QualifiedProposition.model_validate(
                {
                    **prop.model_dump(mode="python"),
                    "object_value": updated_propositions[prop.proposition_id].strip(),
                    "status": EpistemicStatus.EXTRACTED_UNVERIFIED,
                    "evidence": (
                        _evidence(
                            proposition_update_statement(
                                prop.proposition_id,
                                updated_propositions[prop.proposition_id].strip(),
                            )
                        ),
                    ),
                }
            )
            for prop in snapshot.propositions
        ]
        for number, item in enumerate(stated_propositions, start=1):
            propositions.append(
                QualifiedProposition(
                    proposition_id=f"prop-expert-v{snapshot.version_number}-{number}",
                    subject_element_id=item.subject_element_id,
                    predicate=item.predicate,
                    object_value=item.object_value,
                    target_element_id=item.target_element_id,
                    relation_type=RelationType(item.relation_type),
                    condition=item.condition,
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    evidence=(_evidence(item.statement),),
                )
            )
        return TechnicalKnowledgeSnapshot.model_validate(
            {
                **snapshot.model_dump(mode="python"),
                "elements": tuple(edited),
                "propositions": tuple(propositions),
            }
        )


@dataclass(frozen=True, slots=True)
class MissingInfoQuestion:
    question_key: str
    priority: Literal["critical", "high", "medium", "low"]
    element_id: str | None
    question_text: str
    alternatives: tuple[str, ...] = ()
    status: Literal["open", "answered", "resolved", "dismissed"] = "open"
    answer_text: str | None = None
    answered_by: str | None = None
    rationale: str = ""


class MissingInfoQuestionService:
    """Prioritize missing/ambiguous technical info and apply versioned expert answers."""

    def generate_questions(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        issues: tuple[ReconciliationIssue, ...],
        *,
        vocabulary: ControlledVocabulary = DEFAULT_CONTROLLED_VOCABULARY,
        ask_from_templates: bool = True,
    ) -> tuple[MissingInfoQuestion, ...]:
        """``ask_from_templates`` adds one stock question per element about its properties.

        A model that has read the elements asks about real gaps instead.
        """
        questions: list[MissingInfoQuestion] = []
        seen_keys: set[str] = set()

        # Category-Profile guided missing-property detection (non-blocking medium priority;
        # asks only properties meaningful for the element's actual category profile!)
        profiles_by_cat = {c.category_name.lower(): c for c in vocabulary.categories}
        for el in snapshot.elements if ask_from_templates else ():
            prof = profiles_by_cat.get(el.category.strip().lower())
            if prof is None or el.category.strip().lower() == "general_component":
                continue
            existing_prop_names = {p.name.strip().lower() for p in el.properties}
            missing_expected = [
                pname
                for pname in prof.expected_property_names
                if pname.lower() not in existing_prop_names
            ]
            if missing_expected:
                qkey = f"q:cat_profile:{el.element_id}"
                if qkey not in seen_keys:
                    seen_keys.add(qkey)
                    questions.append(
                        MissingInfoQuestion(
                            question_key=qkey,
                            priority="medium",
                            element_id=el.element_id,
                            question_text=(
                                f"'{el.canonical_name}' ({prof.category_name}) unsuru için "
                                f"kategori profilinde beklenen şu özellikler belirtilmemiş: "
                                f"{', '.join(missing_expected)}. Mevcut buluşta bu özelliklerden "
                                "kritik olanları paylaşır mısınız?"
                            ),
                        )
                    )

        for kind, value, prompt in (
            (
                "technical_problem",
                snapshot.technical_problem,
                "Buluşun çözdüğü teknik problem kaynaklarda açıkça doğrulanamadı. "
                "Problemi kısaca belirtir misiniz?",
            ),
            (
                "technical_effect",
                snapshot.technical_effect,
                "Buluşun sağladığı teknik etki kaynaklarda açıkça doğrulanamadı. "
                "Etkiyi kısaca belirtir misiniz?",
            ),
        ):
            if not value:
                questions.append(
                    MissingInfoQuestion(
                        question_key=f"q:{kind}",
                        priority="medium",
                        element_id=None,
                        question_text=prompt,
                    )
                )

        if not snapshot.operating_principle:
            questions.append(
                MissingInfoQuestion(
                    question_key="q:operating_principle",
                    priority="medium",
                    element_id=None,
                    question_text=(
                        "Buluşun genel çalışma prensibini ve temel süreç adımlarını "
                        "kısaca açıklar mısınız?"
                    ),
                    alternatives=(
                        "Sürekli algılama ve gerçek zamanlı veri işleme prensibi",
                        "Periyodik örnekleme ve eşik tabanlı kontrol prensibi",
                    ),
                )
            )

        for issue in issues:
            el_id = issue.related_element_ids[0] if issue.related_element_ids else None
            if issue.kind == "missing_information":
                questions.append(
                    MissingInfoQuestion(
                        question_key=f"q:missing_fn:{el_id or issue.issue_id}",
                        priority="high",
                        element_id=el_id,
                        question_text=(
                            f"{issue.description} Bu unsurun mevcut buluştaki kesin "
                            "teknik işlevi nedir?"
                        ),
                    )
                )
            elif issue.kind == "contradictory_property":
                # Encode target predicate in question_key so resolution ONLY touches
                # the conflicting predicate and never deletes unrelated propositions!
                pred_m = re.search(r"\([^,]+,\s*([^)]+)\)", issue.description)
                pred_slug = (
                    re.sub(r"[^a-z0-9_]+", "_", pred_m.group(1).strip().lower()).strip("_")
                    if pred_m
                    else issue.issue_id
                )
                questions.append(
                    MissingInfoQuestion(
                        question_key=f"q:conflict:{pred_slug}:{issue.issue_id}",
                        priority="high",
                        element_id=el_id,
                        question_text=(
                            f"Çelişki tespit edildi: {issue.description} "
                            "Hangi değer veya çalışma koşulu geçerlidir?"
                        ),
                    )
                )
            elif issue.kind == "reference_number_mismatch":
                questions.append(
                    MissingInfoQuestion(
                        question_key=f"q:ref:{issue.issue_id}",
                        priority="medium",
                        element_id=el_id,
                        question_text=(
                            f"{issue.description} Doğru referans numarası eşleşmesini onaylayın."
                        ),
                    )
                )

        for el in snapshot.elements if ask_from_templates else ():
            if not el.properties:
                questions.append(
                    MissingInfoQuestion(
                        question_key=f"q:props:{el.element_id}",
                        priority="low",
                        element_id=el.element_id,
                        question_text=(
                            f"'{el.canonical_name}' ({el.element_id}) için belirtilmesi gereken "
                            "yapısal, malzeme, boyut veya çalışma koşulu özelliği var mı?"
                        ),
                    )
                )

        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        return tuple(sorted(questions, key=lambda q: (priority_order[q.priority], q.question_key)))

    def has_blocking_gaps(self, questions: tuple[MissingInfoQuestion, ...]) -> bool:
        """Prevent forced claim generation while high-priority gaps remain unresolved."""
        return any(q.priority in ("critical", "high") and q.status == "open" for q in questions)

    def apply_expert_answer(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        *,
        question_key: str,
        element_id: str | None,
        answer_text: str,
        expert_id: str,
    ) -> TechnicalKnowledgeSnapshot:
        """Apply a versioned expert answer to the exact target record & invalidate prior approval.

        - ``q:ref:*`` updates the element's ``reference_numbers`` directly.
        - ``q:conflict:*`` resolves conflicting propositions for the target element.
        - ``q:missing_fn:*`` updates the element's ``technical_function``.
        - ``q:operating_principle`` updates ``snapshot.operating_principle``.
        - Technical changes clear ``approved_by`` so the modified snapshot requires re-approval.
        """
        if not answer_text.strip() or not expert_id.strip():
            raise ValueError("answer_text and expert_id are required.")

        cleaned_answer = answer_text.strip()
        ev = make_expert_statement_evidence(
            expert_id=expert_id,
            statement=f"Q&A [{question_key}]: {cleaned_answer}",
        )
        new_elements = list(snapshot.elements)
        new_propositions = list(snapshot.propositions)

        new_statements = list(snapshot.grounded_statements)

        new_facts = {
            "technical_problem": snapshot.technical_problem,
            "technical_effect": snapshot.technical_effect,
            "operating_principle": snapshot.operating_principle,
        }
        fact_kind = question_key.removeprefix("q:")
        if fact_kind in new_facts:
            new_facts[fact_kind] = cleaned_answer
            new_statements = [s for s in new_statements if s.kind != fact_kind]
            new_statements.append(
                GroundedTechnicalStatement(
                    statement_id=f"stmt-{fact_kind}-qa-{snapshot.version_number + 1}",
                    kind=fact_kind,  # type: ignore[arg-type]
                    text=cleaned_answer,
                    status=EpistemicStatus.VERIFIED,
                    expert_decision=ExpertDecisionStatus.EDITED,
                    evidence=(ev,),
                )
            )
        elif question_key.startswith("q:ref:") and element_id is not None:
            ref_matches = re.findall(r"\b(\d{1,4}[a-z]?)\b", cleaned_answer)
            if not ref_matches:
                raise ValueError(
                    "Reference number answer must contain a valid numeral (e.g. '20')."
                )
            new_refs = tuple(dict.fromkeys(ref_matches))
            new_elements = [
                UniversalElement.model_validate(
                    {
                        **el.model_dump(mode="python"),
                        "reference_numbers": new_refs,
                        "expert_decision": ExpertDecisionStatus.EDITED,
                        "evidence": (*el.evidence, ev),
                    }
                )
                if el.element_id == element_id
                else el
                for el in snapshot.elements
            ]
        elif question_key.startswith("q:conflict:") and element_id is not None:
            # Resolve ONLY propositions matching BOTH element_id AND the conflicting predicate,
            # preserving all unrelated propositions on the same element untouched!
            q_parts = question_key.split(":")
            target_pred_slug = q_parts[2] if len(q_parts) >= 4 else None
            kept_props: list[QualifiedProposition] = []
            resolved_pred = target_pred_slug or "resolved_property"
            for prop in snapshot.propositions:
                prop_pred_slug = re.sub(
                    r"[^a-z0-9_]+", "_", prop.predicate.strip().lower()
                ).strip("_")
                same_predicate = (
                    target_pred_slug is None or prop_pred_slug == target_pred_slug
                )
                if (
                    prop.subject_element_id == element_id
                    and same_predicate
                    and prop.status
                    in (
                        EpistemicStatus.CONFLICTING,
                        EpistemicStatus.EXTRACTED_UNVERIFIED,
                        EpistemicStatus.NEGATED,
                    )
                ):
                    resolved_pred = prop.predicate
                    continue
                kept_props.append(prop)
            kept_props.append(
                QualifiedProposition(
                    proposition_id=f"prop-resolved-{element_id}-{snapshot.version_number + 1}",
                    subject_element_id=element_id,
                    predicate=resolved_pred,
                    object_value=cleaned_answer,
                    status=EpistemicStatus.VERIFIED,
                    expert_decision=ExpertDecisionStatus.EDITED,
                    evidence=(ev,),
                )
            )
            new_propositions = kept_props
        elif element_id is not None:
            updated_list: list[UniversalElement] = []
            for el in snapshot.elements:
                if el.element_id != element_id:
                    updated_list.append(el)
                    continue
                if question_key.startswith("q:missing_fn:"):
                    updated_list.append(
                        UniversalElement.model_validate(
                            {
                                **el.model_dump(mode="python"),
                                "technical_function": cleaned_answer,
                                "status": EpistemicStatus.VERIFIED,
                                "expert_decision": ExpertDecisionStatus.EDITED,
                                "evidence": (*el.evidence, ev),
                            }
                        )
                    )
                else:
                    new_prop = TypedProperty(
                        property_id=f"{el.element_id}-qa-{len(el.properties) + 1}",
                        name="expert_clarification",
                        property_type="functional",
                        value=cleaned_answer,
                        status=EpistemicStatus.VERIFIED,
                        expert_decision=ExpertDecisionStatus.APPROVED,
                        evidence=(ev,),
                    )
                    updated_list.append(
                        UniversalElement.model_validate(
                            {
                                **el.model_dump(mode="python"),
                                "properties": (*el.properties, new_prop),
                                "evidence": (*el.evidence, ev),
                            }
                        )
                    )
            new_elements = updated_list

        return TechnicalKnowledgeSnapshot.model_validate(
            {
                **snapshot.model_dump(mode="python"),
                "version_number": snapshot.version_number + 1,
                **new_facts,
                "grounded_statements": tuple(new_statements),
                "elements": tuple(new_elements),
                "propositions": tuple(new_propositions),
                # Technical knowledge changed -> clear previous snapshot approval!
                "approved_by": None,
            }
        )
