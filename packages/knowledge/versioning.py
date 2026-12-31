"""Snapshot-to-snapshot continuity: stable identities, expert edits, and precise change sets."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from packages.domain.enums import EvidenceType
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    GroundedTechnicalStatement,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
    clean_hierarchy,
)

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def _key(text: str) -> str:
    return " ".join(text.translate(_TR_LOWER).lower().split())


def _digest(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _property_content(prop: TypedProperty) -> dict[str, Any]:
    return {
        "name": prop.name,
        "value": prop.value,
        "quantity": prop.quantity.model_dump(mode="json") if prop.quantity else None,
        "condition": prop.condition,
        "alternative": prop.alternative_embodiment,
        "status": prop.status.value,
    }


def _proposition_content(prop: QualifiedProposition) -> dict[str, Any]:
    return {
        "subject": prop.subject_element_id,
        "predicate": prop.predicate,
        "object": prop.object_value,
        "target": prop.target_element_id,
        "unit": prop.unit,
        "condition": prop.condition,
        "alternative": prop.alternative_embodiment,
        "status": prop.status.value,
    }


def element_fingerprint(snapshot: TechnicalKnowledgeSnapshot, element_id: str) -> str | None:
    """Technical meaning of one element, including its verified relations.

    Evidence and version numbers are excluded: re-reading the same fact is not a change.
    """
    element = next((e for e in snapshot.elements if e.element_id == element_id), None)
    if element is None:
        return None
    return _digest(
        {
            "name": _key(element.canonical_name),
            "category": element.category,
            "references": sorted(element.reference_numbers),
            "function": element.technical_function,
            # Absent for a top-level element, so older snapshots keep their fingerprint.
            **({"parent": element.parent_element_id} if element.parent_element_id else {}),
            "basis": element.basis.value,
            "status": element.status.value,
            "properties": sorted(
                (_digest(_property_content(p)) for p in element.properties),
            ),
            "propositions": sorted(
                _digest(_proposition_content(p))
                for p in snapshot.propositions
                if element_id in (p.subject_element_id, p.target_element_id)
            ),
        }
    )


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    """Exactly what changed between two snapshots of the same project."""

    element_ids: frozenset[str]
    property_ids: frozenset[str]
    proposition_ids: frozenset[str]
    statement_kinds: frozenset[str]
    changed_process_steps: frozenset[str]

    @property
    def is_empty(self) -> bool:
        return not (
            self.element_ids
            or self.property_ids
            or self.proposition_ids
            or self.statement_kinds
        )

    def node_keys(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    *(f"el:{i}" for i in self.element_ids),
                    *(f"property:{i}" for i in self.property_ids),
                    *(f"proposition:{i}" for i in self.proposition_ids),
                    *(f"statement:{k}" for k in self.statement_kinds),
                }
            )
        )


def diff_snapshots(
    old: TechnicalKnowledgeSnapshot, new: TechnicalKnowledgeSnapshot
) -> SnapshotDiff:
    ids = {e.element_id for e in (*old.elements, *new.elements)}
    changed_elements = {
        i for i in ids if element_fingerprint(old, i) != element_fingerprint(new, i)
    }

    def _props(s: TechnicalKnowledgeSnapshot) -> dict[str, str]:
        return {
            p.property_id: _digest(_property_content(p)) for e in s.elements for p in e.properties
        }

    def _relations(s: TechnicalKnowledgeSnapshot) -> dict[str, str]:
        return {p.proposition_id: _digest(_proposition_content(p)) for p in s.propositions}

    def _changed(a: dict[str, str], b: dict[str, str]) -> frozenset[str]:
        return frozenset(k for k in {*a, *b} if a.get(k) != b.get(k))

    kinds = set()
    for kind, attr in (
        ("technical_problem", "technical_problem"),
        ("technical_effect", "technical_effect"),
        ("operating_principle", "operating_principle"),
        ("process_step", "process_steps"),
        ("alternative_embodiment", "alternatives"),
    ):
        if getattr(old, attr) != getattr(new, attr):
            kinds.add(kind)
    if (old.title, old.technical_field, old.summary) != (
        new.title,
        new.technical_field,
        new.summary,
    ):
        kinds.add("title")
    return SnapshotDiff(
        element_ids=frozenset(changed_elements),
        property_ids=_changed(_props(old), _props(new)),
        proposition_ids=_changed(_relations(old), _relations(new)),
        statement_kinds=frozenset(kinds),
        changed_process_steps=frozenset(set(old.process_steps) ^ set(new.process_steps)),
    )


def stabilize_identities(
    previous: TechnicalKnowledgeSnapshot,
    elements: tuple[UniversalElement, ...],
    propositions: tuple[QualifiedProposition, ...],
    statements: tuple[GroundedTechnicalStatement, ...],
) -> tuple[
    tuple[UniversalElement, ...],
    tuple[QualifiedProposition, ...],
    tuple[GroundedTechnicalStatement, ...],
]:
    """Reuse earlier element ids for the same technical element after re-extraction.

    A match needs the same name, or the same reference numeral with an overlapping name.
    Anything less certain stays a new element for the expert to reconcile.
    """
    taken: set[str] = set()
    mapping: dict[str, str] = {}
    for element in elements:
        names = {_key(element.canonical_name), *(_key(a) for a in element.aliases)}
        words = {w for n in names for w in n.split() if len(w) > 2}
        best: str | None = None
        for old in previous.elements:
            if old.element_id in taken:
                continue
            old_names = {_key(old.canonical_name), *(_key(a) for a in old.aliases)}
            shares_reference = bool(set(element.reference_numbers) & set(old.reference_numbers))
            reference_conflict = bool(
                element.reference_numbers and old.reference_numbers and not shares_reference
            )
            if names & old_names and not reference_conflict:
                best = old.element_id
                break
            old_words = {w for n in old_names for w in n.split() if len(w) > 2}
            if shares_reference and words & old_words:
                best = best or old.element_id
        if best is not None:
            mapping[element.element_id] = best
            taken.add(best)
    # An unmatched new element must not collide with an id that now means something else.
    for element in elements:
        if element.element_id in mapping:
            continue
        candidate, number = element.element_id, 2
        while candidate in taken or candidate in {e.element_id for e in previous.elements}:
            candidate = f"{element.element_id}-n{number}"
            number += 1
        mapping[element.element_id] = candidate
        taken.add(candidate)

    return (
        tuple(
            e.model_copy(
                update={
                    "element_id": mapping[e.element_id],
                    "parent_element_id": mapping.get(e.parent_element_id or ""),
                }
            )
            for e in elements
        ),
        tuple(
            p.model_copy(
                update={
                    "subject_element_id": mapping.get(p.subject_element_id, p.subject_element_id),
                    "target_element_id": (
                        mapping.get(p.target_element_id, p.target_element_id)
                        if p.target_element_id
                        else None
                    ),
                }
            )
            for p in propositions
        ),
        tuple(
            s.model_copy(
                update={
                    "related_element_id": (
                        mapping.get(s.related_element_id, s.related_element_id)
                        if s.related_element_id
                        else None
                    )
                }
            )
            for s in statements
        ),
    )


def _is_expert_stated(item: Any) -> bool:
    return any(ev.evidence_type == EvidenceType.USER_STATEMENT for ev in item.evidence)


def carry_expert_statements(
    previous: TechnicalKnowledgeSnapshot,
    elements: tuple[UniversalElement, ...],
    propositions: tuple[QualifiedProposition, ...],
) -> tuple[tuple[UniversalElement, ...], tuple[QualifiedProposition, ...]]:
    """Keep explicit expert corrections when documents are extracted again."""
    old_by_id = {e.element_id: e for e in previous.elements}
    merged: list[UniversalElement] = []
    for element in elements:
        old = old_by_id.get(element.element_id)
        if old is None:
            merged.append(element)
            continue
        expert_props = [p for p in old.properties if _is_expert_stated(p)]
        replaced = {p.name for p in expert_props} | {p.property_id for p in expert_props}
        update: dict[str, Any] = {}
        if expert_props:
            update["properties"] = (
                *(
                    p
                    for p in element.properties
                    if p.name not in replaced and p.property_id not in replaced
                ),
                *expert_props,
            )
        if old.expert_decision == ExpertDecisionStatus.EDITED and _is_expert_stated(old):
            expert_evidence = tuple(
                ev for ev in old.evidence if ev.evidence_type == EvidenceType.USER_STATEMENT
            )
            update.update(
                canonical_name=old.canonical_name,
                technical_function=old.technical_function,
                parent_element_id=old.parent_element_id,
                evidence=(*element.evidence, *expert_evidence),
            )
        merged.append(element.model_copy(update=update) if update else element)

    present = {e.element_id for e in merged}
    merged.extend(
        e.model_copy(update={"status": EpistemicStatus.EXTRACTED_UNVERIFIED})
        for e in previous.elements
        if e.element_id not in present
        and all(ev.evidence_type == EvidenceType.USER_STATEMENT for ev in e.evidence)
    )
    present = {e.element_id for e in merged}
    expert_relations = [
        p
        for p in previous.propositions
        if _is_expert_stated(p)
        and p.subject_element_id in present
        and (p.target_element_id is None or p.target_element_id in present)
    ]
    overridden = {(p.subject_element_id, _key(p.predicate)) for p in expert_relations}
    kept_ids = {p.proposition_id for p in expert_relations}
    relations = (
        *(
            p
            for p in propositions
            if (p.subject_element_id, _key(p.predicate)) not in overridden
            and p.proposition_id not in kept_ids
        ),
        *expert_relations,
    )
    return clean_hierarchy(tuple(merged)), relations
