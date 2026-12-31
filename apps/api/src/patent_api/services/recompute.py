"""Selective recomputation: mark only what a change reaches, carry everything else forward."""

from collections.abc import Iterable
from typing import Any

from packages.drafting.claims import ClaimDraft, ProtectionStrategy, ProtectionTarget
from packages.drafting.specification import SpecificationSection
from packages.graphs.workflow import DependencyTracker
from packages.knowledge.representation import EpistemicStatus, TechnicalKnowledgeSnapshot
from packages.knowledge.versioning import SnapshotDiff, diff_snapshots, element_fingerprint
from packages.validation.claim_validator import DeterministicClaimValidator
from patent_api.repositories.project_repository import PostgresProjectRepository
from patent_api.services.workspace_rules import approved_term_map, next_decision_version

_LAYER = {
    "element": 0,
    "property": 0,
    "proposition": 0,
    "statement": 0,
    "query": 1,
    "terminology": 2,
    "target": 3,
    "strategy": 4,
    "module": 5,
    "claim": 6,
    "claim_draft": 7,
    "section": 8,
}
# A stale specification section is regenerated later and never blocks claim approval.
CLAIM_INPUT_NODE_TYPES = frozenset(
    {"query", "terminology", "target", "strategy", "module", "claim", "claim_draft"}
)


def _load(raw: Any) -> TechnicalKnowledgeSnapshot:
    return TechnicalKnowledgeSnapshot.model_validate(raw, strict=False)


def claim_blocking_stale_keys(nodes: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(
        n["node_key"] for n in nodes if n["stale"] and n["node_type"] in CLAIM_INPUT_NODE_TYPES
    )


def _targets_touched(targets: Iterable[ProtectionTarget], diff: SnapshotDiff) -> bool:
    return any(
        set(t.element_ids) & diff.element_ids
        or set(t.proposition_ids) & diff.proposition_ids
        or set(t.process_steps) & diff.changed_process_steps
        for t in targets
    )


def sync_knowledge_nodes(
    repo: PostgresProjectRepository, *, project_id: int, snapshot: TechnicalKnowledgeSnapshot
) -> None:
    """Expose properties, relations and statements as first-class dependency inputs."""
    existing = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project_id)}

    def _save(node_type: str, key: str, upstream: list[str], stale: bool | None = None) -> None:
        current = existing.get(key)
        repo.save_dependency_node(
            project_id=project_id,
            node_type=node_type,
            node_key=key,
            version_number=int(current["version_number"]) if current else 1,
            stale=bool(current["stale"]) if current and stale is None else bool(stale),
            upstream_keys=upstream,
        )

    property_keys: list[str] = []
    proposition_keys = [f"proposition:{p.proposition_id}" for p in snapshot.propositions]
    for key in proposition_keys:
        _save("proposition", key, [], stale=False)
    for element in snapshot.elements:
        own = [f"property:{p.property_id}" for p in element.properties]
        property_keys += own
        for key in own:
            _save("property", key, [], stale=False)
        el_key = f"el:{element.element_id}"
        _save("element", el_key, [], stale=False)
        inputs = [
            el_key,
            *own,
            *(
                f"proposition:{p.proposition_id}"
                for p in snapshot.propositions
                if element.element_id in (p.subject_element_id, p.target_element_id)
            ),
        ]
        for key in (
            f"query:{element.element_id}",
            *(f"query:{rep}:{element.element_id}" for rep in "ABC"),
        ):
            if key in existing:
                _save("query", key, inputs)
    kinds = sorted({s.kind for s in snapshot.grounded_statements})
    for kind in kinds:
        _save("statement", f"statement:{kind}", [], stale=False)
    repo.delete_dependency_nodes(
        project_id=project_id,
        node_types=["property", "proposition", "statement"],
        keep_keys=[*property_keys, *proposition_keys, *(f"statement:{k}" for k in kinds)],
    )


def sync_claim_nodes(
    repo: PostgresProjectRepository,
    *,
    project_id: int,
    strategy: ProtectionStrategy,
    draft: ClaimDraft,
) -> None:
    """Record which facts each protection target, claim module and claim depends on."""
    known = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project_id)}
    keep: list[str] = []

    def _save(node_type: str, key: str, upstream: Iterable[str]) -> None:
        current = known.get(key)
        saved = repo.save_dependency_node(
            project_id=project_id,
            node_type=node_type,
            node_key=key,
            version_number=(int(current["version_number"]) + 1) if current else 1,
            stale=False,
            upstream_keys=[u for u in dict.fromkeys(upstream) if u in known],
        )
        known[key] = saved
        keep.append(key)

    target_keys: list[str] = []
    for target in strategy.targets:
        key = f"target:{target.target_id}"
        _save(
            "target",
            key,
            [
                *(f"term:{e}" for e in target.element_ids),
                *(f"el:{e}" for e in target.element_ids),
                *(f"proposition:{p}" for p in target.proposition_ids),
                *(["statement:process_step"] if target.process_steps else []),
            ],
        )
        target_keys.append(key)
    _save("strategy", "strategy:active", target_keys)
    claim_keys: list[str] = []
    for claim in draft.claims:
        module_keys = []
        for module in claim.modules:
            key = f"module:{module.module_id}"
            _save("module", key, [f"target:{t}" for t in module.target_ids])
            module_keys.append(key)
        key = f"claim:{claim.claim_id}"
        _save(
            "claim", key, [*module_keys, *(f"claim:{c}" for c in claim.depends_on_claim_ids)]
        )
        claim_keys.append(key)
    _save("claim_draft", "claim_draft:active", ["strategy:active", *claim_keys])
    repo.delete_dependency_nodes(
        project_id=project_id,
        node_types=["target", "module", "claim"],
        keep_keys=keep,
    )


_SECTION_STATEMENTS = {
    "technical_problem_and_objective": ("technical_problem", "technical_effect"),
    "operating_principle": ("operating_principle", "process_step"),
    "embodiments_and_alternatives": ("alternative_embodiment",),
    "abstract": ("technical_effect",),
}
_ELEMENT_SECTIONS = frozenset(
    {"summary_of_invention", "reference_numerals", "detailed_description", "abstract"}
)


def sync_section_nodes(
    repo: PostgresProjectRepository,
    *,
    project_id: int,
    sections: Iterable[SpecificationSection],
) -> None:
    known = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project_id)}
    for section in sections:
        upstream = [
            f"statement:{k}" for k in _SECTION_STATEMENTS.get(section.section_key, ())
        ]
        if section.section_key in _ELEMENT_SECTIONS:
            upstream += [f"term:{e}" for e in section.element_ids]
        if section.section_key == "detailed_description":
            upstream += [f"proposition:{p}" for p in section.proposition_ids]
        if section.section_key == "claims":
            upstream.append("claim_draft:active")
        key = f"section:{section.section_key}"
        current = known.get(key)
        repo.save_dependency_node(
            project_id=project_id,
            node_type="section",
            node_key=key,
            version_number=(int(current["version_number"]) + 1) if current else 1,
            stale=False,
            upstream_keys=[u for u in upstream if u in known],
        )


def propagate_change(
    repo: PostgresProjectRepository,
    *,
    project_id: int,
    old: TechnicalKnowledgeSnapshot,
    new: TechnicalKnowledgeSnapshot,
    trigger: str,
) -> tuple[str, ...]:
    """Mark exactly the outputs a knowledge change reaches and log the reason."""
    diff = diff_snapshots(old, new)
    if diff.is_empty:
        return ()
    nodes = sorted(
        repo.list_dependency_nodes(project_id=project_id),
        key=lambda d: (_LAYER.get(d["node_type"], 99), d["node_key"]),
    )
    tracker = DependencyTracker()
    pending = list(nodes)
    known: set[str] = set()
    while pending:  # Claims depend on other claims, so one layer can need several passes.
        ready = [
            n
            for n in pending
            if all(u in known or not _has(nodes, u) for u in n["upstream_keys"])
        ]
        if not ready:
            raise ValueError("Cyclic dependency nodes found in the workspace.")
        for node in ready:
            tracker.register(
                node_key=node["node_key"],
                node_type=node["node_type"],
                upstream_keys=tuple(u for u in node["upstream_keys"] if u in known),
                version=int(node["version_number"]),
            )
            tracker.get(node["node_key"]).stale = bool(node["stale"])
            known.add(node["node_key"])
        pending = [n for n in pending if n["node_key"] not in known]

    affected: set[str] = set()
    changed = [k for k in diff.node_keys() if k in known]
    for key in changed:
        affected.update(tracker.mark_updated(key))
    affected -= set(changed)
    # A search or term that never existed is missing, not outdated, and must not block.
    produced = {
        *(f"query:{r['element_id']}" for r in repo.list_retrieval_runs(project_id=project_id)),
        *(
            f"term:{t['element_id']}"
            for t in repo.list_terminology_decisions(project_id=project_id)
        ),
    }
    for key in list(affected):
        if key.startswith(("query:", "term:")):
            kind, element_id = key.split(":", 1)[0], key.rsplit(":", 1)[-1]
            if f"{kind}:{element_id}" not in produced:
                tracker.get(key).stale = False
                affected.discard(key)

    for node in tracker.all_nodes():
        repo.save_dependency_node(
            project_id=project_id,
            node_type=node.node_type,
            node_key=node.node_key,
            version_number=node.version,
            stale=node.stale,
            upstream_keys=list(node.upstream_keys),
        )
    repo.mark_terminology_stale(project_id=project_id, element_ids=sorted(diff.element_ids))
    if diff.element_ids:
        repo.mark_prior_art_stale(project_id=project_id)
    strategy = repo.get_latest_strategy(project_id=project_id)
    if strategy is not None:
        targets = tuple(
            ProtectionTarget.model_validate(t, strict=False) for t in strategy["targets"]
        )
        if _targets_touched(targets, diff) or "title" in diff.statement_kinds:
            repo.mark_strategies_and_drafts_stale(project_id=project_id)
    repo.mark_specifications_stale(project_id=project_id)
    repo.record_recompute_event(
        project_id=project_id,
        trigger_action=trigger,
        changed_node_keys=list(diff.node_keys()),
        stale_node_keys=sorted(affected),
        before_summary={
            "analysis_version": old.version_number,
            "functions": {
                e.element_id: e.technical_function
                for e in old.elements
                if e.element_id in diff.element_ids
            },
        },
        after_summary={
            "analysis_version": new.version_number,
            "functions": {
                e.element_id: e.technical_function
                for e in new.elements
                if e.element_id in diff.element_ids
            },
        },
    )
    return tuple(sorted(affected))


def _has(nodes: list[dict[str, Any]], key: str) -> bool:
    return any(n["node_key"] == key for n in nodes)


def _only_got_a_numeral(
    before: TechnicalKnowledgeSnapshot, after: TechnicalKnowledgeSnapshot, element_id: str
) -> bool:
    """A part that had no number and now has one is still the part the expert approved."""
    old = next((e for e in before.elements if e.element_id == element_id), None)
    if old is None or old.reference_numbers:
        return False
    bare = after.model_copy(
        update={
            "elements": tuple(
                e.model_copy(update={"reference_numbers": ()}) if e.element_id == element_id else e
                for e in after.elements
            )
        }
    )
    return element_fingerprint(before, element_id) == element_fingerprint(bare, element_id)


def _with_numeral(definition: str | None, term: str, numeral: str) -> str | None:
    """An approved definition ends in the name of its part; the new number follows it."""
    text = (definition or "").rstrip()
    body = text.rstrip(".")
    if not body.lower().endswith(term.lower()):
        return definition
    return f"{body} ({numeral}){text[len(body):]}"


def carry_forward_unaffected(
    repo: PostgresProjectRepository,
    *,
    project: dict[str, Any],
    analysis_row: dict[str, Any],
    snapshot: TechnicalKnowledgeSnapshot,
    validator: DeterministicClaimValidator,
) -> dict[str, list[str]]:
    """Rebind approvals whose technical basis is unchanged to the new analysis version.

    Nothing is approved here: each carried row repeats an earlier expert decision made on
    identical facts, keeps its original approver, and is marked as carried.
    """
    project_id = int(project["id"])
    analysis_id = int(analysis_row["id"])
    carried: dict[str, list[str]] = {"terminology": [], "strategy": [], "claim_draft": []}
    snapshots: dict[int, TechnicalKnowledgeSnapshot] = {analysis_id: snapshot}

    def _snapshot_of(version_id: int) -> TechnicalKnowledgeSnapshot | None:
        if version_id not in snapshots:
            row = repo.get_analysis_version_by_id(
                project_id=project_id, analysis_version_id=version_id
            )
            if row is None:
                return None
            snapshots[version_id] = _load(row["knowledge_snapshot"])
        return snapshots[version_id]

    decisions = repo.list_terminology_decisions(project_id=project_id)
    latest: dict[str, dict[str, Any]] = {}
    for row in decisions:
        current = latest.get(row["element_id"])
        if current is None or (row["version_number"], row["id"]) > (
            current["version_number"],
            current["id"],
        ):
            latest[row["element_id"]] = row
    nodes = {d["node_key"]: d for d in repo.list_dependency_nodes(project_id=project_id)}
    for element in snapshot.elements:
        row = latest.get(element.element_id)
        if (
            element.status != EpistemicStatus.VERIFIED
            or row is None
            or row["status"] not in ("approved", "stale")
            or not row["approved_by"]
            or int(row["analysis_version_id"]) == analysis_id
        ):
            continue
        before = _snapshot_of(int(row["analysis_version_id"]))
        if before is None:
            continue
        definition = row["definition_text"]
        if element_fingerprint(before, element.element_id) != (
            element_fingerprint(snapshot, element.element_id)
        ):
            if not _only_got_a_numeral(before, snapshot, element.element_id):
                continue
            definition = _with_numeral(
                definition, str(row["canonical_term"]), element.reference_numbers[0]
            )
        elif row["status"] == "stale":
            continue
        repo.save_terminology_decision(
            project_id=project_id,
            analysis_version_id=analysis_id,
            element_id=element.element_id,
            canonical_term=row["canonical_term"],
            aliases=list(row["aliases"] or []),
            definition_text=definition,
            source_basis="carried_forward",
            status="approved",
            version_number=next_decision_version(decisions, element.element_id),
            approved_by=row["approved_by"],
        )
        carried["terminology"].append(element.element_id)
        for key in (
            f"term:{element.element_id}",
            f"query:{element.element_id}",
            *(f"query:{rep}:{element.element_id}" for rep in "ABC"),
        ):
            if key in nodes and nodes[key]["stale"]:
                repo.save_dependency_node(
                    project_id=project_id,
                    node_type=nodes[key]["node_type"],
                    node_key=key,
                    version_number=int(nodes[key]["version_number"]),
                    stale=False,
                    upstream_keys=list(nodes[key]["upstream_keys"]),
                )

    strategy_row = repo.get_latest_strategy(project_id=project_id)
    if (
        strategy_row is None
        or strategy_row["status"] != "approved"
        or not strategy_row["approved_by"]
        or int(strategy_row["analysis_version_id"]) == analysis_id
    ):
        return carried
    before = _snapshot_of(int(strategy_row["analysis_version_id"]))
    targets = tuple(
        ProtectionTarget.model_validate(t, strict=False) for t in strategy_row["targets"]
    )
    if before is None:
        return carried
    diff = diff_snapshots(before, snapshot)
    if _targets_touched(targets, diff) or "title" in diff.statement_kinds:
        return carried
    new_strategy = repo.save_protection_strategy(
        project_id=project_id,
        analysis_version_id=analysis_id,
        version_number=int(strategy_row["version_number"]) + 1,
        targets=[t.model_dump(mode="json") for t in targets],
        status="approved",
        approved_by=strategy_row["approved_by"],
    )
    carried["strategy"].append(f"v{new_strategy['version_number']}")

    draft_row = repo.get_latest_claim_draft(project_id=project_id)
    if (
        draft_row is None
        or draft_row["status"] == "stale"
        or int(draft_row["strategy_version_id"]) != int(strategy_row["id"])
    ):
        return carried
    draft = ClaimDraft.model_validate(
        {
            "project_key": project["project_key"],
            "analysis_version": snapshot.version_number,
            "strategy_version": new_strategy["version_number"],
            "version_number": int(draft_row["version_number"]) + 1,
            "claims": draft_row["claims"],
            "status": draft_row["status"],
            "approved_by": draft_row["approved_by"],
        },
        strict=False,
    )
    strategy = ProtectionStrategy(
        project_key=project["project_key"],
        analysis_version=snapshot.version_number,
        version_number=new_strategy["version_number"],
        targets=targets,
        status="approved",
        approved_by=strategy_row["approved_by"],
    )
    report = validator.validate(
        draft=draft,
        snapshot=snapshot,
        strategy=strategy,
        approved_terms=approved_term_map(
            repo.list_terminology_decisions(project_id=project_id),
            analysis_version_id=analysis_id,
        ),
    )
    if not report.passed:
        return carried
    repo.save_claim_draft(
        project_id=project_id,
        analysis_version_id=analysis_id,
        strategy_version_id=int(new_strategy["id"]),
        version_number=draft.version_number,
        claims=[c.model_dump(mode="json") for c in draft.claims],
        validation_summary=report.model_dump(mode="json"),
        critic_summary=draft_row.get("critic_summary") or {},
        status=draft.status,
        approved_by=draft.approved_by,
    )
    carried["claim_draft"].append(f"v{draft.version_number}")
    sync_claim_nodes(repo, project_id=project_id, strategy=strategy, draft=draft)
    return carried
