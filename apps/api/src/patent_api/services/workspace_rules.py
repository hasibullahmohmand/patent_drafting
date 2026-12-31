"""Pure workspace rules shared by the API service and the LangGraph handlers."""

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from packages.domain.enums import INVENTION_EXTRACTION_ROLES, DocumentRole
from packages.drafting.terminology import ApprovedTerms
from packages.knowledge.representation import EpistemicStatus, TechnicalKnowledgeSnapshot

RESOLVED_QUESTION_STATUSES = frozenset({"answered", "resolved", "dismissed"})
BLOCKING_PRIORITIES = frozenset({"critical", "high"})


def source_role(source: Mapping[str, Any]) -> str:
    return str(source.get("source_role") or source.get("source_type") or "invention_disclosure")


def latest_sources(
    sources: Iterable[Mapping[str, Any]],
    *,
    roles: frozenset[str] = INVENTION_EXTRACTION_ROLES,
) -> list[dict[str, Any]]:
    """Newest version of every file whose role is allowed; obsolete versions never leak in."""
    newest: dict[str, dict[str, Any]] = {}
    for source in sources:
        if source_role(source) not in roles:
            continue
        name = str(source["file_name"])
        if name not in newest or int(source["version"]) > int(newest[name]["version"]):
            newest[name] = dict(source)
    return list(newest.values())


def latest_reports(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return latest_sources(sources, roles=frozenset({DocumentRole.RESEARCH_REPORT.value}))


def effective_decisions(
    decisions: Iterable[Mapping[str, Any]],
    *,
    analysis_version_id: int,
) -> dict[str, dict[str, Any]]:
    """Latest decision per element for one analysis version; a rejection replaces an approval."""
    latest: dict[str, dict[str, Any]] = {}
    for row in decisions:
        if int(row["analysis_version_id"]) != analysis_version_id:
            continue
        element_id = str(row["element_id"])
        order = (int(row["version_number"]), int(row["id"]))
        current = latest.get(element_id)
        if current is None or order > (int(current["version_number"]), int(current["id"])):
            latest[element_id] = dict(row)
    return latest


def approved_term_map(
    decisions: Iterable[Mapping[str, Any]],
    *,
    analysis_version_id: int,
) -> ApprovedTerms:
    approved = {
        element_id: row
        for element_id, row in effective_decisions(
            decisions, analysis_version_id=analysis_version_id
        ).items()
        if row["status"] == "approved" and row["approved_by"]
    }
    return ApprovedTerms(
        {i: str(row["canonical_term"]) for i, row in approved.items()},
        definitions={i: str(row["definition_text"]).strip() for i, row in approved.items()},
    )


def verified_element_ids(snapshot: TechnicalKnowledgeSnapshot) -> set[str]:
    return {e.element_id for e in snapshot.elements if e.status == EpistemicStatus.VERIFIED}


def next_decision_version(decisions: Sequence[Mapping[str, Any]], element_id: str) -> int:
    return 1 + max(
        (int(d["version_number"]) for d in decisions if d["element_id"] == element_id),
        default=0,
    )


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_STRATEGY_RULES = frozenset(
    {
        "STRATEGY_PROJECT_MISMATCH",
        "UNAPPROVED_PROTECTION_STRATEGY",
        "STALE_STRATEGY_VERSION",
        "METHOD_CLAIM_WITHOUT_STEPS",
    }
)
_KNOWLEDGE_RULES = frozenset(
    {
        "PROJECT_KEY_MISMATCH",
        "STALE_ANALYSIS_VERSION",
        "UNAPPROVED_KNOWLEDGE_SNAPSHOT",
        "INELIGIBLE_TECHNICAL_ELEMENT",
        "INELIGIBLE_TECHNICAL_PROPOSITION",
        "UNKNOWN_ELEMENT_REFERENCE",
        "UNKNOWN_PROPOSITION_REFERENCE",
        "UNKNOWN_PROCESS_STEP",
    }
)


def claim_repair_target(rule_ids: Iterable[str], stale_keys: Iterable[str]) -> str:
    """Send a failed claim draft to the earliest stage that can actually repair it."""
    rules = set(rule_ids)
    if rules & _KNOWLEDGE_RULES:
        return "expert_technical_review"
    if any(k.startswith(("query:", "term:")) for k in stale_keys):
        return "corporate_retrieval"
    if rules & _STRATEGY_RULES or any(
        k.startswith(("strategy:", "target:")) for k in stale_keys
    ):
        return "protection_strategy_review"
    return "claim_generation"
