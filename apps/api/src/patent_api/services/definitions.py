"""Write the definitions of all elements and offer them to the expert."""

from collections.abc import Iterable, Mapping
from typing import Any

from packages.agents import (
    DefinitionJob,
    ElementDefinitionAgent,
    LayeredElementDefinitionProposal,
)
from packages.agents.extraction import FigureInput
from packages.documents.parsing import SourceSpan
from packages.governance.security import DataClassification
from packages.knowledge.representation import TechnicalKnowledgeSnapshot
from patent_api.repositories.project_repository import PostgresProjectRepository
from patent_api.services.workspace_rules import effective_decisions, next_decision_version


def _earlier_proposals(
    payload: Mapping[str, Any] | None,
) -> dict[str, LayeredElementDefinitionProposal]:
    found: dict[str, LayeredElementDefinitionProposal] = {}
    for element_id, raw in ((payload or {}).get("definitions_by_element") or {}).items():
        try:
            found[element_id] = LayeredElementDefinitionProposal.model_validate(raw, strict=False)
        except ValueError:
            continue  # Written by an older version; it is simply produced again.
    return found


def write_definitions(
    agent: ElementDefinitionAgent,
    jobs: Iterable[DefinitionJob],
    *,
    snapshot: TechnicalKnowledgeSnapshot,
    documents: tuple[SourceSpan, ...],
    earlier: Mapping[str, Any] | None,
    figures: tuple[FigureInput, ...],
    actor_id: str,
    classification: DataClassification,
) -> tuple[dict[str, LayeredElementDefinitionProposal], int]:
    """Return the proposals and how many elements needed a new model request."""
    results = agent.propose_all(
        tuple(jobs),
        snapshot=snapshot,
        documents=documents,
        previous=_earlier_proposals(earlier),
        figures=figures,
        actor_id=actor_id,
        classification=classification,
    )
    return (
        {element_id: proposal for element_id, (proposal, _env) in results.items()},
        sum(env.model_id is not None for _proposal, env in results.values()),
    )


def offer_definitions(
    repo: PostgresProjectRepository,
    *,
    project_id: int,
    analysis_version_id: int,
    proposals: Mapping[str, LayeredElementDefinitionProposal],
) -> None:
    """Make a new wording the open proposal of its element; an expert decision always stays."""
    decisions = repo.list_terminology_decisions(project_id=project_id)
    current = effective_decisions(decisions, analysis_version_id=analysis_version_id)
    for element_id, proposal in proposals.items():
        wording = proposal.proposed_definition
        decision = current.get(element_id)
        if wording is None or (decision is not None and decision["status"] != "proposed"):
            continue
        if decision is not None and decision["definition_text"] == wording:
            continue
        repo.save_terminology_decision(
            project_id=project_id,
            analysis_version_id=analysis_version_id,
            element_id=element_id,
            canonical_term=(
                decision["canonical_term"] if decision is not None else proposal.canonical_term
            ),
            aliases=list(proposal.aliases),
            definition_text=wording,
            source_basis="model_two_branch",
            status="proposed",
            version_number=next_decision_version(decisions, element_id),
            approved_by=None,
        )
