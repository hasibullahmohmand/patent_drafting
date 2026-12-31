"""Graph state for the element-definition slice of the drafting workflow.

The eight knowledge entities stay in separate keys and are never merged:
research features, extracted elements, approved elements, retrieval candidates (historical general
knowledge), general definitions, case-specific definitions, approved definitions — and, outside this
state entirely, reference elements / reference claims and specifications (evaluation-only, never
graph input). Keys for later stages (claims, critique, paraphrases, specification) are reserved so
those agents can be added without changing the existing nodes.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class DraftingState(TypedDict, total=False):
    # case input (document_intake)
    case_id: str
    data_classification: str
    condition: str
    family_key: str | None
    invention_title: str | None
    held_out_texts: list[str]
    leakage_policy: dict
    input_document: dict
    intake: dict
    # suggest_elements
    extraction: dict
    extracted_elements: list[dict]
    research_features: list[dict]
    excluded_prior_art: list[dict]
    # review_elements
    approved_elements: list[dict]
    element_review: dict
    # contextual_rag (general technical knowledge candidates from historical patents)
    retrieval: dict
    # element_definitions (two branches kept apart; single_branch only in the ablation)
    general_definitions: dict
    case_specific_definitions: dict
    single_branch_definitions: dict
    # review_definitions
    definition_review: dict
    approved_definitions: list[dict]
    # cross-cutting, append-only
    validations: Annotated[list[dict], operator.add]
    errors: Annotated[list[dict], operator.add]
    # reserved for future stages (draft_claims, critic, paraphrase, draft_specification)
    claims: list[dict]
    critique: dict
    paraphrases: list[dict]
    specification: dict
    extensions: dict[str, Any]
