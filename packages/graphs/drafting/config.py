"""Explicit configuration of one drafting-graph run (recorded with every experiment arm)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from agents.element_definitions import CASE_SPECIFIC_PROMPT_VERSION, GENERAL_PROMPT_VERSION
from agents.element_suggestions import PROMPT_VERSION as EXTRACTION_PROMPT_VERSION
from models.base import ModelSpec

REVIEW_POLICIES = ("interrupt", "auto_approve", "oracle")
ARCHITECTURES = ("two_branch", "single_branch")

# Stages after review_definitions, in the planned workflow order. Their agents are not implemented
# yet; the state reserves their keys and ``graph.build_drafting_graph`` accepts extra nodes for them.
FUTURE_STAGES = ("draft_claims", "critic", "review_claims", "paraphrase", "draft_specification", "final_review", "save_draft")


@dataclass(frozen=True)
class DraftingConfig:
    extraction_model: ModelSpec
    definition_model: ModelSpec
    run_id: str = "run"
    condition: str = "A"  # A BBF text | B BBF+images | C research report | D report+images
    max_input_chars: int = 12000
    max_images: int = 4
    max_attempts: int = 2  # parse-error retries per model call
    extraction_prompt_version: str = EXTRACTION_PROMPT_VERSION
    general_prompt_version: str = GENERAL_PROMPT_VERSION
    case_specific_prompt_version: str = CASE_SPECIFIC_PROMPT_VERSION
    retrieval_method: str = "R5_lexical_fusion"
    query_variant: str = "A"
    retrieval_k: int = 10
    definition_candidates: int = 5
    architecture: str = "two_branch"
    use_retrieval: bool = True
    element_review_policy: str = "interrupt"
    definition_review_policy: str = "interrupt"
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.element_review_policy not in REVIEW_POLICIES or self.definition_review_policy not in REVIEW_POLICIES:
            raise ValueError(f"review policy must be one of {REVIEW_POLICIES}")
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")
        if self.condition not in ("A", "B", "C", "D"):
            raise ValueError("condition must be A, B, C or D")

    def to_dict(self) -> dict:
        return asdict(self)
