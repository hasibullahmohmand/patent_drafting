"""Versioned Turkish runtime prompts for ARIES workflows."""

from __future__ import annotations

import hashlib
from typing import Any

from packages.prompts.case_specific_adaptation import (
    DEFAULT_CASE_SPECIFIC_PROMPT_VERSION,
    build_case_specific_adaptation_messages,
    compute_case_specific_adaptation_prompt_sha256,
    list_case_specific_adaptation_prompt_versions,
    load_case_specific_adaptation_prompt,
)
from packages.prompts.claim_generation import (
    DEFAULT_CLAIM_PROMPT_VERSION,
    build_claim_draft_revision_messages,
    build_claim_drafting_messages,
    build_claim_feature_analysis_messages,
    build_claim_planning_messages,
    build_claim_semantic_validation_messages,
    compute_claim_prompt_sha256,
    list_claim_prompt_versions,
    load_claim_prompt,
)
from packages.prompts.historical_general_definition import (
    DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION,
    PreparedHistoricalGeneralDefContext,
    build_historical_general_definition_messages,
    compute_historical_general_def_prompt_sha256,
    list_historical_general_definition_prompt_versions,
    load_historical_general_definition_prompt,
    prepare_historical_general_definition_context,
)
from packages.prompts.knowledge_aggregation import (
    DEFAULT_KNOWLEDGE_AGGREGATION_PROMPT_VERSION,
    ContextBudgetExceededError,
    PreparedKnowledgeContext,
    build_knowledge_aggregation_messages,
    compute_knowledge_prompt_sha256,
    list_knowledge_aggregation_prompt_versions,
    load_knowledge_aggregation_prompt,
    prepare_knowledge_aggregation_context,
)
from packages.prompts.tanim_generation import (
    DEFAULT_TANIM_GENERATION_PROMPT_VERSION,
    build_tanim_generation_messages,
    compute_tanim_generation_prompt_sha256,
    list_tanim_generation_prompt_versions,
    load_tanim_generation_prompt,
)
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    PromptSpec,
    build_multimodal_human_message,
    build_unsur_extraction_messages,
    load_unsur_extraction_prompt,
)
from packages.prompts.unsur_semantic_evaluation import (
    DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    build_unsur_semantic_evaluation_messages,
    compute_unsur_semantic_eval_prompt_sha256,
    list_unsur_semantic_evaluation_prompt_versions,
    load_unsur_semantic_evaluation_prompt,
)


def list_all_registered_prompts() -> list[dict[str, Any]]:
    """Return metadata and SHA-256 hashes for all frozen runtime prompts (Prompt Studio registry)."""
    entries: list[dict[str, Any]] = []
    for ver in ("v1", "v2"):
        spec = load_unsur_extraction_prompt(ver)
        entries.append(
            {
                "name": spec.name,
                "version": spec.version,
                "source": f"unsur_extraction_{ver}.md",
                "frozen": True,
                "description": spec.description,
                "sha256": hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest(),
                "system_prompt": spec.system_prompt,
            }
        )
    for loader, meta_list in (
        (load_knowledge_aggregation_prompt, list_knowledge_aggregation_prompt_versions()),
        (load_historical_general_definition_prompt, list_historical_general_definition_prompt_versions()),
        (load_case_specific_adaptation_prompt, list_case_specific_adaptation_prompt_versions()),
        (load_tanim_generation_prompt, list_tanim_generation_prompt_versions()),
        (load_unsur_semantic_evaluation_prompt, list_unsur_semantic_evaluation_prompt_versions()),
    ):
        for meta in meta_list:
            spec = loader(meta["version"])
            entries.append(
                {
                    "name": spec.name,
                    "version": spec.version,
                    "source": meta["source"],
                    "frozen": meta["frozen"] == "true",
                    "description": spec.description,
                    "sha256": hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest(),
                    "system_prompt": spec.system_prompt,
                }
            )
    for stage in (
        "claim_feature_analysis",
        "claim_planning",
        "claim_drafting",
        "claim_semantic_validation",
    ):
        for meta in list_claim_prompt_versions(stage):
            spec = load_claim_prompt(stage, meta["version"])
            entries.append(
                {
                    "name": spec.name,
                    "version": spec.version,
                    "source": meta["source"],
                    "frozen": meta["frozen"] == "true",
                    "description": spec.description,
                    "sha256": hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest(),
                    "system_prompt": spec.system_prompt,
                }
            )
    return entries


__all__ = [
    "ContextBudgetExceededError",
    "DEFAULT_CASE_SPECIFIC_PROMPT_VERSION",
    "DEFAULT_CLAIM_PROMPT_VERSION",
    "DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION",
    "DEFAULT_KNOWLEDGE_AGGREGATION_PROMPT_VERSION",
    "DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION",
    "DEFAULT_TANIM_GENERATION_PROMPT_VERSION",
    "DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION",
    "PreparedHistoricalGeneralDefContext",
    "PreparedKnowledgeContext",
    "PromptSpec",
    "build_case_specific_adaptation_messages",
    "build_historical_general_definition_messages",
    "build_knowledge_aggregation_messages",
    "build_multimodal_human_message",
    "build_tanim_generation_messages",
    "build_unsur_extraction_messages",
    "build_unsur_semantic_evaluation_messages",
    "compute_case_specific_adaptation_prompt_sha256",
    "compute_historical_general_def_prompt_sha256",
    "compute_knowledge_prompt_sha256",
    "compute_tanim_generation_prompt_sha256",
    "compute_unsur_semantic_eval_prompt_sha256",
    "list_all_registered_prompts",
    "list_case_specific_adaptation_prompt_versions",
    "list_historical_general_definition_prompt_versions",
    "list_knowledge_aggregation_prompt_versions",
    "list_tanim_generation_prompt_versions",
    "list_unsur_semantic_evaluation_prompt_versions",
    "load_case_specific_adaptation_prompt",
    "load_historical_general_definition_prompt",
    "load_knowledge_aggregation_prompt",
    "load_tanim_generation_prompt",
    "load_unsur_extraction_prompt",
    "load_unsur_semantic_evaluation_prompt",
    "build_claim_draft_revision_messages",
    "build_claim_drafting_messages",
    "build_claim_feature_analysis_messages",
    "build_claim_planning_messages",
    "build_claim_semantic_validation_messages",
    "compute_claim_prompt_sha256",
    "list_claim_prompt_versions",
    "load_claim_prompt",
    "prepare_historical_general_definition_context",
    "prepare_knowledge_aggregation_context",
]
