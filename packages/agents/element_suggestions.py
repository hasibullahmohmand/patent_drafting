"""Element (Unsur) suggestion step using versioned Turkish prompts."""

from __future__ import annotations

from typing import Sequence

from packages.domain.unsur import (
    InventionAnalysisResult,
    SourceDocument,
    UnsurExtractionResult,
)
from packages.models.llms.base import StructuredChatModel
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    build_unsur_extraction_messages,
)


def run_element_suggestions(
    documents: Sequence[SourceDocument],
    llm: StructuredChatModel,
    *,
    invention_analysis: InventionAnalysisResult | None = None,
    review_feedback: str | None = None,
    prompt_version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
) -> tuple[str, UnsurExtractionResult]:
    """Invoke the configured structured LLM to extract structured Unsur candidates."""
    messages = build_unsur_extraction_messages(
        documents,
        invention_analysis=invention_analysis,
        review_feedback=review_feedback,
        version=prompt_version,
    )
    structured_llm = llm.with_structured_output(UnsurExtractionResult)
    raw_result = structured_llm.invoke(messages)
    validated = UnsurExtractionResult.model_validate(raw_result)
    return prompt_version, validated
