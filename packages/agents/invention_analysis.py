"""Invention analysis step operating on prepared multi-document inputs."""

from __future__ import annotations

from typing import Sequence

from langchain_core.messages import BaseMessage, SystemMessage

from packages.domain.unsur import InventionAnalysisResult, SourceDocument
from packages.models.llms.base import StructuredChatModel
from packages.prompts.unsur_extraction import (
    build_multimodal_human_message,
    format_source_documents,
)

_SYSTEM_PROMPT = (
    "Sen, patent başvuru belgelerini analiz eden uzman bir patent mühendisi asistanısın. "
    "Verilen kaynak belgelere dayanarak buluşun kısa özetini, çözdüğü teknik problemi, "
    "önerdiği teknik çözümü, varsa önceki teknik özetini ve BBF içinde tespit edilen "
    "`Unsur 1`, `Unsur 2` benzeri ham grup başlıklarını yapılandırılmış olarak çıkar. "
    "Kaynak belgelerde yer almayan hiçbir bilgi ekleme."
)


def build_invention_analysis_messages(
    documents: Sequence[SourceDocument],
) -> list[BaseMessage]:
    """Build Turkish system and user messages for invention analysis."""
    if not documents:
        raise ValueError("At least one SourceDocument is required for invention analysis.")

    human_content = (
        "## Kaynak Belgeler\n\n"
        f"{format_source_documents(documents)}\n\n"
        "Yukarıdaki belgelere dayanarak yapılandırılmış buluş analizini oluştur."
    )
    human_msg = build_multimodal_human_message(
        human_content,
        documents,
        include_visual_evidence_note=False,
    )
    return [
        SystemMessage(content=_SYSTEM_PROMPT),
        human_msg,
    ]


def run_invention_analysis(
    documents: Sequence[SourceDocument],
    llm: StructuredChatModel,
) -> InventionAnalysisResult:
    """Invoke the configured structured LLM to summarize the invention."""
    messages = build_invention_analysis_messages(documents)
    structured_llm = llm.with_structured_output(InventionAnalysisResult)
    raw_result = structured_llm.invoke(messages)
    return InventionAnalysisResult.model_validate(raw_result)
