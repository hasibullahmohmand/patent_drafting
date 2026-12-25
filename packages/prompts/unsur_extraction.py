"""Loader and message builder for versioned Turkish Unsur extraction prompts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.unsur import InventionAnalysisResult, SourceDocument

DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "unsur_extraction_v1.md",
        "Initial Turkish Unsur extraction prompt encoding the 11 core principles.",
    ),
}


@dataclass(frozen=True)
class PromptSpec:
    """Loaded versioned prompt template metadata and system text."""

    name: str
    version: str
    description: str
    system_prompt: str


def load_unsur_extraction_prompt(
    version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
) -> PromptSpec:
    """Load the versioned Turkish system prompt for Unsur extraction."""
    if version not in _PROMPT_REGISTRY:
        available = ", ".join(sorted(_PROMPT_REGISTRY))
        raise KeyError(
            f"Unknown unsur extraction prompt version {version!r}. "
            f"Available versions: {available}"
        )

    filename, description = _PROMPT_REGISTRY[version]
    prompt_path = _PROMPTS_DIR / filename
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_path}")

    return PromptSpec(
        name="unsur_extraction",
        version=version,
        description=description,
        system_prompt=system_prompt,
    )


def format_source_documents(documents: Sequence[SourceDocument]) -> str:
    """Render prepared source documents into a clear Turkish prompt section."""
    blocks: list[str] = []
    for index, doc in enumerate(documents, start=1):
        lines = [
            f"### Belge {index}",
            f"- document_id: {doc.document_id}",
            f"- document_type: {doc.document_type}",
        ]
        if doc.title:
            lines.append(f"- title: {doc.title}")
        lines.append("Metin:")
        lines.append(doc.text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_unsur_extraction_messages(
    documents: Sequence[SourceDocument],
    *,
    invention_analysis: InventionAnalysisResult | None = None,
    review_feedback: str | None = None,
    version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
) -> list[BaseMessage]:
    """Build system and human messages for the Unsur extraction step."""
    if not documents:
        raise ValueError("At least one SourceDocument is required to build extraction messages.")

    spec = load_unsur_extraction_prompt(version)
    sections = [
        "## Kaynak Belgeler",
        format_source_documents(documents),
    ]

    if invention_analysis is not None:
        analysis_lines = [
            "## Buluş Analizi Özeti",
            f"- Buluş özeti: {invention_analysis.invention_summary}",
            f"- Teknik problem: {invention_analysis.technical_problem}",
            f"- Teknik çözüm: {invention_analysis.technical_solution}",
        ]
        if invention_analysis.prior_art_summary:
            analysis_lines.append(
                f"- Önceki teknik özeti: {invention_analysis.prior_art_summary}"
            )
        if invention_analysis.bbf_group_headings_detected:
            headings = ", ".join(invention_analysis.bbf_group_headings_detected)
            analysis_lines.append(
                f"- Tespit edilen BBF grup başlıkları (doğrudan kopyalama): {headings}"
            )
        sections.append("\n".join(analysis_lines))

    cleaned_feedback = review_feedback.strip() if review_feedback else ""
    if cleaned_feedback:
        sections.append(
            "## İnsan İnceleme Geri Bildirimi (Revizyon Talebi)\n"
            f"{cleaned_feedback}"
        )

    sections.append(
        "Yukarıdaki kaynak belgelere dayanarak yapılandırılmış Unsur çıkarımını oluştur."
    )
    return [
        SystemMessage(content=spec.system_prompt),
        HumanMessage(content="\n\n".join(sections)),
    ]
