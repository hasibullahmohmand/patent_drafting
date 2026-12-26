"""Loader and message builder for versioned Turkish Unsur extraction prompts."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.unsur import InventionAnalysisResult, SourceDocument

DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "unsur_extraction_v1.md",
        "Initial Turkish Unsur extraction prompt encoding the 11 core principles.",
    ),
    "v2": (
        "unsur_extraction_v2.md",
        "Refined Turkish Unsur extraction prompt incorporating Phase 2.2/2.3 empirical findings.",
    ),
}

_VISUAL_EVIDENCE_FORMAT_NOTE = (
    "## Görsel Kanıt Şema Biçimi (Yalnızca Biçimlendirme)\n"
    "Aşağıda kaynak belgelere ait orijinal teknik görseller de verilmiştir. "
    "Kanıt kayıtlarını şu şema alanlarıyla doldur:\n"
    "- Yalnızca metin kanıtı: `evidence_modality='text'`, `quote` zorunlu "
    "(`image_id=null`, `visual_observation=null`).\n"
    "- Yalnızca görsel kanıtı: `evidence_modality='visual'`, `image_id` ve "
    "`visual_observation` zorunlu (`quote=null`; metin alıntısı uydurma).\n"
    "- Hem metin hem görsel kanıtı: `evidence_modality='combined'`, `quote`, "
    "`image_id` ve `visual_observation` zorunlu.\n"
    "Her `image_id`, ilgili görsel başlığındaki kimlikle birebir eşleşmelidir."
)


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
        if doc.images:
            img_list = ", ".join(img.image_id for img in doc.images)
            lines.append(f"- attached_images: {img_list}")
        lines.append("Metin:")
        lines.append(doc.text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_multimodal_human_message(
    text_content: str,
    documents: Sequence[SourceDocument],
    *,
    image_detail: str = "high",
    include_visual_evidence_note: bool = False,
) -> HumanMessage:
    """Build a plain text or multimodal ``HumanMessage`` with lazy image loading.

    When no document carries images, returns a plain string ``HumanMessage``
    identical to the Phase 2.2 text-only baseline.
    """
    has_images = any(bool(doc.images) for doc in documents)
    if not has_images:
        return HumanMessage(content=text_content)

    combined_text = (
        f"{text_content}\n\n{_VISUAL_EVIDENCE_FORMAT_NOTE}"
        if include_visual_evidence_note
        else text_content
    )
    blocks: list[dict[str, Any]] = [{"type": "text", "text": combined_text}]

    for doc in documents:
        for img in doc.images:
            img_path = Path(img.local_path)
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Source image file not found for {img.image_id!r}: {img_path}"
                )
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            caption = (
                f"[GÖRSEL {img.image_id} | document_id={img.document_id} | "
                f"document_type={doc.document_type} | source_location={img.source_location}"
                + (f" | figure_label={img.figure_label}" if img.figure_label else "")
                + "]"
            )
            blocks.append({"type": "text", "text": caption})
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{img.mime_type};base64,{b64}",
                        "detail": image_detail,
                    },
                }
            )

    return HumanMessage(content=blocks)  # type: ignore[arg-type]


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
    human_msg = build_multimodal_human_message(
        "\n\n".join(sections),
        documents,
        include_visual_evidence_note=True,
    )
    return [
        SystemMessage(content=spec.system_prompt),
        human_msg,
    ]
