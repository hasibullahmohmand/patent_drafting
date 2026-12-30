"""Versioned Turkish prompt loader and multimodal message builder for Branch B (Case-Specific Adaptation)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.tanim import (
    STANDARD_RELATIONSHIP_TYPES,
    ActualModalityExecuted,
    CaseSpecificAdaptationInput,
)
from packages.domain.unsur import SourceDocument
from packages.prompts.unsur_extraction import (
    PromptSpec,
    build_multimodal_human_message,
)

DEFAULT_CASE_SPECIFIC_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_FROZEN_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "case_specific_adaptation_v1.md",
        "Frozen Phase 4.3 Turkish multimodal Case-Specific Adaptation prompt (strictly no historical Tanım records).",
    ),
}


def list_case_specific_adaptation_prompt_versions(
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for ver, (fname, desc) in sorted(_FROZEN_PROMPT_REGISTRY.items()):
        items.append({"version": ver, "source": fname, "description": desc, "frozen": "true"})
    for ver in sorted((custom_prompts or {}).keys()):
        if ver in _FROZEN_PROMPT_REGISTRY:
            continue
        items.append({"version": ver, "source": "custom", "description": "Experimental custom prompt", "frozen": "false"})
    return items


def load_case_specific_adaptation_prompt(
    version: str = DEFAULT_CASE_SPECIFIC_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> PromptSpec:
    """Load frozen v1 Case-Specific Adaptation prompt or an explicit custom experimental version."""
    if version in _FROZEN_PROMPT_REGISTRY:
        filename, description = _FROZEN_PROMPT_REGISTRY[version]
        prompt_path = _PROMPTS_DIR / filename
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError(f"Prompt file is empty: {prompt_path}")
        return PromptSpec(
            name="case_specific_adaptation",
            version=version,
            description=description,
            system_prompt=system_prompt,
        )
    if custom_prompts and version in custom_prompts:
        text = str(custom_prompts[version]).strip()
        if not text:
            raise ValueError(f"Custom prompt version {version!r} is empty.")
        return PromptSpec(
            name="case_specific_adaptation",
            version=version,
            description="Experimental custom Case-Specific Adaptation prompt",
            system_prompt=text,
        )
    available = ", ".join(sorted(set(_FROZEN_PROMPT_REGISTRY) | set((custom_prompts or {}).keys())))
    raise KeyError(
        f"Unknown case-specific adaptation prompt version {version!r}. Available: {available}"
    )


def compute_case_specific_adaptation_prompt_sha256(
    version: str = DEFAULT_CASE_SPECIFIC_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> str:
    spec = load_case_specific_adaptation_prompt(version, custom_prompts=custom_prompts)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def _format_docs_for_case_branch(
    documents: Sequence[SourceDocument],
    *,
    include_text: bool,
) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        fname = str((doc.metadata or {}).get("file_name") or doc.title or "")
        lines = [
            f"### Belge {idx}",
            f"- document_id: {doc.document_id}",
            f"- document_type: {doc.document_type}",
        ]
        if fname:
            lines.append(f"- document_filename: {fname}")
        if doc.document_type.strip().lower() == "search_report":
            lines.append(
                "- UYARI: Bu bir Araştırma Raporudur. Önceki teknik (prior art) açıklamalarını yeni buluşun özelliği sayma."
            )
        if doc.images:
            lines.append(f"- attached_images: {', '.join(img.image_id for img in doc.images)}")
        if include_text:
            lines.append("Metin:")
            lines.append(doc.text)
        else:
            lines.append("(image_only modu: belge metni bu çağrıya eklenmedi)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_case_specific_adaptation_messages(
    csa_input: CaseSpecificAdaptationInput,
    *,
    version: str = DEFAULT_CASE_SPECIFIC_PROMPT_VERSION,
    custom_prompts: Mapping[str, str] | None = None,
    repair_feedback: Sequence[str] | None = None,
    image_detail: str = "high",
) -> tuple[list[BaseMessage], list[str], ActualModalityExecuted]:
    """Build Branch B messages (strictly no historical Tanımlar).

    Returns ``(messages, image_ids_sent, actual_modality_executed)``.
    """
    spec = load_case_specific_adaptation_prompt(version, custom_prompts=custom_prompts)
    mode = csa_input.extraction_modality_mode
    include_text = mode in {"combined_text_and_image", "text_only"}
    include_images = mode in {"combined_text_and_image", "image_only"}

    ref_by_id = {m.element_id: m for m in csa_input.reference_mappings}
    approved_lines = ["## Onaylanmış Tüm Unsurlar ve Kararlı Kimlikler"]
    for elem in csa_input.all_approved_elements:
        rm = ref_by_id.get(elem.element_id)
        ref_note = (
            f"approved_ref={rm.reference_number}"
            if rm and rm.status in {"approved", "human_corrected"} and rm.reference_number
            else "ref=unresolved (yalnızca [" + elem.element_id + "] yer tutucusu kullan)"
        )
        approved_lines.append(
            f"- {elem.element_id}: {elem.canonical_name} (type={elem.element_type}, parent={elem.parent_element_id or 'ROOT'}, {ref_note})"
        )

    tgt = csa_input.target_element
    allowed_doc_ids = {d.document_id for d in csa_input.source_documents}
    permitted_evidence = [ev for ev in tgt.evidence if ev.document_id in allowed_doc_ids]
    target_lines = [
        "## Hedef Unsur (Bu Çağrının Tek Odağı)",
        f"- target_element_id: {tgt.element_id}",
        f"- target_element_name: {tgt.canonical_name}",
        f"- element_type: {tgt.element_type}",
        f"- technical_role: {tgt.technical_role or '(belirtilmedi)'}",
        f"- parent_element_id: {tgt.parent_element_id or 'ROOT'}",
        "- Mevcut çıkarım kanıtları (doğrulanacak/genişletilecek):",
    ]
    for ev in permitted_evidence:
        if ev.quote:
            target_lines.append(f"  - [{ev.document_id} | {ev.source_location} | {ev.evidence_modality}] \"{ev.quote}\"")
        if ev.visual_observation:
            target_lines.append(f"  - [IMAGE {ev.image_id} | {ev.document_id} | {ev.source_location}] {ev.visual_observation}")
    if not permitted_evidence:
        target_lines.append("  - (İzin verilen belgelerden doğrudan kanıt kaydı yok.)")

    ia = csa_input.invention_analysis
    analysis_lines = [
        "## Buluş Analizi Özeti",
        f"- invention_title: {csa_input.invention_title or '(belirtilmedi)'}",
        f"- invention_summary: {ia.invention_summary}",
        f"- technical_problem: {ia.technical_problem}",
        f"- technical_solution: {ia.technical_solution}",
    ]
    if csa_input.human_confirmed_notes:
        analysis_lines.append("## İnsan Tarafından Doğrulanmış Ek Teknik Notlar")
        for note in csa_input.human_confirmed_notes:
            analysis_lines.append(f"- {note}")

    sections = [
        f"## Çalışma Modalitesi: `{mode}`",
        "\n".join(analysis_lines),
        "\n".join(approved_lines),
        "\n".join(target_lines),
        "## İzin Verilen Kaynak Belgeler\n\n"
        + _format_docs_for_case_branch(csa_input.source_documents, include_text=include_text),
        "## Önerilen İlişki Türleri (uygun olduğunda; farklı alana özgü türler de kullanılabilir)\n"
        + ", ".join(STANDARD_RELATIONSHIP_TYPES),
        (
            f"Yukarıdaki kanıtlara dayanarak yalnızca `{tgt.element_id}` — `{tgt.canonical_name}` için "
            "buluşa özgü uyarlama bileşenini ve onaylanmış unsurlarla ilişkilerini çıkar. "
            "İlişkili unsurlar için `[E02]` gibi kararlı element_id yer tutucuları kullan; "
            "final referans numarası uydurma ve nihai Tanım/İstem yazma."
        ),
    ]
    if repair_feedback:
        err_lines = "\n".join(f"- {msg}" for msg in repair_feedback)
        sections.append("## Önceki Çıktı Doğrulama Hataları (Düzelt)\n" + err_lines)

    text_payload = "\n\n".join(sections)

    docs_for_images: list[SourceDocument] = []
    image_ids_sent: list[str] = []
    if include_images:
        for doc in csa_input.source_documents:
            if doc.images:
                docs_for_images.append(doc)
                image_ids_sent.extend(img.image_id for img in doc.images)

    if include_images and image_ids_sent:
        human_msg = build_multimodal_human_message(
            text_payload,
            docs_for_images,
            image_detail=image_detail,
            include_visual_evidence_note=False,
        )
        actual_modality: ActualModalityExecuted = (
            "multimodal_text_and_image" if include_text else "image_only"
        )
    elif include_images and not image_ids_sent:
        human_msg = HumanMessage(content=text_payload)
        actual_modality = "text_only_no_images_available" if include_text else "image_only"
    else:
        human_msg = HumanMessage(content=text_payload)
        actual_modality = "text_only"

    return [SystemMessage(content=spec.system_prompt), human_msg], image_ids_sent, actual_modality
