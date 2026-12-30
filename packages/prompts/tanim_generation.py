"""Versioned Turkish prompt loader and message builder for final Tanım synthesis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.tanim import TanimGenerationInput
from packages.prompts.unsur_extraction import PromptSpec

DEFAULT_TANIM_GENERATION_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_FROZEN_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "tanim_generation_v1.md",
        "Frozen Phase 4.3 Turkish two-branch Tanım Generation synthesis prompt.",
    ),
}


def list_tanim_generation_prompt_versions(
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


def load_tanim_generation_prompt(
    version: str = DEFAULT_TANIM_GENERATION_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> PromptSpec:
    """Load frozen v1 Tanım Generation prompt or an explicit custom experimental version."""
    if version in _FROZEN_PROMPT_REGISTRY:
        filename, description = _FROZEN_PROMPT_REGISTRY[version]
        prompt_path = _PROMPTS_DIR / filename
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError(f"Prompt file is empty: {prompt_path}")
        return PromptSpec(
            name="tanim_generation",
            version=version,
            description=description,
            system_prompt=system_prompt,
        )
    if custom_prompts and version in custom_prompts:
        text = str(custom_prompts[version]).strip()
        if not text:
            raise ValueError(f"Custom prompt version {version!r} is empty.")
        return PromptSpec(
            name="tanim_generation",
            version=version,
            description="Experimental custom Tanım Generation prompt",
            system_prompt=text,
        )
    available = ", ".join(sorted(set(_FROZEN_PROMPT_REGISTRY) | set((custom_prompts or {}).keys())))
    raise KeyError(
        f"Unknown tanim generation prompt version {version!r}. Available: {available}"
    )


def compute_tanim_generation_prompt_sha256(
    version: str = DEFAULT_TANIM_GENERATION_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> str:
    spec = load_tanim_generation_prompt(version, custom_prompts=custom_prompts)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def build_tanim_generation_messages(
    tanim_input: TanimGenerationInput,
    *,
    version: str = DEFAULT_TANIM_GENERATION_PROMPT_VERSION,
    custom_prompts: Mapping[str, str] | None = None,
    repair_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    """Build final Tanım synthesis messages from structured Branch A + Branch B outputs only."""
    spec = load_tanim_generation_prompt(version, custom_prompts=custom_prompts)

    gd = tanim_input.general_definition
    gd_payload = {
        "evidence_sufficiency": gd.evidence_sufficiency,
        "general_technical_identity": gd.general_technical_identity,
        "candidate_general_definition_phrase": gd.candidate_general_definition_phrase,
        "general_functions": [p.model_dump() for p in gd.general_functions],
        "general_structural_patterns": [p.model_dump() for p in gd.general_structural_patterns],
        "technical_terminology": [t.model_dump() for t in gd.technical_terminology],
        "patent_writing_patterns": [w.model_dump() for w in gd.patent_writing_patterns],
        "historically_supported_alternatives": list(gd.historically_supported_alternatives),
        "applicability_conditions_and_limitations": list(gd.applicability_conditions_and_limitations),
        "non_generalizable_historical_details": [n.model_dump() for n in gd.non_generalizable_historical_details],
        "uncertainties": list(gd.uncertainties),
    }

    csa = tanim_input.case_specific_adaptation
    csa_payload = {
        "evidence_sufficiency": csa.evidence_sufficiency,
        "case_specific_adaptation_phrase": csa.case_specific_adaptation_phrase,
        "characteristics": [c.model_dump() for c in csa.characteristics],
        "relationships": [r.model_dump() for r in csa.relationships],
        "limitations_and_uncertainties": [u.model_dump() for u in csa.limitations_and_uncertainties],
    }

    approved_lines = [
        f"- {e.element_id}: {e.canonical_name} (type={e.element_type})"
        for e in tanim_input.all_approved_elements
    ]

    sections = [
        "## Hedef Unsur",
        f"- invention_scope_id: {tanim_input.invention_scope_id}",
        f"- target_element_id: {tanim_input.target_element_id}",
        f"- target_element_name: {tanim_input.target_element_name}",
        "## Onaylanmış Unsur Adları ve Kararlı Kimlikler (Referans Yer Tutucuları İçin)\n"
        + "\n".join(approved_lines),
        "## Dal A Çıktısı — Genel Geçer Tanım (Tarihsel Bilgi)\n```json\n"
        + json.dumps(gd_payload, ensure_ascii=False, indent=2)
        + "\n```",
        "## Dal B Çıktısı — Buluşa Özgü Uyarlama (Mevcut Buluş Kanıtları)\n```json\n"
        + json.dumps(csa_payload, ensure_ascii=False, indent=2)
        + "\n```",
    ]
    if tanim_input.terminology_notes:
        sections.append(
            "## Terminoloji Tutarlılığı Notları\n"
            + "\n".join(f"- {n}" for n in tanim_input.terminology_notes)
        )
    if tanim_input.revision_feedback and tanim_input.revision_feedback.strip():
        sections.append(
            "## İnsan İnceleme Revizyon Geri Bildirimi\n"
            + tanim_input.revision_feedback.strip()
        )
    sections.append(
        f"Yukarıdaki iki yapılandırılmış dal çıktısını birleştirerek `{tanim_input.target_element_id}` — "
        f"`{tanim_input.target_element_name}` için nihai Türkçe patent `Tanım` taslağını "
        "`synthesized_tanim_with_element_ids` alanında (ör. `[E02]` yer tutucularıyla) oluştur."
    )
    if repair_feedback:
        sections.append(
            "## Önceki Çıktı Doğrulama Hataları (Düzelt)\n"
            + "\n".join(f"- {m}" for m in repair_feedback)
        )
    return [
        SystemMessage(content=spec.system_prompt),
        HumanMessage(content="\n\n".join(sections)),
    ]
