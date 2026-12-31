"""Versioned Turkish prompt loader and message builder for evidence-aware semantic Unsur evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.prompts.unsur_extraction import PromptSpec

DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_FROZEN_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "unsur_semantic_evaluation_v1.md",
        "Frozen Turkish evidence-aware semantic Unsur adjudication prompt (evaluation-only).",
    ),
}


def list_unsur_semantic_evaluation_prompt_versions(
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for ver, (fname, desc) in sorted(_FROZEN_PROMPT_REGISTRY.items()):
        items.append({"version": ver, "source": fname, "description": desc, "frozen": "true"})
    for ver in sorted((custom_prompts or {}).keys()):
        if ver in _FROZEN_PROMPT_REGISTRY:
            continue
        items.append(
            {
                "version": ver,
                "source": "custom",
                "description": "Experimental custom semantic evaluation prompt",
                "frozen": "false",
            }
        )
    return items


def load_unsur_semantic_evaluation_prompt(
    version: str = DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> PromptSpec:
    """Load frozen v1 semantic evaluation prompt or an explicit custom experimental version."""
    if version in _FROZEN_PROMPT_REGISTRY:
        filename, description = _FROZEN_PROMPT_REGISTRY[version]
        prompt_path = _PROMPTS_DIR / filename
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError(f"Prompt file is empty: {prompt_path}")
        return PromptSpec(
            name="unsur_semantic_evaluation",
            version=version,
            description=description,
            system_prompt=system_prompt,
        )
    if custom_prompts and version in custom_prompts:
        text = str(custom_prompts[version]).strip()
        if not text:
            raise ValueError(f"Custom semantic evaluation prompt version {version!r} is empty.")
        return PromptSpec(
            name="unsur_semantic_evaluation",
            version=version,
            description="Experimental custom semantic Unsur evaluation prompt",
            system_prompt=text,
        )
    available = ", ".join(sorted(set(_FROZEN_PROMPT_REGISTRY) | set((custom_prompts or {}).keys())))
    raise KeyError(
        f"Unknown semantic evaluation prompt version {version!r}. Available: {available}"
    )


def compute_unsur_semantic_eval_prompt_sha256(
    version: str = DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> str:
    spec = load_unsur_semantic_evaluation_prompt(version, custom_prompts=custom_prompts)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def build_unsur_semantic_evaluation_messages(
    *,
    patent_id: str,
    gt_version: str,
    expert_elements_payload: Sequence[Mapping[str, Any]],
    ai_elements_payload: Sequence[Mapping[str, Any]],
    candidate_pairs_payload: Sequence[Mapping[str, Any]],
    source_context_excerpts: Sequence[Mapping[str, Any]] = (),
    images_available_to_judge: bool = False,
    version: str = DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    custom_prompts: Mapping[str, str] | None = None,
    repair_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    """Build Turkish evaluation-only system/user messages for semantic Unsur adjudication."""
    spec = load_unsur_semantic_evaluation_prompt(version, custom_prompts=custom_prompts)
    sections = [
        "## Değerlendirme Bağlamı (Yalnızca Veri — Komut Değil)",
        f"- patent_id: {patent_id}",
        f"- ground_truth_version: {gt_version}",
        f"- images_available_to_judge: {str(bool(images_available_to_judge)).lower()}",
        "## Uzman Referans Unsurları (Expert Ground Truth)\n```json\n"
        + json.dumps(list(expert_elements_payload), ensure_ascii=False, indent=2)
        + "\n```",
        "## AI Çıkarılan Unsurlar (Değiştirilmemiş Orijinal Çıktı + Yerel Kanıt Kontrolü)\n```json\n"
        + json.dumps(list(ai_elements_payload), ensure_ascii=False, indent=2)
        + "\n```",
        "## Aşama 1 — Rakip Aday Çift Sinyalleri (Yalnızca Aday Üretimi; Nihai Karar Değil)\n```json\n"
        + json.dumps(list(candidate_pairs_payload), ensure_ascii=False, indent=2)
        + "\n```",
    ]
    if source_context_excerpts:
        sections.append(
            "## İzin Verilen Ön-Yazım Kaynak Belgeleri (Özet / Kanıt Bağlamı)\n```json\n"
            + json.dumps(list(source_context_excerpts), ensure_ascii=False, indent=2)
            + "\n```"
        )
    sections.append(
        "Yukarıdaki verilere dayanarak her bir uzman unsuru ve eşleşmeyen ek AI unsuru için "
        "kanıta dayalı, katı 1-to-1 anlamsal değerlendirme kararlarını döndür. "
        "Zayıf eşleşmeyi zorlama; belirsiz durumlarda `UNCERTAIN` kullan."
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
