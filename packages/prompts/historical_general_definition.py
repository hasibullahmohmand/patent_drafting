"""Versioned Turkish prompt loader, context budgeter, and message builder for Branch A (historical-only)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.retrieval import SelectedHistoricalDefinitionRecord
from packages.domain.tanim import HistoricalGeneralDefinitionInput
from packages.prompts.knowledge_aggregation import (
    ContextBudgetExceededError,
    estimate_tokens,
)
from packages.prompts.unsur_extraction import PromptSpec

DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent
_FROZEN_PROMPT_REGISTRY: dict[str, tuple[str, str]] = {
    "v1": (
        "historical_general_definition_v1.md",
        "Frozen Phase 4.3 Turkish historical-only General Definition prompt (strictly no BBF text/images).",
    ),
}


def list_historical_general_definition_prompt_versions(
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


def load_historical_general_definition_prompt(
    version: str = DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> PromptSpec:
    """Load frozen v1 historical-only prompt or an explicit custom experimental version."""
    if version in _FROZEN_PROMPT_REGISTRY:
        filename, description = _FROZEN_PROMPT_REGISTRY[version]
        prompt_path = _PROMPTS_DIR / filename
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError(f"Prompt file is empty: {prompt_path}")
        return PromptSpec(
            name="historical_general_definition",
            version=version,
            description=description,
            system_prompt=system_prompt,
        )
    if custom_prompts and version in custom_prompts:
        text = str(custom_prompts[version]).strip()
        if not text:
            raise ValueError(f"Custom prompt version {version!r} is empty.")
        return PromptSpec(
            name="historical_general_definition",
            version=version,
            description="Experimental custom historical-only General Definition prompt",
            system_prompt=text,
        )
    available = ", ".join(sorted(set(_FROZEN_PROMPT_REGISTRY) | set((custom_prompts or {}).keys())))
    raise KeyError(
        f"Unknown historical general definition prompt version {version!r}. Available: {available}"
    )


def compute_historical_general_def_prompt_sha256(
    version: str = DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> str:
    spec = load_historical_general_definition_prompt(version, custom_prompts=custom_prompts)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparedHistoricalGeneralDefContext:
    """Budgeted historical-only context (strictly zero BBF text, images, or invention facts)."""

    terminology_context_text: str
    historical_evidence_text: str
    included_definitions: tuple[SelectedHistoricalDefinitionRecord, ...]
    omitted_definitions: tuple[dict[str, Any], ...]
    deduplicated_duplicates_count: int
    estimated_input_tokens: int
    max_input_tokens: int
    configured_output_budget: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "strategy": "historical_only_general_definition",
            "selected_historical_definition_count": len(self.included_definitions) + len(self.omitted_definitions) + self.deduplicated_duplicates_count,
            "deduplicated_duplicates_count": self.deduplicated_duplicates_count,
            "included_historical_definition_count": len(self.included_definitions),
            "included_historical_definition_ids": [int(d.historical_definition_id) for d in self.included_definitions],
            "omitted_historical_definitions": list(self.omitted_definitions),
            "estimated_input_tokens": self.estimated_input_tokens,
            "max_input_tokens": self.max_input_tokens,
            "configured_output_budget": self.configured_output_budget,
        }


def _format_hist_record(rec: SelectedHistoricalDefinitionRecord, idx: int) -> str:
    all_elems = ", ".join(rec.historical_patent_all_elements) if rec.historical_patent_all_elements else "(bilinmiyor)"
    return "\n".join(
        [
            f"#### Geçmiş Tanım #{idx}",
            f"- historical_definition_id: {rec.historical_definition_id}",
            f"- historical_patent_id: {rec.historical_patent_id} | patent_code: {rec.historical_patent_code}",
            f"- historical_patent_title: {rec.historical_patent_title or '(yok)'}",
            f"- historical_element_id: {rec.historical_element_id} | historical_element_name: {rec.historical_element_name}",
            f"- source_position: {rec.source_position or '(yok)'} | source_rows: {rec.source_rows}",
            f"- historical_patent_all_elements: {all_elems}",
            f"- exact_historical_tanim: {rec.definition_text}",
        ]
    )


def prepare_historical_general_definition_context(
    hg_input: HistoricalGeneralDefinitionInput,
    *,
    max_historical_references: int | None = None,
    max_input_tokens: int = 16_000,
    configured_output_budget: int = 4_096,
) -> PreparedHistoricalGeneralDefContext:
    """Prepare deduplicated, budgeted historical-only context without BBF data."""
    if max_input_tokens <= 0:
        raise ValueError(f"max_input_tokens must be positive, got {max_input_tokens}.")
    if max_historical_references is not None and max_historical_references < 0:
        raise ValueError(f"max_historical_references must be non-negative, got {max_historical_references}.")

    term_list = ", ".join(hg_input.approved_terminology_context) if hg_input.approved_terminology_context else "(yok)"
    terminology_text = "\n".join(
        [
            "## Hedef Unsur ve Terminoloji Bağlamı (Yalnızca Ayrıştırma Amaçlı — BBF Olgu Kanıtı Değildir)",
            f"- target_element_id: {hg_input.target_element_id}",
            f"- target_element_name: {hg_input.target_element_name}",
            f"- target_element_type: {hg_input.target_element_type or '(belirtilmedi)'}",
            f"- invention_title (yalnızca bağlam): {hg_input.invention_title or '(belirtilmedi)'}",
            f"- approved_element_names (yalnızca terminoloji bağlamı): {term_list}",
        ]
    )

    mandatory_tokens = estimate_tokens(terminology_text) + 350
    if mandatory_tokens > max_input_tokens:
        raise ContextBudgetExceededError(
            f"Terminology context requires ~{mandatory_tokens} tokens, exceeding max_input_tokens={max_input_tokens}."
        )

    unique_defs: list[SelectedHistoricalDefinitionRecord] = []
    seen_ids: set[int] = set()
    dup_count = 0
    for rec in hg_input.selected_historical_definitions:
        did = int(rec.historical_definition_id)
        if did in seen_ids:
            dup_count += 1
            continue
        seen_ids.add(did)
        unique_defs.append(rec)

    included: list[SelectedHistoricalDefinitionRecord] = []
    omitted: list[dict[str, Any]] = []
    blocks: list[str] = []
    used_tokens = mandatory_tokens

    for rec in unique_defs:
        if max_historical_references is not None and len(included) >= max_historical_references:
            omitted.append(
                {
                    "historical_definition_id": int(rec.historical_definition_id),
                    "historical_patent_code": rec.historical_patent_code,
                    "reason": f"max_historical_references={max_historical_references} limit reached",
                }
            )
            continue
        blk = _format_hist_record(rec, len(included) + 1)
        blk_tokens = estimate_tokens(blk)
        if used_tokens + blk_tokens > max_input_tokens:
            omitted.append(
                {
                    "historical_definition_id": int(rec.historical_definition_id),
                    "historical_patent_code": rec.historical_patent_code,
                    "reason": f"input token budget exceeded ({used_tokens + blk_tokens} > {max_input_tokens})",
                }
            )
            continue
        included.append(rec)
        blocks.append(blk)
        used_tokens += blk_tokens

    if blocks:
        historical_text = (
            "## Seçilmiş Geçmiş Patent Tanım Kayıtları\n"
            "(Yalnızca geçmiş örneklerdir; referans numaralarını kopyalama ve hukuki CGK ilan etme.)\n\n"
            + "\n\n".join(blocks)
        )
    else:
        historical_text = (
            "## Seçilmiş Geçmiş Patent Tanım Kaydı Yok\n"
            "evidence_sufficiency='insufficient' döndür."
        )

    return PreparedHistoricalGeneralDefContext(
        terminology_context_text=terminology_text,
        historical_evidence_text=historical_text,
        included_definitions=tuple(included),
        omitted_definitions=tuple(omitted),
        deduplicated_duplicates_count=dup_count,
        estimated_input_tokens=used_tokens,
        max_input_tokens=max_input_tokens,
        configured_output_budget=configured_output_budget,
    )


def build_historical_general_definition_messages(
    hg_input: HistoricalGeneralDefinitionInput,
    *,
    prepared_context: PreparedHistoricalGeneralDefContext,
    version: str = DEFAULT_HISTORICAL_GENERAL_DEF_PROMPT_VERSION,
    custom_prompts: Mapping[str, str] | None = None,
    repair_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    """Build strictly historical-only system and human messages (zero images, zero BBF content)."""
    spec = load_historical_general_definition_prompt(version, custom_prompts=custom_prompts)
    sections = [
        prepared_context.terminology_context_text,
        prepared_context.historical_evidence_text,
        (
            f"Yukarıdaki geçmiş Tanım kayıtlarına dayanarak yalnızca `{hg_input.target_element_id}` — "
            f"`{hg_input.target_element_name}` için genel teknik tanım bileşenini yapılandır. "
            "Buluşa özgü olgu üretme, nihai Tanım veya İstem yazma."
        ),
    ]
    if repair_feedback:
        err_lines = "\n".join(f"- {msg}" for msg in repair_feedback)
        sections.append(
            "## Önceki Çıktı Doğrulama Hataları (Düzelt)\n"
            + err_lines
        )
    return [
        SystemMessage(content=spec.system_prompt),
        HumanMessage(content="\n\n".join(sections)),
    ]
