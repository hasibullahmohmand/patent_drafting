"""Versioned Turkish prompt loaders and message builders for Phase 5 Claim Generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from packages.domain.claims import (
    ClaimDependencyGraph,
    ClaimFeatureAnalysisResult,
    ClaimGenerationInput,
    ClaimPlan,
    ClaimValidationResult,
    DraftedClaim,
)
from packages.prompts.unsur_extraction import PromptSpec

DEFAULT_CLAIM_PROMPT_VERSION = "v1"

_PROMPTS_DIR = Path(__file__).resolve().parent

_CLAIM_PROMPT_REGISTRY: dict[str, dict[str, tuple[str, str]]] = {
    "claim_feature_analysis": {
        "v1": (
            "claim_feature_analysis_v1.md",
            "Phase 5.1 Turkish atomic claim feature analysis prompt.",
        ),
    },
    "claim_planning": {
        "v1": (
            "claim_planning_v1.md",
            "Phase 5.2 Turkish claim planning prompt.",
        ),
    },
    "claim_drafting": {
        "v1": (
            "claim_drafting_v1.md",
            "Phase 5.4 Turkish patent claim drafting prompt (ile karakterize edilen).",
        ),
    },
    "claim_semantic_validation": {
        "v1": (
            "claim_semantic_validation_v1.md",
            "Phase 5.5 Turkish claim semantic validation critic prompt.",
        ),
    },
}


def list_claim_prompt_versions(stage: str) -> list[dict[str, str]]:
    registry = _CLAIM_PROMPT_REGISTRY.get(stage)
    if not registry:
        raise KeyError(f"Unknown claim prompt stage: {stage!r}")
    return [
        {"version": ver, "source": fname, "description": desc, "frozen": "true"}
        for ver, (fname, desc) in sorted(registry.items())
    ]


def load_claim_prompt(
    stage: str,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
    *,
    custom_prompts: Mapping[str, str] | None = None,
) -> PromptSpec:
    if custom_prompts and version in custom_prompts:
        text = str(custom_prompts[version]).strip()
        if not text:
            raise ValueError(f"Custom prompt for {stage!r}/{version!r} is empty.")
        return PromptSpec(
            name=stage,
            version=version,
            description=f"Custom experimental prompt for {stage}.",
            system_prompt=text,
        )
    registry = _CLAIM_PROMPT_REGISTRY.get(stage)
    if not registry:
        raise KeyError(f"Unknown claim prompt stage: {stage!r}")
    if version not in registry:
        raise KeyError(
            f"Unknown prompt version {version!r} for {stage!r}. Available: {sorted(registry.keys())}"
        )
    filename, description = registry[version]
    path = _PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return PromptSpec(
        name=stage,
        version=version,
        description=description,
        system_prompt=text,
    )


def compute_claim_prompt_sha256(stage: str, version: str = DEFAULT_CLAIM_PROMPT_VERSION) -> str:
    spec = load_claim_prompt(stage, version)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def _format_claim_input_context(claim_input: ClaimGenerationInput) -> dict[str, object]:
    ref_map = {
        m.element_id: (
            m.reference_number
            if m.status in {"approved", "human_corrected"} and m.reference_number
            else None
        )
        for m in claim_input.reference_mappings
    }
    return {
        "invention_id": claim_input.invention_id,
        "invention_title": claim_input.invention_title,
        "main_subject": claim_input.main_subject,
        "technical_field": claim_input.technical_field,
        "claim_style": claim_input.claim_style,
        "invention_analysis": claim_input.invention_analysis.model_dump(),
        "approved_elements": [
            {
                "element_id": e.element_id,
                "canonical_name": e.canonical_name,
                "element_type": e.element_type,
                "parent_element_id": e.parent_element_id,
                "reference_number": ref_map.get(e.element_id),
                "technical_role": e.technical_role,
                "alternatives": e.alternatives,
                "merged_terms": e.merged_terms,
            }
            for e in claim_input.approved_elements
        ],
        "has_approved_reference_numbers": any(v is not None for v in ref_map.values()),
        "tanims": [t.model_dump() for t in claim_input.tanims],
        "prior_art_context": claim_input.prior_art_context.model_dump(),
        "source_evidence": [ev.model_dump() for ev in claim_input.source_evidence],
    }


def build_claim_feature_analysis_messages(
    claim_input: ClaimGenerationInput,
    *,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
    repair_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    spec = load_claim_prompt("claim_feature_analysis", version)
    ctx = _format_claim_input_context(claim_input)
    sections = [
        "## Buluş Bağlamı, Onaylı Unsurlar, Faz 4.5 Tanımlar ve Kanıtlar\n```json\n"
        + json.dumps(ctx, ensure_ascii=False, indent=2)
        + "\n```",
        "Yukarıdaki tüm unsurları, tanımları ve kanıtları birlikte analiz ederek atomik teknik özellikleri çıkar ve sınıflandır. "
        "Yalnızca verilen `element_id`, `tanim_id` ve `evidence_id` kimliklerini kullan.",
    ]
    if repair_feedback:
        sections.append(
            "## Önceki Çıktı Doğrulama Hataları (Düzelt)\n"
            + "\n".join(f"- {m}" for m in repair_feedback)
        )
    return [SystemMessage(content=spec.system_prompt), HumanMessage(content="\n\n".join(sections))]


def build_claim_planning_messages(
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    *,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
    revision_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    spec = load_claim_prompt("claim_planning", version)
    ctx = _format_claim_input_context(claim_input)
    fa_payload = {
        "main_invention_subject_tr": feature_analysis.main_invention_subject_tr,
        "features": [f.model_dump() for f in feature_analysis.features],
        "analysis_notes": feature_analysis.analysis_notes,
    }
    sections = [
        "## Buluş Bağlamı ve Kanıtlar\n```json\n"
        + json.dumps(ctx, ensure_ascii=False, indent=2)
        + "\n```",
        "## Faz 5.1 Özellik Analizi Çıktısı\n```json\n"
        + json.dumps(fa_payload, ensure_ascii=False, indent=2)
        + "\n```",
        "Doğru bağımsızlık ve teknik kalıtım (DAG) yapısına sahip İstem Planını oluştur. "
        "Alternatif uygulamaları kardeş düğümler olarak aynı üst isteme bağla.",
    ]
    if revision_feedback:
        sections.append(
            "## Grafik / Doğrulama Revizyon Geri Bildirimi (Zorunlu Düzelt)\n"
            + "\n".join(f"- {m}" for m in revision_feedback)
        )
    return [SystemMessage(content=spec.system_prompt), HumanMessage(content="\n\n".join(sections))]


def build_claim_drafting_messages(
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    claim_plan: ClaimPlan,
    dependency_graph: ClaimDependencyGraph,
    *,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
    revision_feedback: Sequence[str] | None = None,
) -> list[BaseMessage]:
    spec = load_claim_prompt("claim_drafting", version)
    ctx = _format_claim_input_context(claim_input)
    graph_payload = {
        "topological_order": dependency_graph.topological_order,
        "id_to_number": dependency_graph.id_to_number,
        "nodes": [n.model_dump() for n in dependency_graph.nodes],
        "alternative_groups": dependency_graph.alternative_groups,
    }
    plan_payload = {
        "planned_claims": [p.model_dump() for p in claim_plan.planned_claims],
        "multi_independent_flag": claim_plan.multi_independent_flag,
        "planning_notes": claim_plan.planning_notes,
    }
    features_payload = [f.model_dump() for f in feature_analysis.features]

    sections = [
        "## Buluş Bağlamı, Onaylı Unsurlar, Referans Eşleştirmeleri ve Tanımlar\n```json\n"
        + json.dumps(ctx, ensure_ascii=False, indent=2)
        + "\n```",
        "## Çıkarılmış Teknik Özellikler\n```json\n"
        + json.dumps(features_payload, ensure_ascii=False, indent=2)
        + "\n```",
        "## Doğrulanmış İstem Planı\n```json\n"
        + json.dumps(plan_payload, ensure_ascii=False, indent=2)
        + "\n```",
        "## Doğrulanmış İstem Bağımlılık Grafiği (DEĞİŞTİRME)\n```json\n"
        + json.dumps(graph_payload, ensure_ascii=False, indent=2)
        + "\n```",
        f"Hedef istem üslubu: `{claim_input.claim_style}`. "
        "İstemleri kesinlikle doğrulanan `claim_number` sırasına göre yaz ve "
        "`depends_on_numbers` ile `dependency_mode` alanlarını grafikle birebir eşleştir. "
        "Onaylı referans numarası yoksa metinde parantez içinde sayı/harf referansı kullanma.",
    ]
    if revision_feedback:
        sections.append(
            "## Revizyon / Düzeltme Geri Bildirimi\n"
            + "\n".join(f"- {m}" for m in revision_feedback)
        )
    return [SystemMessage(content=spec.system_prompt), HumanMessage(content="\n\n".join(sections))]


def build_claim_draft_revision_messages(
    claims: Sequence[DraftedClaim],
    validation_result: ClaimValidationResult,
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    claim_plan: ClaimPlan,
    dependency_graph: ClaimDependencyGraph,
    *,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
) -> list[BaseMessage]:
    base_msgs = build_claim_drafting_messages(
        claim_input,
        feature_analysis,
        claim_plan,
        dependency_graph,
        version=version,
    )
    current_payload = [
        {
            "temp_claim_id": c.temp_claim_id,
            "claim_number": c.claim_number,
            "claim_type": c.claim_type,
            "depends_on": c.depends_on,
            "dependency_mode": c.dependency_mode,
            "claim_text": c.claim_text,
        }
        for c in sorted(claims, key=lambda x: x.claim_number)
    ]
    issues = [
        f"[{i.severity.upper()}] İstem {i.claim_number or 'Genel'} ({i.check_name}): {i.message}"
        + (f" | Öneri: {i.suggested_fix}" if i.suggested_fix else "")
        for i in (validation_result.errors + validation_result.warnings)
    ]
    rev_block = (
        "\n\n## Mevcut Taslak İstemler\n```json\n"
        + json.dumps(current_payload, ensure_ascii=False, indent=2)
        + "\n```\n\n## Doğrulama Bulguları (Yalnızca Hatalı/Sorunlu Kısımları Düzelt)\n"
        + "\n".join(f"- {line}" for line in issues)
        + (
            "\n\n## Revizyon Talimatları\n"
            + "\n".join(f"- {r}" for r in validation_result.revision_instructions)
            if validation_result.revision_instructions
            else ""
        )
    )
    return [
        base_msgs[0],
        HumanMessage(content=str(base_msgs[1].content) + rev_block),
    ]


def build_claim_semantic_validation_messages(
    claims: Sequence[DraftedClaim],
    dependency_graph: ClaimDependencyGraph,
    claim_input: ClaimGenerationInput,
    feature_analysis: ClaimFeatureAnalysisResult,
    *,
    version: str = DEFAULT_CLAIM_PROMPT_VERSION,
) -> list[BaseMessage]:
    spec = load_claim_prompt("claim_semantic_validation", version)
    ctx = _format_claim_input_context(claim_input)
    payload = {
        "context": ctx,
        "features": [f.model_dump() for f in feature_analysis.features],
        "dependency_graph_nodes": [n.model_dump() for n in dependency_graph.nodes],
        "alternative_groups": dependency_graph.alternative_groups,
        "drafted_claims": [c.model_dump() for c in sorted(claims, key=lambda x: x.claim_number)],
    }
    human = (
        "## Denetlenecek İstem Seti ve Kaynak Bağlam\n```json\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n```\n\n"
        "Yukarıdaki istem setini kanıta dayalılık, tanımlarla tutarlılık, temel özellik kapsamı, "
        "bağımlı istem anlamlılığı, alternatif tutarlılığı ve Türkçe terminoloji açısından denetle."
    )
    return [SystemMessage(content=spec.system_prompt), HumanMessage(content=human)]
