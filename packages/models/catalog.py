"""Verified OpenRouter candidate models and catalog-based checks (modality, pricing, cost estimates).

Why this module exists
----------------------
Model IDs, modalities and prices change. Experiments therefore pin the five team-recommended
candidates by their exact catalog IDs, verified against a dated snapshot of the public catalog
(``data/experiments/model_catalog/openrouter_models_<date>.json``, fetched without credentials).
Paid IDs are used by default; ``:free`` variants exist but have rate limits and different provider
data policies, so they are not used as silent substitutes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from models.base import ModelSpec


@dataclass(frozen=True)
class CandidateModel:
    label: str
    model_id: str
    input_modalities: tuple[str, ...]
    usd_per_m_input: float
    usd_per_m_output: float
    context_length: int


CATALOG_SNAPSHOT_DATE = "2026-12-30"
# Verified against the public OpenRouter catalog snapshot of CATALOG_SNAPSHOT_DATE.
CANDIDATES: tuple[CandidateModel, ...] = (
    CandidateModel("Nemotron 3 Ultra 550B-A55B", "nvidia/nemotron-3-ultra-550b-a55b", ("text",), 0.30, 1.20, 262144),
    CandidateModel("GLM 5.3", "z-ai/glm-5.3", ("text",), 0.077, 1.554, 1048576),
    CandidateModel("Gemma 4 31B", "google/gemma-4-31b-it", ("image", "text", "video"), 0.087, 0.146, 262144),
    CandidateModel("Gemma 4 26B-A4B", "google/gemma-4-26b-a4b-it", ("image", "text", "video"), 0.045, 0.221, 262144),
    CandidateModel("Nemotron 3.5 Super VL", "nvidia/nemotron-3.5-super-vl", ("text", "image", "video"), 0.15, 0.47, 1048576),
)
CANDIDATES_BY_ID = {c.model_id: c for c in CANDIDATES}


def load_catalog(path: Path) -> dict[str, dict]:
    return {m["id"]: m for m in json.loads(Path(path).read_text(encoding="utf-8"))["data"]}


def verify_candidates(catalog: dict[str, dict]) -> list[dict]:
    """Compare pinned candidates with a catalog snapshot; report missing models or changed facts."""
    rows = []
    for c in CANDIDATES:
        entry = catalog.get(c.model_id)
        if entry is None:
            rows.append({"model_id": c.model_id, "status": "missing_from_catalog"})
            continue
        pricing = entry.get("pricing", {})
        modalities = tuple(entry.get("architecture", {}).get("input_modalities", []))
        price_in, price_out = float(pricing.get("prompt", 0)) * 1e6, float(pricing.get("completion", 0)) * 1e6
        changed = []
        if set(modalities) != set(c.input_modalities):
            changed.append("modalities")
        if abs(price_in - c.usd_per_m_input) > 1e-6 or abs(price_out - c.usd_per_m_output) > 1e-6:
            changed.append("pricing")
        rows.append({"model_id": c.model_id, "status": "changed" if changed else "verified", "changed": changed,
                     "input_modalities": modalities, "usd_per_m_input": round(price_in, 4), "usd_per_m_output": round(price_out, 4),
                     "supported_parameters": entry.get("supported_parameters", [])})
    return rows


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    c = CANDIDATES_BY_ID[model_id]
    return input_tokens / 1e6 * c.usd_per_m_input + output_tokens / 1e6 * c.usd_per_m_output


def candidate_spec(model_id: str, *, temperature: float = 0.0, max_tokens: int = 2048, seed: int = 42) -> ModelSpec:
    c = CANDIDATES_BY_ID[model_id]
    return ModelSpec("openrouter", c.model_id, temperature=temperature, max_tokens=max_tokens, seed=seed,
                     extra={"accepts_images": "image" in c.input_modalities})
