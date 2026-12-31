"""Universal lightweight execution contract for bounded semantic and deterministic agents."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field

from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType
from packages.governance.security import DataClassification, ProviderLocality

ExecutionSource = Literal[
    "deterministic",
    "local_model",
    "external_model",
    "mock_provider",
    "expert_authored",
]

AgentExecutionStatus = Literal[
    "completed",
    "waiting_for_input",
    "waiting_for_expert",
    "blocked",
    "failed",
    "stale",
    "not_applicable",
]


def locality_to_execution_source(locality: ProviderLocality) -> ExecutionSource:
    if locality == ProviderLocality.LOCAL:
        return "local_model"
    if locality == ProviderLocality.EXTERNAL_API:
        return "external_model"
    return "mock_provider"


class AgentRoleConfig(DomainModel):
    """Explicit role-specific configuration for any semantic or deterministic agent."""

    agent_id: str = Field(min_length=1)
    agent_version: str = Field(default="1.0", min_length=1)
    prompt_id: str = Field(default="default", min_length=1)
    prompt_version: str = Field(default="1.0", min_length=1)
    schema_version: str = Field(default="1.0", min_length=1)
    provider_key: str = Field(default="mock", min_length=1)
    model_id: str | None = None
    mode: Literal["llm", "deterministic", "mock"] = "llm"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=8192, ge=64, le=32768)
    max_input_tokens: int = Field(default=16000, ge=256, le=2_000_000)
    timeout_seconds: float = Field(default=45.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    requires_vision: bool = False
    purpose: str = "patent_drafting"
    seed: int | None = None

    def configuration_fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class GroundedStatement(DomainModel):
    """Per-statement source-grounded technical assertion (problem, effect, principle, etc.)."""

    statement_id: str = Field(min_length=1)
    kind: Literal[
        "technical_field",
        "technical_problem",
        "limitation",
        "proposed_solution",
        "operating_principle",
        "architecture",
        "operating_condition",
        "technical_effect",
        "process_step",
        "alternative_embodiment",
        "uncertainty",
    ]
    text: str = Field(min_length=1)
    evidence_type: EvidenceType = EvidenceType.EXPLICIT_TEXT
    source_ids: tuple[str, ...] = ()
    span_ids: tuple[str, ...] = ()
    excerpt: str = ""
    is_verified: bool = False


class AgentExecutionEnvelope(DomainModel):
    """Structured provenance and execution record emitted by every agent invocation."""

    agent_id: str = Field(min_length=1)
    agent_version: str = Field(default="1.0", min_length=1)
    prompt_version: str = Field(default="1.0", min_length=1)
    project_key: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    input_artifact_ids: tuple[str, ...] = ()
    input_versions: dict[str, int | str] = Field(default_factory=dict)
    input_content_hashes: tuple[str, ...] = ()
    provider_id: str | None = None
    model_id: str | None = None
    actual_provider: str | None = None
    configuration_fingerprint: str = Field(min_length=8)
    data_classification: DataClassification = DataClassification.INTERNAL
    execution_source: ExecutionSource = "deterministic"
    output_artifact_ids: tuple[str, ...] = ()
    output_version: int = Field(default=1, ge=1)
    warnings: tuple[str, ...] = ()
    validation_findings: tuple[str, ...] = ()
    status: AgentExecutionStatus = "completed"
