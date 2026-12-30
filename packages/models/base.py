"""Shared model-interface types: model specs, data classification and external-call guards.

Why this module exists
----------------------
Agents and the graph must not care which backend answers a prompt, but experiments must record
exactly which model did. ``ModelSpec`` is the single, explicit description of a model used in a run
(no implicit defaults, no silent switching). ``DataClassification`` travels with every case so that
external adapters can refuse corporate data: only ``synthetic`` and ``public_authorized`` inputs may
leave the machine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class DataClassification(str, Enum):
    SYNTHETIC = "synthetic"
    PUBLIC_AUTHORIZED = "public_authorized"
    CORPORATE_CONFIDENTIAL = "corporate_confidential"


EXTERNALLY_ALLOWED = frozenset({DataClassification.SYNTHETIC, DataClassification.PUBLIC_AUTHORIZED})


class ExternalCallBlocked(RuntimeError):
    """Raised when an external model call is not permitted (data class, kill switch, missing key)."""


class ModelMismatchError(RuntimeError):
    """Raised when a provider answers with a different model than the one requested."""


@dataclass(frozen=True)
class ModelSpec:
    """Explicit model configuration recorded with every span and experiment arm."""

    provider: str  # "fake" | "openrouter" | "local_qwen"
    model_id: str
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 42
    json_mode: bool = True
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def coerce_classification(value) -> DataClassification:
    if isinstance(value, DataClassification):
        return value
    try:
        return DataClassification(str(value))
    except ValueError as exc:
        raise ExternalCallBlocked(f"unknown data classification: {value!r}") from exc
