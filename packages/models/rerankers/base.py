"""Base abstractions, model specifications, exceptions, and validation for Cross-Encoder rerankers.

Unlike bi-encoder embedding models (``packages/models/embeddings/``), Cross-Encoder
rerankers score ``(query, candidate_text)`` pairs directly and return scalar relevance
scores (raw logits or optional sigmoid-normalized probabilities). Their outputs are
never stored in PostgreSQL dense vector tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol, Sequence


class RerankerServiceError(RuntimeError):
    """Base error for remote or local reranker inference failures."""


class RerankerConnectionError(RerankerServiceError):
    """Raised when the remote reranker HTTP service cannot be reached."""


class RerankerTimeoutError(RerankerServiceError):
    """Raised when a remote reranker HTTP request times out."""


class RerankerModelUnavailableError(RerankerServiceError):
    """Raised when the requested reranker model is unknown or unloaded."""


class RerankerResponseValidationError(RerankerServiceError):
    """Raised when a reranker response fails schema, identity, count, or finite-score validation."""


@dataclass(frozen=True)
class RerankerModelSpec:
    """Registered Cross-Encoder reranker model metadata."""

    key: str
    name: str
    model_id: str
    architecture: str
    languages: str
    max_length: int
    recommended_max_length: int
    default_precision: str
    score_type: str
    default_normalize: bool
    default_batch_size: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "languages": self.languages,
            "max_length": self.max_length,
            "recommended_max_length": self.recommended_max_length,
            "default_precision": self.default_precision,
            "score_type": self.score_type,
            "default_normalize": self.default_normalize,
            "default_batch_size": self.default_batch_size,
            "description": self.description,
        }


BGE_RERANKER_V2_M3_SPEC = RerankerModelSpec(
    key="bge-reranker-v2-m3",
    name="BGE-Reranker-v2-M3",
    model_id="BAAI/bge-reranker-v2-m3",
    architecture="XLM-RoBERTa-Large Cross-Encoder (bge-m3, ~568M params)",
    languages="Multilingual (100+ languages including Turkish and English)",
    max_length=8192,
    recommended_max_length=1024,
    default_precision="fp16",
    score_type="raw_logit (unbounded; higher = more relevant; optional sigmoid normalize to [0, 1])",
    default_normalize=False,
    default_batch_size=16,
    description=(
        "Official BAAI/bge-reranker-v2-m3 multilingual Cross-Encoder reranker "
        "(AutoModelForSequenceClassification). Native fp16 recommended; fine-tuned "
        "up to 1024 tokens with 8192 absolute architectural limit."
    ),
)


@dataclass(frozen=True)
class RerankerPairScore:
    """Validated score and optional truncation telemetry for one candidate."""

    candidate_id: str
    score: float
    token_length: int | None = None
    truncated: bool | None = None
    query_truncated: bool | None = None
    candidate_truncated: bool | None = None
    query_token_length: int | None = None
    candidate_token_length: int | None = None
    untruncated_token_length: int | None = None
    telemetry_source: str | None = None


@dataclass(frozen=True)
class RerankerBatchResult:
    """Validated result returned for a single query reranking call."""

    model: str
    model_revision: str | None
    precision: str | None
    max_length: int | None
    normalized: bool
    latency_seconds: float
    results: tuple[RerankerPairScore, ...]
    truncation_stats: dict[str, Any] = field(default_factory=dict)
    server_inference_seconds: float | None = None
    gpu_memory_allocated_mb: float | None = None


class RerankerProvider(Protocol):
    """Provider-independent Cross-Encoder reranking protocol."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score ``(query, candidate_text)`` pairs and return aligned finite floats."""
        ...

    def rerank_documents(
        self,
        query: str,
        documents: Sequence[tuple[str, str]],
        *,
        max_length: int | None = None,
        normalize: bool | None = None,
    ) -> RerankerBatchResult:
        """Score candidate ``(candidate_id, text)`` documents for one query."""
        ...


def validate_scores(scores: Sequence[Any], *, expected_count: int) -> list[float]:
    """Validate score count and confirm every score is a finite non-boolean number."""
    if len(scores) != expected_count:
        raise RerankerResponseValidationError(
            f"Reranker score count mismatch: expected {expected_count}, got {len(scores)}."
        )
    validated: list[float] = []
    for idx, val in enumerate(scores):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise RerankerResponseValidationError(
                f"Invalid reranker score at index {idx}: expected number, got {type(val).__name__}."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise RerankerResponseValidationError(
                f"Invalid reranker score at index {idx}: non-finite value ({fval!r})."
            )
        validated.append(fval)
    return validated
