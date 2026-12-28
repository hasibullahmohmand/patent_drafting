"""Immutable identities and validated dense embedding results."""

import hashlib
import math
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from packages.domain.base import DomainModel


class EmbeddingConfig(DomainModel):
    """Identify one embedding space, including preprocessing and execution settings."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    implementation_version: str = Field(min_length=1)
    dimension: int = Field(gt=0, le=65536)
    pooling: str = Field(min_length=1)
    normalized: bool = True
    max_tokens: int = Field(gt=0)
    preprocessing_version: str = Field(min_length=1)
    query_prefix: str = ""
    document_prefix: str = ""
    precision: Literal["float32", "float16", "bfloat16"] = "float32"
    device: Literal["cpu", "cuda"] = "cpu"

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class EmbeddingBatch(DomainModel):
    """Ordered vectors bound to a configuration and exact input hashes."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    config: EmbeddingConfig
    purpose: Literal["document", "query"]
    input_hashes: tuple[str, ...] = Field(min_length=1)
    vectors: tuple[tuple[float, ...], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_vectors(self):
        if len(self.input_hashes) != len(self.vectors):
            raise ValueError("Embedding count mismatch.")
        for digest, vector in zip(self.input_hashes, self.vectors, strict=True):
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid input hash.")
            if len(vector) != self.config.dimension:
                raise ValueError("Embedding dimension mismatch.")
            norm = math.hypot(*vector)
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Invalid embedding norm.")
            if self.config.normalized and not math.isclose(norm, 1.0, abs_tol=1e-3):
                raise ValueError("Embedding is not normalized.")
        return self
