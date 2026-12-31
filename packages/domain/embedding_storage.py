"""Validated domain contracts for persistent embedding storage."""

import math
import struct
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, StringConstraints, model_validator

from packages.domain.base import DomainModel
from packages.domain.embeddings import EmbeddingBatch, EmbeddingConfig

MAX_STORAGE_DIMENSION = 16000
NORMALIZATION_TOLERANCE = 1e-3

Sha256Digest = Annotated[
    str,
    StringConstraints(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
        strip_whitespace=False,
        strict=True,
    ),
]

PositiveId = Annotated[int, Field(gt=0)]

EmbeddingPurpose = Literal["document", "query"]


def to_float32_vector(
    vector: tuple[float, ...],
) -> tuple[float, ...]:
    """Convert a vector to its persistent float32 representation."""
    try:
        converted = tuple(
            struct.unpack(
                "!f",
                struct.pack("!f", value),
            )[0]
            for value in vector
        )
    except (OverflowError, struct.error) as exc:
        raise ValueError(
            "Embedding exceeds float32 storage limits."
        ) from exc

    if not all(math.isfinite(value) for value in converted):
        raise ValueError(
            "Embedding contains non-finite float32 values."
        )

    return converted


class EmbeddingModelIdentity(DomainModel):
    """Identity of one persistent embedding space."""

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False,
    )

    config: EmbeddingConfig
    config_fingerprint: Sha256Digest
    artifact_fingerprint: Sha256Digest

    @model_validator(mode="after")
    def validate_identity(self):
        if self.config.dimension > MAX_STORAGE_DIMENSION:
            raise ValueError(
                "Embedding dimension exceeds storage limit."
            )

        if self.config_fingerprint != self.config.fingerprint:
            raise ValueError(
                "Embedding configuration fingerprint mismatch."
            )

        return self

    @classmethod
    def from_config(
        cls,
        config: EmbeddingConfig,
        artifact_fingerprint: str,
    ):
        return cls(
            config=config,
            config_fingerprint=config.fingerprint,
            artifact_fingerprint=artifact_fingerprint,
        )


class StoredEmbeddingModel(EmbeddingModelIdentity):
    """Persistent embedding model with its database identity."""

    id: PositiveId


class EmbeddingRecord(DomainModel):
    """Embedding validated for persistent storage."""

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False,
    )

    embedding_model_id: PositiveId

    dimension: int = Field(
        gt=0,
        le=MAX_STORAGE_DIMENSION,
    )

    normalized: bool
    purpose: EmbeddingPurpose
    input_sha256: Sha256Digest

    vector: tuple[float, ...] = Field(
        min_length=1,
        max_length=MAX_STORAGE_DIMENSION,
    )

    @model_validator(mode="after")
    def validate_storage_vector(self):
        if len(self.vector) != self.dimension:
            raise ValueError(
                "Embedding storage dimension mismatch."
            )

        norm = math.hypot(*self.vector)

        if not math.isfinite(norm) or norm == 0:
            raise ValueError(
                "Invalid embedding norm."
            )

        if self.normalized and abs(
            norm - 1.0
        ) > NORMALIZATION_TOLERANCE:
            raise ValueError(
                "Embedding is not normalized."
            )

        converted = to_float32_vector(self.vector)

        stored_norm = math.hypot(*converted)

        if not math.isfinite(stored_norm) or stored_norm == 0:
            raise ValueError(
                "Invalid float32 embedding norm."
            )

        if self.normalized and abs(
            stored_norm - 1.0
        ) > NORMALIZATION_TOLERANCE:
            raise ValueError(
                "Float32 embedding is not normalized."
            )

        object.__setattr__(
            self,
            "vector",
            converted,
        )

        return self

    @classmethod
    def from_batch(
        cls,
        model: StoredEmbeddingModel,
        batch: EmbeddingBatch,
        *,
        artifact_fingerprint: str,
        index: int,
    ):
        if type(index) is not int:
            raise ValueError(
                "Embedding index must be an integer."
            )

        if not 0 <= index < len(batch.vectors):
            raise ValueError(
                "Embedding index is out of range."
            )

        if batch.config != model.config:
            raise ValueError(
                "Embedding batch configuration mismatch."
            )

        if artifact_fingerprint != model.artifact_fingerprint:
            raise ValueError(
                "Embedding batch artifact mismatch."
            )

        return cls(
            embedding_model_id=model.id,
            dimension=model.config.dimension,
            normalized=model.config.normalized,
            purpose=batch.purpose,
            input_sha256=batch.input_hashes[index],
            vector=batch.vectors[index],
        )


class StoredEmbeddingRecord(EmbeddingRecord):
    """Persistent vector with its database identity."""

    id: PositiveId


class RepresentationEmbedding(DomainModel):
    """Bind a search representation to a document embedding."""

    model_config = ConfigDict(frozen=True)

    search_representation_id: PositiveId
    embedding_model_id: PositiveId
    embedding_record_id: PositiveId
    input_sha256: Sha256Digest
    purpose: Literal["document"] = "document"

    @classmethod
    def from_record(
        cls,
        *,
        search_representation_id: int,
        input_sha256: str,
        record: StoredEmbeddingRecord,
    ):
        if record.purpose != "document":
            raise ValueError(
                "Query embeddings cannot be bound to representations."
            )

        if input_sha256 != record.input_sha256:
            raise ValueError(
                "Representation input hash mismatch."
            )

        return cls(
            search_representation_id=search_representation_id,
            embedding_model_id=record.embedding_model_id,
            embedding_record_id=record.id,
            input_sha256=input_sha256,
        )
