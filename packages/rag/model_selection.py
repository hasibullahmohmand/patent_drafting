"""Pure, fail-closed embedding model selection and retrieval identity contracts."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from packages.models.errors import ModelError

RETRIEVAL_POLICY_VERSION = "3"


class EmbeddingSelectionError(ModelError):
    """The requested embedding space cannot be used safely."""


def select_embedding_model(
    models: Sequence[Mapping[str, Any]],
    *,
    requested_model_id: str | None = None,
    config_fingerprint: str | None = None,
    artifact_fingerprint: str | None = None,
    default_model_id: str | None = None,
) -> dict[str, Any] | None:
    """Pick exactly one persisted model identity, or None when none is registered.

    An explicitly requested model that is missing or ambiguous is an error. Without
    an explicit request, the default model is used when present, otherwise the only
    registered model; anything else must be chosen explicitly.
    """

    def _narrow(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if (not config_fingerprint or row["config_fingerprint"] == config_fingerprint)
            and (not artifact_fingerprint or row["artifact_fingerprint"] == artifact_fingerprint)
        ]

    rows = [dict(row) for row in models]
    is_explicit = bool(requested_model_id or config_fingerprint or artifact_fingerprint)

    if is_explicit:
        matches = _narrow(
            [
                row
                for row in rows
                if not requested_model_id or row["model_id"] == requested_model_id
            ]
        )
        label = requested_model_id or "the configured fingerprint"
        if not matches:
            raise EmbeddingSelectionError(
                f"Selected embedding model '{label}' has no persisted corpus embeddings. "
                "Generate them with patent_api.embedding_cli or select another model."
            )
        if len(matches) > 1:
            raise EmbeddingSelectionError(
                f"Multiple configurations found for embedding model '{label}'; "
                "set PATENT_EMBEDDING_CONFIG_FINGERPRINT explicitly."
            )
        return matches[0]

    if not rows:
        return None
    defaults = [row for row in rows if row["model_id"] == default_model_id]
    if len(defaults) == 1:
        return defaults[0]
    if not defaults and len(rows) == 1:
        return rows[0]
    raise EmbeddingSelectionError(
        "Multiple embedding models exist in the database; set PATENT_EMBEDDING_MODEL "
        "(and PATENT_EMBEDDING_CONFIG_FINGERPRINT when needed) explicitly."
    )


def fingerprint(payload: Any) -> str:
    """Stable SHA-256 of a JSON-serializable payload."""
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def retrieval_identity(
    *,
    representation_type: str,
    corpus_fingerprint: str,
    method: str,
    config_fingerprint: str | None,
    artifact_fingerprint: str | None,
    promotion_fingerprint: str,
    top_k: int,
) -> str:
    """Identity of a retrieval environment; any change makes earlier runs non-reusable."""
    return fingerprint(
        {
            "policy": RETRIEVAL_POLICY_VERSION,
            "representation_type": representation_type,
            "corpus": corpus_fingerprint,
            "method": method,
            "config": config_fingerprint,
            "artifact": artifact_fingerprint,
            "promotions": promotion_fingerprint,
            "top_k": top_k,
        }
    )
