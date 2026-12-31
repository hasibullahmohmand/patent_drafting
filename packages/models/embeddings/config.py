"""Environment-driven configuration for embedding inference providers."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_EMBEDDING_TIMEOUT_SECONDS = 60.0
DEFAULT_EMBEDDING_MAX_RETRIES = 2
SUPPORTED_EMBEDDING_PROVIDERS: frozenset[str] = frozenset({"remote_http"})

_COLAB_NOTEBOOK_HOSTS: frozenset[str] = frozenset(
    {
        "colab.research.google.com",
        "colab.sandbox.google.com",
    }
)


def validate_embedding_endpoint_url(raw_url: str) -> str:
    """Validate and normalize an embedding service base URL.

    Rejects missing schemes, missing hostnames, and Google Colab notebook UI URLs
    that are not HTTP inference endpoints.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError(
            "EMBEDDING_API_BASE_URL is empty. Configure the remote HTTP inference "
            "endpoint (for example, the active Cloudflare tunnel URL exposed by Colab)."
        )

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(
            f"EMBEDDING_API_BASE_URL must use http:// or https:// scheme, got {raw_url!r}."
        )
    if not parsed.hostname:
        raise ValueError(
            f"EMBEDDING_API_BASE_URL must include a hostname, got {raw_url!r}."
        )

    host = parsed.hostname.lower()
    path_lower = parsed.path.lower()
    if (
        host in _COLAB_NOTEBOOK_HOSTS
        or path_lower.endswith(".ipynb")
        or "/drive/" in path_lower
    ):
        raise ValueError(
            f"EMBEDDING_API_BASE_URL points to a Google Colab notebook/UI URL ({raw_url!r}), "
            "not an embedding inference endpoint. Start the FastAPI server and tunnel "
            "inside Colab and configure the exposed HTTPS tunnel base URL instead."
        )

    if parsed.query or parsed.fragment:
        raise ValueError(
            f"EMBEDDING_API_BASE_URL must not contain query parameters or fragments: {raw_url!r}."
        )

    return cleaned.rstrip("/")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Environment-driven configuration for runtime embedding generation."""

    provider: str = "remote_http"
    api_base_url: str = ""
    api_key: str | None = field(default=None, repr=False)
    timeout_seconds: float = DEFAULT_EMBEDDING_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_EMBEDDING_MAX_RETRIES
    default_model: str = ""

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError(
                f"EMBEDDING_TIMEOUT_SECONDS must be positive, got {self.timeout_seconds}."
            )
        if self.max_retries < 0:
            raise ValueError(
                f"EMBEDDING_MAX_RETRIES must be non-negative, got {self.max_retries}."
            )

    def validated_base_url(self) -> str:
        """Return the validated base URL or raise ``ValueError`` if invalid."""
        return validate_embedding_endpoint_url(self.api_base_url)


def load_embedding_config(
    env_file: Path | str | None = None,
    *,
    require_base_url: bool = False,
) -> EmbeddingConfig:
    """Load ``EMBEDDING_*`` variables from ``.env`` / process environment."""
    from packages.rag.database.connection import load_env

    load_env(env_file)

    provider = os.environ.get("EMBEDDING_PROVIDER", "remote_http").strip().lower() or "remote_http"
    raw_base_url = os.environ.get("EMBEDDING_API_BASE_URL", "").strip()
    base_url = (
        validate_embedding_endpoint_url(raw_base_url)
        if (raw_base_url or require_base_url)
        else ""
    )

    raw_api_key = os.environ.get("EMBEDDING_API_KEY", "").strip()
    api_key = raw_api_key or None

    raw_timeout = os.environ.get("EMBEDDING_TIMEOUT_SECONDS", "").strip()
    timeout_seconds = (
        float(raw_timeout) if raw_timeout else DEFAULT_EMBEDDING_TIMEOUT_SECONDS
    )

    raw_retries = os.environ.get("EMBEDDING_MAX_RETRIES", "").strip()
    max_retries = int(raw_retries) if raw_retries else DEFAULT_EMBEDDING_MAX_RETRIES

    default_model = os.environ.get("EMBEDDING_DEFAULT_MODEL", "").strip()

    return EmbeddingConfig(
        provider=provider,
        api_base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        default_model=default_model,
    )
