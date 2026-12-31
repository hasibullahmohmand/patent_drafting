"""Environment-driven configuration for Cross-Encoder reranking providers."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANKER_BATCH_SIZE = 16
DEFAULT_RERANKER_TIMEOUT_SECONDS = 120.0
DEFAULT_RERANKER_MAX_RETRIES = 2
DEFAULT_RERANKER_CANDIDATE_TOP_K = 50
DEFAULT_RERANKER_FINAL_TOP_K = 10
DEFAULT_RERANKER_MAX_LENGTH = 1024

_COLAB_NOTEBOOK_HOSTS: frozenset[str] = frozenset(
    {
        "colab.research.google.com",
        "colab.sandbox.google.com",
    }
)


def validate_reranker_endpoint_url(raw_url: str) -> str:
    """Validate and normalize a remote reranker HTTP base URL."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError(
            "RERANKER_API_BASE_URL is empty. Configure the active remote HTTP "
            "reranker endpoint (for example, the Cloudflare tunnel URL for port 8001)."
        )
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            f"RERANKER_API_BASE_URL must use http:// or https:// scheme, got {raw_url!r}."
        )
    if not parsed.hostname:
        raise ValueError(
            f"RERANKER_API_BASE_URL must include a hostname, got {raw_url!r}."
        )
    host = parsed.hostname.lower()
    path_lower = parsed.path.lower()
    if host in _COLAB_NOTEBOOK_HOSTS or path_lower.endswith(".ipynb") or "/drive/" in path_lower:
        raise ValueError(
            f"RERANKER_API_BASE_URL points to a Google Colab notebook UI URL ({raw_url!r}), "
            "not a FastAPI reranker endpoint."
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            f"RERANKER_API_BASE_URL must not contain query parameters or fragments: {raw_url!r}."
        )
    return cleaned.rstrip("/")


@dataclass(frozen=True)
class RerankerConfig:
    """Environment-driven configuration for runtime Cross-Encoder reranking."""

    enabled: bool = False
    provider: str = "remote_http"
    model: str = DEFAULT_RERANKER_MODEL
    api_base_url: str = ""
    api_key: str | None = field(default=None, repr=False)
    batch_size: int = DEFAULT_RERANKER_BATCH_SIZE
    timeout_seconds: float = DEFAULT_RERANKER_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_RERANKER_MAX_RETRIES
    candidate_top_k: int = DEFAULT_RERANKER_CANDIDATE_TOP_K
    final_top_k: int = DEFAULT_RERANKER_FINAL_TOP_K
    max_length: int = DEFAULT_RERANKER_MAX_LENGTH
    normalize: bool = False

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"RERANKER_BATCH_SIZE must be positive, got {self.batch_size}.")
        if self.timeout_seconds <= 0:
            raise ValueError(f"RERANKER_TIMEOUT_SECONDS must be positive, got {self.timeout_seconds}.")
        if self.max_retries < 0:
            raise ValueError(f"RERANKER_MAX_RETRIES must be non-negative, got {self.max_retries}.")
        if self.candidate_top_k <= 0 or self.final_top_k <= 0:
            raise ValueError("RERANKER_CANDIDATE_TOP_K and RERANKER_FINAL_TOP_K must be positive.")
        if self.max_length <= 0 or self.max_length > 8192:
            raise ValueError(f"RERANKER_MAX_LENGTH must be in 1..8192, got {self.max_length}.")

    def validated_base_url(self) -> str:
        return validate_reranker_endpoint_url(self.api_base_url)

    def to_safe_dict(self) -> dict[str, object]:
        """Return non-secret configuration dictionary safe for logging and manifests."""
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "api_base_url": self.api_base_url,
            "api_key_configured": bool(self.api_key),
            "batch_size": self.batch_size,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "candidate_top_k": self.candidate_top_k,
            "final_top_k": self.final_top_k,
            "max_length": self.max_length,
            "normalize": self.normalize,
        }


def _parse_bool(raw: str, default: bool) -> bool:
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value {raw!r} in reranker configuration.")


def load_reranker_config(
    env_file: Path | str | None = None,
    *,
    require_base_url: bool = False,
) -> RerankerConfig:
    """Load ``RERANKER_*`` settings from ``.env`` / process environment."""
    from packages.rag.database.connection import load_env

    load_env(env_file)

    enabled = _parse_bool(os.environ.get("RERANKER_ENABLED", ""), False)
    provider = os.environ.get("RERANKER_PROVIDER", "remote_http").strip().lower() or "remote_http"
    model = os.environ.get("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip() or DEFAULT_RERANKER_MODEL
    raw_url = os.environ.get("RERANKER_API_BASE_URL", "").strip()
    base_url = validate_reranker_endpoint_url(raw_url) if (raw_url or require_base_url) else ""
    api_key = os.environ.get("RERANKER_API_KEY", "").strip() or None

    raw_bs = os.environ.get("RERANKER_BATCH_SIZE", "").strip()
    raw_to = os.environ.get("RERANKER_TIMEOUT_SECONDS", "").strip()
    raw_rt = os.environ.get("RERANKER_MAX_RETRIES", "").strip()
    raw_ck = os.environ.get("RERANKER_CANDIDATE_TOP_K", "").strip()
    raw_fk = os.environ.get("RERANKER_FINAL_TOP_K", "").strip()
    raw_ml = os.environ.get("RERANKER_MAX_LENGTH", "").strip()
    normalize = _parse_bool(os.environ.get("RERANKER_NORMALIZE", ""), False)

    return RerankerConfig(
        enabled=enabled,
        provider=provider,
        model=model,
        api_base_url=base_url,
        api_key=api_key,
        batch_size=int(raw_bs) if raw_bs else DEFAULT_RERANKER_BATCH_SIZE,
        timeout_seconds=float(raw_to) if raw_to else DEFAULT_RERANKER_TIMEOUT_SECONDS,
        max_retries=int(raw_rt) if raw_rt else DEFAULT_RERANKER_MAX_RETRIES,
        candidate_top_k=int(raw_ck) if raw_ck else DEFAULT_RERANKER_CANDIDATE_TOP_K,
        final_top_k=int(raw_fk) if raw_fk else DEFAULT_RERANKER_FINAL_TOP_K,
        max_length=int(raw_ml) if raw_ml else DEFAULT_RERANKER_MAX_LENGTH,
        normalize=normalize,
    )
