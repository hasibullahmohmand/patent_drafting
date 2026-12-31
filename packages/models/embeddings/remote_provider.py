"""Remote HTTP embedding provider targeting the Colab FastAPI embedding service.

Actual Colab API contract (verified against the running FastAPI service):
  - ``GET  /health``          -> ``{"status", "device", "gpu", "loaded_models", "failed_models"}``
  - ``GET  /v1/models``       -> ``{"object": "list", "data": [{"id", "metadata", ...}]}``
  - ``POST /v1/embeddings``   -> request:  ``{"model", "input": str | list[str], "input_type", "instruction", "normalize"}``
                                 response: ``{"object": "list", "data": [{"object": "embedding", "index": int, "embedding": list[float]}], "model": str, "usage": {...}}``
  - ``POST /embed``           -> convenience endpoint
  - ``POST /api/embed``       -> Ollama-compatible endpoint

To prevent double-formatting and maintain a single source of truth with offline
generation, ``RemoteHttpEmbedder`` applies the repository's exact model-specific
document/query formatters locally and sends ``input_type="raw"`` to ``/v1/embeddings``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import socket
import time
from typing import Any, Mapping, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request

from packages.models.embeddings.base import (
    BaseEmbedder,
    EmbeddingConnectionError,
    EmbeddingModelSpec,
    EmbeddingModelUnavailableError,
    EmbeddingResponseValidationError,
    EmbeddingServiceError,
    EmbeddingTimeoutError,
    validate_vectors,
)
from packages.models.embeddings.config import (
    EmbeddingConfig,
    validate_embedding_endpoint_url,
)
from packages.models.embeddings.embeddinggemma import (
    _format_gemma_document,
    _format_gemma_query,
)
from packages.models.embeddings.qwen import _format_qwen_query

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
_REMOTE_SUPPORTED_KEYS: tuple[str, ...] = (
    "qwen3-embedding-0.6b-hf-fp16",
    "patentsberta-fp16",
    "embeddinggemma-2-hf-fp32",
)


@dataclass(frozen=True)
class RemoteEmbeddingHealth:
    """Snapshot returned by ``GET /health`` on the remote embedding service."""

    status: str
    device: str | None
    gpu: str | None
    loaded_models: dict[str, dict[str, Any]]
    failed_models: dict[str, str]
    endpoint_url: str
    latency_seconds: float


def _sanitize_error_detail(raw: str, *, api_key: str | None = None, limit: int = 240) -> str:
    detail = " ".join(raw.split())
    if api_key:
        detail = detail.replace(api_key, "[REDACTED]")
    if len(detail) > limit:
        detail = detail[:limit] + "..."
    return detail


def _is_timeout_reason(reason: Any) -> bool:
    return isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower()


def _parse_model_list(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise EmbeddingResponseValidationError(
            "Malformed /v1/models response: expected object with 'data' list."
        )
    items: list[dict[str, Any]] = []
    for entry in payload["data"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise EmbeddingResponseValidationError(
                "Malformed /v1/models entry: expected object with string 'id'."
            )
        items.append(entry)
    return items


def _parse_embeddings_response(
    payload: Any,
    *,
    expected_count: int,
) -> tuple[str | None, list[list[float]]]:
    if not isinstance(payload, dict):
        raise EmbeddingResponseValidationError(
            f"Malformed /v1/embeddings response: expected JSON object, got {type(payload).__name__}."
        )
    data = payload.get("data")
    if not isinstance(data, list):
        raise EmbeddingResponseValidationError(
            "Malformed /v1/embeddings response: missing 'data' list."
        )
    if len(data) != expected_count:
        raise EmbeddingResponseValidationError(
            f"Malformed /v1/embeddings response: expected {expected_count} vectors, got {len(data)}."
        )

    returned_model = payload.get("model")
    if returned_model is not None and not isinstance(returned_model, str):
        raise EmbeddingResponseValidationError(
            "Malformed /v1/embeddings response: 'model' must be a string when present."
        )

    indexed_vectors: dict[int, list[float]] = {}
    for pos, item in enumerate(data):
        if not isinstance(item, dict):
            raise EmbeddingResponseValidationError(
                f"Malformed /v1/embeddings entry at position {pos}: expected object."
            )
        idx = item.get("index", pos)
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise EmbeddingResponseValidationError(
                f"Malformed /v1/embeddings entry at position {pos}: invalid 'index'."
            )
        if idx in indexed_vectors:
            raise EmbeddingResponseValidationError(
                f"Malformed /v1/embeddings response: duplicate vector index {idx}."
            )
        raw_vec = item.get("embedding")
        if not isinstance(raw_vec, list) or not raw_vec:
            raise EmbeddingResponseValidationError(
                f"Malformed /v1/embeddings entry at index {idx}: 'embedding' must be a non-empty list."
            )
        parsed_vec: list[float] = []
        for elem in raw_vec:
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                raise EmbeddingResponseValidationError(
                    f"Malformed /v1/embeddings entry at index {idx}: non-numeric vector value."
                )
            fval = float(elem)
            if not math.isfinite(fval):
                raise EmbeddingResponseValidationError(
                    f"Invalid embedding vector at index {idx}: contains NaN or Infinity."
                )
            parsed_vec.append(fval)
        indexed_vectors[idx] = parsed_vec

    expected_indices = list(range(expected_count))
    if sorted(indexed_vectors) != expected_indices:
        raise EmbeddingResponseValidationError(
            f"Malformed /v1/embeddings response: expected indices {expected_indices}, "
            f"got {sorted(indexed_vectors)}."
        )

    return returned_model, [indexed_vectors[i] for i in expected_indices]


class RemoteHttpEmbeddingClient:
    """Standard-library HTTP client with bounded retries and strict error handling."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self.base_url = validate_embedding_endpoint_url(config.api_base_url)

    def _headers(self, *, has_body: bool) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "ARIES-Patent-RAG/1.0",
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[Any, float]:
        url = f"{self.base_url}{path}"
        body_bytes = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = self._headers(has_body=body_bytes is not None)
        max_attempts = 1 + int(self.config.max_retries)

        last_exc: EmbeddingServiceError | None = None
        for attempt in range(1, max_attempts + 1):
            req = urllib_request.Request(url, data=body_bytes, headers=headers, method=method)
            t0 = time.perf_counter()
            try:
                with urllib_request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    raw = resp.read().decode("utf-8")
                elapsed = time.perf_counter() - t0
                try:
                    return json.loads(raw), elapsed
                except json.JSONDecodeError as exc:
                    raise EmbeddingResponseValidationError(
                        f"Invalid JSON returned by embedding service at {path} (HTTP 200)."
                    ) from exc
            except urllib_error.HTTPError as exc:
                err_text = ""
                try:
                    err_text = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    err_text = ""
                safe_detail = _sanitize_error_detail(err_text, api_key=self.config.api_key)

                if exc.code in {404, 503} and path in {"/v1/embeddings", "/api/embed"}:
                    raise EmbeddingModelUnavailableError(
                        f"Remote embedding model unavailable at {path} (HTTP {exc.code}): "
                        f"{safe_detail or 'no error details provided'}."
                    ) from exc

                if exc.code in _TRANSIENT_HTTP_STATUSES and attempt < max_attempts:
                    last_exc = EmbeddingConnectionError(
                        f"Transient HTTP {exc.code} from embedding service at {path}: "
                        f"{safe_detail or exc.reason}."
                    )
                elif exc.code in {401, 403}:
                    raise EmbeddingServiceError(
                        f"Authentication failed at embedding service {path} (HTTP {exc.code}). "
                        "Verify EMBEDDING_API_KEY configuration."
                    ) from exc
                else:
                    raise EmbeddingServiceError(
                        f"Embedding service returned HTTP {exc.code} at {path}: "
                        f"{safe_detail or exc.reason}."
                    ) from exc
            except (TimeoutError, socket.timeout) as exc:
                last_exc = EmbeddingTimeoutError(
                    f"Embedding request to {path} timed out after "
                    f"{self.config.timeout_seconds:.1f}s (attempt {attempt}/{max_attempts})."
                )
                if attempt >= max_attempts:
                    raise last_exc from exc
            except urllib_error.URLError as exc:
                if _is_timeout_reason(exc.reason):
                    last_exc = EmbeddingTimeoutError(
                        f"Embedding request to {path} timed out after "
                        f"{self.config.timeout_seconds:.1f}s (attempt {attempt}/{max_attempts})."
                    )
                    if attempt >= max_attempts:
                        raise last_exc from exc
                else:
                    last_exc = EmbeddingConnectionError(
                        f"Cannot reach remote embedding service at {self.base_url} "
                        f"({exc.reason}). The Colab runtime or tunnel may be disconnected."
                    )
                    if attempt >= max_attempts:
                        raise last_exc from exc
            except OSError as exc:
                last_exc = EmbeddingConnectionError(
                    f"Network error contacting remote embedding service at {self.base_url}: {exc}"
                )
                if attempt >= max_attempts:
                    raise last_exc from exc

            backoff = min(2.0 ** (attempt - 1) * 0.5, 4.0)
            time.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    def health_check(self) -> RemoteEmbeddingHealth:
        """Query ``GET /health`` and return structured service health metadata."""
        payload, elapsed = self._request_json("GET", "/health")
        if not isinstance(payload, dict):
            raise EmbeddingResponseValidationError(
                "Malformed /health response: expected JSON object."
            )
        status = str(payload.get("status", ""))
        loaded = payload.get("loaded_models")
        failed = payload.get("failed_models")
        if not status or not isinstance(loaded, dict):
            raise EmbeddingResponseValidationError(
                "Malformed /health response: missing 'status' or 'loaded_models' mapping."
            )
        return RemoteEmbeddingHealth(
            status=status,
            device=str(payload["device"]) if payload.get("device") is not None else None,
            gpu=str(payload["gpu"]) if payload.get("gpu") is not None else None,
            loaded_models={str(k): dict(v) for k, v in loaded.items() if isinstance(v, dict)},
            failed_models={
                str(k): str(v) for k, v in (failed.items() if isinstance(failed, dict) else ())
            },
            endpoint_url=self.base_url,
            latency_seconds=elapsed,
        )

    def list_models(self) -> list[dict[str, Any]]:
        """Query ``GET /v1/models`` and validate OpenAI-compatible entries."""
        payload, _ = self._request_json("GET", "/v1/models")
        return _parse_model_list(payload)

    def request_embeddings(
        self,
        model_key: str,
        texts: Sequence[str],
        *,
        input_type: str = "raw",
        instruction: str | None = None,
        normalize: bool = True,
    ) -> tuple[str | None, list[list[float]], float]:
        """Call ``POST /v1/embeddings`` and validate returned JSON structure."""
        if not texts:
            return model_key, [], 0.0
        request_body: dict[str, Any] = {
            "model": model_key,
            "input": list(texts),
            "input_type": input_type,
            "normalize": normalize,
        }
        if instruction is not None:
            request_body["instruction"] = instruction
        payload, elapsed = self._request_json("POST", "/v1/embeddings", request_body)
        returned_model, vectors = _parse_embeddings_response(
            payload, expected_count=len(texts)
        )
        return returned_model, vectors, elapsed


class RemoteHttpEmbedder(BaseEmbedder):
    """``BaseEmbedder`` backed by the remote Google Colab HTTP embedding service."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        client: RemoteHttpEmbeddingClient,
    ) -> None:
        super().__init__(spec)
        self.client = client
        self.last_latency_seconds: float = 0.0

    def format_document(self, text: str) -> str:
        if self.spec.key == "embeddinggemma-2-hf-fp32":
            return _format_gemma_document(text)
        return text

    def format_query(self, query: str, instruction: str | None = None) -> str:
        if self.spec.key == "qwen3-embedding-0.6b-hf-fp16":
            return _format_qwen_query(query, instruction=instruction)
        if self.spec.key == "embeddinggemma-2-hf-fp32":
            return _format_gemma_query(query, instruction=instruction)
        return query

    def _verify_returned_model(self, returned_model: str | None) -> None:
        if returned_model is None:
            return
        accepted = {self.spec.key.lower(), self.spec.model_id.lower()}
        if returned_model.strip().lower() not in accepted:
            raise EmbeddingResponseValidationError(
                f"Remote embedding service returned unexpected model {returned_model!r} "
                f"for requested model {self.spec.key!r}. Refusing silent model substitution."
            )

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        returned_model, vectors, elapsed = self.client.request_embeddings(
            self.spec.key,
            texts,
            input_type="raw",
            normalize=self.spec.normalize,
        )
        self.last_latency_seconds = elapsed
        self._verify_returned_model(returned_model)

        try:
            return validate_vectors(
                vectors,
                expected_count=len(texts),
                expected_dimensions=self.spec.dimensions,
                normalize=self.spec.normalize,
            )
        except ValueError as exc:
            raise EmbeddingResponseValidationError(
                f"Embedding validation failed for model {self.spec.key!r}: {exc}"
            ) from exc

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Embed pre-formatted texts across HTTP batches while summing remote latency."""
        if not texts:
            self.last_latency_seconds = 0.0
            return []
        effective_batch_size = batch_size or self.spec.default_batch_size
        if effective_batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

        total_latency = 0.0
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), effective_batch_size):
            batch = list(texts[start : start + effective_batch_size])
            batch_vecs = self._embed_batch(batch)
            total_latency += self.last_latency_seconds
            all_vectors.extend(batch_vecs)
        self.last_latency_seconds = total_latency
        return all_vectors


class RemoteEmbeddingProvider:
    """Provider-independent facade for remote embedding generation."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        client: RemoteHttpEmbeddingClient | None = None,
        supported_model_keys: Sequence[str] = _REMOTE_SUPPORTED_KEYS,
    ) -> None:
        self.config = config
        self.client = client if client is not None else RemoteHttpEmbeddingClient(config)
        self.supported_model_keys: tuple[str, ...] = tuple(supported_model_keys)
        self._embedders: dict[str, RemoteHttpEmbedder] = {}
        self.last_latency_seconds: float = 0.0

    def health_check(self) -> RemoteEmbeddingHealth:
        """Check remote service health and loaded model inventory."""
        return self.client.health_check()

    def list_available_models(self) -> list[dict[str, Any]]:
        """List models advertised by the remote service."""
        return self.client.list_models()

    def get_embedder(self, model_id: str) -> RemoteHttpEmbedder:
        """Resolve a registered remote-compatible ``RemoteHttpEmbedder`` strictly."""
        from packages.models.embeddings.factory import get_model_spec

        try:
            spec = get_model_spec(model_id)
        except KeyError as exc:
            raise EmbeddingModelUnavailableError(str(exc)) from exc

        if spec.key not in self.supported_model_keys:
            available = ", ".join(self.supported_model_keys)
            raise EmbeddingModelUnavailableError(
                f"Embedding model {spec.key!r} (runtime={spec.runtime!r}, "
                f"quantization={spec.quantization!r}) is not supported by the remote "
                f"Colab embedding service. Supported remote models: {available}. "
                "Silent fallback to another model is disabled."
            )

        if spec.key not in self._embedders:
            self._embedders[spec.key] = RemoteHttpEmbedder(spec, self.client)
        return self._embedders[spec.key]

    def embed_query(
        self,
        text: str,
        model_id: str,
        *,
        instruction: str | None = None,
    ) -> list[float]:
        """Generate one validated query vector using the specified remote model."""
        embedder = self.get_embedder(model_id)
        vec = embedder.embed_query(text, instruction=instruction)
        self.last_latency_seconds = embedder.last_latency_seconds
        return vec

    def embed_queries(
        self,
        queries: Sequence[str],
        model_id: str,
        *,
        instruction: str | None = None,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate validated query vectors in batch using the specified remote model."""
        embedder = self.get_embedder(model_id)
        vecs = embedder.embed_queries(queries, instruction=instruction, batch_size=batch_size)
        self.last_latency_seconds = embedder.last_latency_seconds
        return vecs

    def embed_documents(
        self,
        texts: Sequence[str],
        model_id: str,
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate validated document vectors using the specified remote model."""
        embedder = self.get_embedder(model_id)
        vecs = embedder.embed_documents(texts, batch_size=batch_size)
        self.last_latency_seconds = embedder.last_latency_seconds
        return vecs


def verify_remote_models_match_registry(
    health: Mapping[str, Any] | RemoteEmbeddingHealth,
) -> list[dict[str, Any]]:
    """Compare remote ``/health`` loaded models against ``MODEL_REGISTRY`` specs."""
    from packages.models.embeddings.factory import get_model_spec

    loaded = (
        health.loaded_models
        if isinstance(health, RemoteEmbeddingHealth)
        else dict(health.get("loaded_models", {}))
    )
    report: list[dict[str, Any]] = []
    for key in _REMOTE_SUPPORTED_KEYS:
        spec = get_model_spec(key)
        remote_info = loaded.get(key)
        if remote_info is None:
            report.append(
                {
                    "model_key": key,
                    "available": False,
                    "compatible": False,
                    "reason": "Model not loaded on remote service.",
                }
            )
            continue
        dim_match = int(remote_info.get("dimensions", -1)) == spec.dimensions
        id_match = str(remote_info.get("model_id", "")) == spec.model_id
        quant_match = str(remote_info.get("quantization", "")) == spec.quantization
        compatible = dim_match and id_match and quant_match
        report.append(
            {
                "model_key": key,
                "available": True,
                "compatible": compatible,
                "expected": {
                    "model_id": spec.model_id,
                    "dimensions": spec.dimensions,
                    "quantization": spec.quantization,
                },
                "remote": {
                    "model_id": remote_info.get("model_id"),
                    "dimensions": remote_info.get("dimensions"),
                    "quantization": remote_info.get("quantization"),
                    "db_id": remote_info.get("db_id"),
                },
            }
        )
    return report
