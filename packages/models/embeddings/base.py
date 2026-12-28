"""Base abstractions, validation, and local runtimes for embedding models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import gc
import json
import math
import os
from typing import Any, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request


class EmbeddingServiceError(RuntimeError):
    """Base error raised by embedding inference providers."""


class EmbeddingConnectionError(EmbeddingServiceError):
    """Raised when the remote embedding runtime is unreachable or disconnected."""


class EmbeddingTimeoutError(EmbeddingServiceError):
    """Raised when a remote embedding request exceeds its configured timeout."""


class EmbeddingModelUnavailableError(EmbeddingServiceError):
    """Raised when a requested embedding model is unknown, unloaded, or unsupported."""


class EmbeddingResponseValidationError(EmbeddingServiceError):
    """Raised when a remote embedding response is malformed or incompatible."""


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Registered configuration for a local open-weight embedding model."""

    key: str
    name: str
    version: str
    quantization: str
    dimensions: int
    runtime: str
    description: str
    model_id: str
    max_tokens: int
    normalize: bool = True
    default_batch_size: int = 32


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Validate finiteness and return a unit L2-norm float vector."""
    if not vector:
        raise ValueError("Cannot L2-normalize an empty vector.")

    values = [float(v) for v in vector]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Embedding vector contains non-finite values (NaN or Inf).")

    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")

    return [v / norm for v in values]


def validate_vectors(
    vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimensions: int,
    normalize: bool = True,
) -> list[list[float]]:
    """Validate batch count, dimensionality, finiteness, and optional L2 normalization."""
    if len(vectors) != expected_count:
        raise ValueError(
            f"Expected {expected_count} embedding vectors, got {len(vectors)}."
        )

    validated: list[list[float]] = []
    for idx, raw_vec in enumerate(vectors):
        if len(raw_vec) != expected_dimensions:
            raise ValueError(
                f"Vector at index {idx} has {len(raw_vec)} dimensions; "
                f"expected {expected_dimensions}."
            )
        if normalize:
            validated.append(l2_normalize(raw_vec))
        else:
            values = [float(v) for v in raw_vec]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"Vector at index {idx} contains non-finite values (NaN or Inf)."
                )
            validated.append(values)

    return validated


class BaseEmbedder(ABC):
    """Common interface for local embedding backends (Ollama, SentenceTransformers)."""

    def __init__(self, spec: EmbeddingModelSpec) -> None:
        self.spec = spec

    def format_document(self, text: str) -> str:
        """Apply model-specific document formatting (default: raw text)."""
        return text

    def format_query(self, query: str, instruction: str | None = None) -> str:
        """Apply model-specific query formatting (default: raw query)."""
        del instruction
        return query

    def count_tokens(self, text: str) -> int | None:
        """Return exact tokenizer token count when supported by the runtime."""
        del text
        return None

    def unload(self) -> None:
        """Release model and accelerator memory when supported by the runtime."""
        return None

    @abstractmethod
    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Compute raw embedding vectors for one batch of formatted texts."""

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Embed already-formatted texts in batches and validate outputs."""
        if not texts:
            return []

        effective_batch_size = batch_size or self.spec.default_batch_size
        if effective_batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), effective_batch_size):
            batch = list(texts[start : start + effective_batch_size])
            raw_vectors = self._embed_batch(batch)
            validated = validate_vectors(
                raw_vectors,
                expected_count=len(batch),
                expected_dimensions=self.spec.dimensions,
                normalize=self.spec.normalize,
            )
            all_vectors.extend(validated)
        return all_vectors

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Format and embed corpus documents."""
        formatted = [self.format_document(t) for t in texts]
        return self.embed_texts(formatted, batch_size=batch_size)

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        instruction: str | None = None,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Format and embed search queries."""
        formatted = [self.format_query(q, instruction=instruction) for q in queries]
        return self.embed_texts(formatted, batch_size=batch_size)

    def embed_query(
        self,
        text: str,
        *,
        instruction: str | None = None,
    ) -> list[float]:
        """Format and embed a single non-blank search query."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query text must be a non-blank string.")
        return self.embed_queries([text], instruction=instruction)[0]


class OllamaEmbedder(BaseEmbedder):
    """Local Ollama ``/api/embed`` client using Python standard library HTTP."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        *,
        base_url: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        super().__init__(spec)
        resolved = (
            base_url
            if base_url is not None
            else os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        )
        self.base_url = resolved.strip().rstrip("/") or "http://127.0.0.1:11434"
        self.timeout_seconds = timeout_seconds

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = ""
            raise RuntimeError(
                f"Ollama HTTP {exc.code} at {url} for model {self.spec.model_id!r}"
                + (f": {err_body}" if err_body else "")
                + f". Ensure the model is pulled (`ollama pull {self.spec.model_id}`)."
            ) from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url} ({exc.reason}). "
                "Start Ollama locally and ensure the model is pulled "
                f"(`ollama pull {self.spec.model_id}`)."
            ) from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON response from Ollama at {url}: {raw[:200]}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Unexpected Ollama response type at {url}: {type(parsed).__name__}")
        return parsed

    def check_available(self) -> None:
        """Verify Ollama is reachable and ``spec.model_id`` is pulled locally."""
        self._post_json("/api/show", {"model": self.spec.model_id})

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        payload = {
            "model": self.spec.model_id,
            "input": list(texts),
            "truncate": True,
        }
        response = self._post_json("/api/embed", payload)
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, list):
            raise RuntimeError(
                f"Ollama /api/embed response missing 'embeddings' list: {list(response.keys())}"
            )
        return [[float(x) for x in vec] for vec in embeddings]


class SentenceTransformersEmbedder(BaseEmbedder):
    """Local HuggingFace ``sentence-transformers`` runtime with lazy model loading."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        *,
        device: str | None = None,
        config_kwargs: dict[str, Any] | None = None,
        token: str | None = None,
    ) -> None:
        super().__init__(spec)
        self.device = device
        self.config_kwargs = config_kwargs
        self.token = token
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            import torch  # type: ignore[import-not-found]
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers and torch are required for runtime "
                f"{self.spec.runtime!r} ({self.spec.model_id}). "
                "Install them in .venv before running HuggingFace models."
            ) from exc

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if (
            resolved_device.startswith("cuda")
            and self.spec.quantization == "bf16"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError(
                f"Model {self.spec.key!r} requires bf16, which is not natively supported on "
                "this CUDA device. Use an L4/A100 GPU, CPU, or an fp16/fp32 model variant."
            )

        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        model_kwargs: dict[str, Any] = {}
        if self.spec.quantization in dtype_map and resolved_device != "cpu":
            model_kwargs["torch_dtype"] = dtype_map[self.spec.quantization]

        kwargs: dict[str, Any] = {"device": resolved_device}
        if model_kwargs:
            kwargs["model_kwargs"] = model_kwargs
        if self.config_kwargs is not None:
            kwargs["config_kwargs"] = self.config_kwargs
        if self.token:
            kwargs["token"] = self.token

        self._model = SentenceTransformer(self.spec.model_id, **kwargs)
        return self._model

    def count_tokens(self, text: str) -> int | None:
        model = self._load_model()
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return None
        try:
            encoded = tokenizer.encode(text, add_special_tokens=True, truncation=False)
            return len(encoded)
        except Exception:
            return None

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load_model()
        encoded = model.encode(
            list(texts),
            batch_size=len(texts),
            normalize_embeddings=self.spec.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return encoded.tolist()
