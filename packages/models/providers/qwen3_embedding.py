"""Local dense Qwen/Qwen3-Embedding-0.6B embedding provider."""

from pathlib import Path
from threading import Lock
from typing import Literal

from packages.domain.embeddings import EmbeddingConfig
from packages.models.artifacts import (
    QWEN3_MODEL_ID,
    QWEN3_REVISION,
    validate_approved_qwen3_artifact,
)
from packages.models.device import resolve_torch_dtype
from packages.models.errors import ModelError

QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a technical patent element name, function, properties, and "
    "invention context, retrieve relevant corporate patent element definitions "
    "and terminology\nQuery: "
)

_MAX_OOM_SPLIT_DEPTH = 4


def create_qwen3_config(
    *,
    device: str = "cuda",
    precision: str = "float16",
    max_tokens: int = 1280,
    query_prefix: str = QWEN3_QUERY_INSTRUCTION,
) -> EmbeddingConfig:
    return EmbeddingConfig(
        model_id=QWEN3_MODEL_ID,
        revision=QWEN3_REVISION,
        provider_id="transformers",
        implementation_version="1",
        dimension=1024,
        pooling="last_token",
        normalized=True,
        max_tokens=max_tokens,
        preprocessing_version="1",
        query_prefix=query_prefix,
        document_prefix="",
        precision=precision,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
    )


def validate_qwen3_config(config: EmbeddingConfig) -> None:
    if (
        config.model_id != QWEN3_MODEL_ID
        or config.revision != QWEN3_REVISION
        or config.provider_id != "transformers"
        or config.implementation_version != "1"
        or config.preprocessing_version != "1"
        or config.dimension != 1024
        or config.pooling != "last_token"
        or not config.normalized
        or not 2 <= config.max_tokens <= 32768
        or not config.query_prefix
        or config.document_prefix
    ):
        raise ModelError("Unsupported Qwen3-Embedding-0.6B configuration.")


def last_token_pool(last_hidden_states, attention_mask, torch_mod):
    """Official Qwen3-Embedding last-token pooling supporting left or right padding."""
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1, :]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch_mod.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


class Qwen3EmbeddingProvider:
    """Dense-only local Qwen3-Embedding-0.6B provider with last-token pooling & L2 norm."""

    def __init__(
        self,
        config: EmbeddingConfig,
        artifact_path: Path,
        *,
        max_batch_size: int = 8,
    ) -> None:
        validate_qwen3_config(config)

        if max_batch_size < 1:
            raise ModelError("Invalid provider batch size.")

        self._config = config
        self._max_batch_size = max_batch_size
        self._lock = Lock()

        self._artifact_fingerprint = validate_approved_qwen3_artifact(artifact_path)

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            dtype = resolve_torch_dtype(config, torch)

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(artifact_path),
                local_files_only=True,
                trust_remote_code=False,
                padding_side="left",
                use_fast=True,
            )
            self._tokenizer.padding_side = "left"

            self._model, loading_info = AutoModel.from_pretrained(
                str(artifact_path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=dtype,
                output_loading_info=True,
            )

            if (
                loading_info["missing_keys"]
                or loading_info["mismatched_keys"]
                or loading_info["error_msgs"]
            ):
                raise ModelError("Incomplete model weight loading.")

            if loading_info["unexpected_keys"]:
                raise ModelError("Unexpected model weights.")

            self._model.to(config.device)
            self._model.eval()

            if self._model.config.hidden_size != config.dimension:
                raise ModelError("Loaded model dimension mismatch.")

        except ModelError:
            raise
        except Exception:
            raise ModelError("Qwen3-Embedding-0.6B runtime initialization failed.") from None

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def artifact_fingerprint(self) -> str:
        return self._artifact_fingerprint

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    def _prepare_texts(
        self,
        texts: tuple[str, ...],
        *,
        purpose: Literal["document", "query"],
    ) -> list[str]:
        if purpose == "query":
            prefix = self._config.query_prefix
            return [f"{prefix}{t}" for t in texts]
        return list(texts)

    def embed_documents(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts, purpose="document")

    def embed_queries(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts, purpose="query")

    def _embed_chunk(
        self,
        prepared: list[str],
        *,
        split_depth: int = 0,
    ) -> list[tuple[float, ...]]:
        torch = self._torch
        encoded = self._tokenizer(
            prepared,
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=True,
        )
        lengths = [len(ids) for ids in encoded["input_ids"]]
        if any(length > self._config.max_tokens for length in lengths):
            raise ModelError("Embedding token limit exceeded.")

        batch = self._tokenizer.pad(
            encoded,
            padding=True,
            return_tensors="pt",
        )
        batch = {key: value.to(self._config.device) for key, value in batch.items()}

        try:
            with torch.inference_mode():
                output = self._model(**batch)
                pooled = last_token_pool(
                    output.last_hidden_state,
                    batch["attention_mask"],
                    torch,
                ).float()
                vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
                if not torch.isfinite(vectors).all().item():
                    raise ModelError("Non-finite embedding output.")
                rows = vectors.cpu().tolist()
                return [tuple(row) for row in rows]
        except RuntimeError as exc:
            is_oom = "out of memory" in str(exc).lower()
            if (
                is_oom
                and self._config.device == "cuda"
                and len(prepared) > 1
                and split_depth < _MAX_OOM_SPLIT_DEPTH
            ):
                torch.cuda.empty_cache()
                mid = len(prepared) // 2
                left = self._embed_chunk(prepared[:mid], split_depth=split_depth + 1)
                right = self._embed_chunk(prepared[mid:], split_depth=split_depth + 1)
                return left + right
            raise

    def _embed(
        self,
        texts: tuple[str, ...],
        *,
        purpose: Literal["document", "query"],
    ) -> tuple[tuple[float, ...], ...]:
        if not 1 <= len(texts) <= self._max_batch_size:
            raise ModelError("Invalid provider batch size.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Invalid embedding input.")

        prepared = self._prepare_texts(texts, purpose=purpose)
        with self._lock:
            try:
                return tuple(self._embed_chunk(prepared))
            except ModelError:
                raise
            except Exception:
                raise ModelError("Qwen3-Embedding-0.6B inference failed.") from None

    def count_tokens(
        self,
        texts: tuple[str, ...],
        *,
        purpose: Literal["document", "query"],
    ) -> tuple[int, ...]:
        if purpose not in ("document", "query"):
            raise ModelError("Invalid embedding purpose.")
        if not 1 <= len(texts) <= 1024:
            raise ModelError("Invalid token counting batch size.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Invalid token counting input.")

        prepared = self._prepare_texts(texts, purpose=purpose)
        with self._lock:
            try:
                encoded = self._tokenizer(
                    prepared,
                    add_special_tokens=True,
                    padding=False,
                    truncation=False,
                    return_attention_mask=False,
                    verbose=False,
                )
                lengths = tuple(len(ids) for ids in encoded["input_ids"])
                if len(lengths) != len(texts):
                    raise ModelError("Token count mismatch.")
                if any(length <= 0 for length in lengths):
                    raise ModelError("Invalid token count.")
                return lengths
            except ModelError:
                raise
            except Exception:
                raise ModelError("Token counting failed.") from None
