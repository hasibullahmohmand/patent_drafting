"""Local dense BGE-M3 embedding provider."""

from pathlib import Path
from threading import Lock
from typing import Literal

from packages.domain.embeddings import EmbeddingConfig
from packages.models.artifacts import (
    BGE_MODEL_ID,
    BGE_REVISION,
    validate_approved_bge_artifact,
)
from packages.models.device import resolve_torch_dtype
from packages.models.errors import ModelError


def create_bge_config(
    *,
    device: str = "cuda",
    precision: str = "float16",
    max_tokens: int = 512,
) -> EmbeddingConfig:
    return EmbeddingConfig(
        model_id=BGE_MODEL_ID,
        revision=BGE_REVISION,
        provider_id="transformers",
        implementation_version="1",
        dimension=1024,
        pooling="cls",
        normalized=True,
        max_tokens=max_tokens,
        preprocessing_version="1",
        query_prefix="",
        document_prefix="",
        precision=precision,
        device=device,
    )


def validate_config(config: EmbeddingConfig) -> None:
    if (
        config.model_id != BGE_MODEL_ID
        or config.revision != BGE_REVISION
        or config.provider_id != "transformers"
        or config.implementation_version != "1"
        or config.preprocessing_version != "1"
        or config.dimension != 1024
        or config.pooling != "cls"
        or not config.normalized
        or not 2 <= config.max_tokens <= 8192
        or config.query_prefix
        or config.document_prefix
    ):
        raise ModelError("Unsupported BGE-M3 configuration.")


class BgeM3EmbeddingProvider:
    """Dense-only provider with explicit local runtime configuration."""

    def __init__(
        self,
        config: EmbeddingConfig,
        artifact_path: Path,
        *,
        max_batch_size: int = 8,
    ) -> None:
        validate_config(config)

        if max_batch_size < 1:
            raise ModelError("Invalid provider batch size.")

        self._config = config
        self._max_batch_size = max_batch_size
        self._lock = Lock()

        self._artifact_fingerprint = validate_approved_bge_artifact(artifact_path)

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            dtype = resolve_torch_dtype(config, torch)

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(artifact_path),
                local_files_only=True,
                trust_remote_code=False,
                use_fast=True,
            )

            self._tokenizer.padding_side = "right"

            self._model, loading_info = AutoModel.from_pretrained(
                str(artifact_path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=dtype,
                output_loading_info=True,
                add_pooling_layer=False,
            )

            if (
                loading_info["missing_keys"]
                or loading_info["mismatched_keys"]
                or loading_info["error_msgs"]
            ):
                raise ModelError("Incomplete model weight loading.")

            allowed_unused = {
                "pooler.dense.weight",
                "pooler.dense.bias",
                "embeddings.position_ids",
            }

            if set(loading_info["unexpected_keys"]) - allowed_unused:
                raise ModelError("Unexpected model weights.")

            self._model.to(config.device)
            self._model.eval()

            if self._model.config.hidden_size != config.dimension:
                raise ModelError("Loaded model dimension mismatch.")

        except Exception:
            raise ModelError("BGE-M3 runtime initialization failed.") from None

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def artifact_fingerprint(self) -> str:
        return self._artifact_fingerprint

    def embed_documents(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts)

    def embed_queries(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts)

    def _embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        if not 1 <= len(texts) <= self._max_batch_size:
            raise ModelError("Invalid provider batch size.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Invalid embedding input.")

        with self._lock:
            try:
                encoded = self._tokenizer(
                    list(texts),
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

                torch = self._torch

                with torch.inference_mode():
                    output = self._model(**batch)

                    vectors = output.last_hidden_state[:, 0, :].float()

                    vectors = torch.nn.functional.normalize(
                        vectors,
                        p=2,
                        dim=1,
                    )

                    if not torch.isfinite(vectors).all().item():
                        raise ModelError("Non-finite embedding output.")

                    rows = vectors.cpu().tolist()

                return tuple(tuple(row) for row in rows)

            except ModelError:
                raise

            except Exception:
                raise ModelError("BGE-M3 inference failed.") from None

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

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

        with self._lock:
            try:
                encoded = self._tokenizer(
                    list(texts),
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
