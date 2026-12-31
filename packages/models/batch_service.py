"""Cache-aware embedding execution with deterministic batch planning."""

import hashlib
from dataclasses import dataclass

from packages.domain.embeddings import EmbeddingBatch, EmbeddingConfig
from packages.models.batching import BatchPlanner
from packages.models.cache import (
    EmbeddingCache,
    EmbeddingCacheKey,
    Purpose,
    Vector,
)
from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway


@dataclass(frozen=True, slots=True)
class BatchExecutionStats:
    input_count: int
    unique_count: int
    duplicate_count: int
    cache_hits: int
    cache_misses: int
    generated_count: int
    batch_count: int
    padded_tokens: int


@dataclass(frozen=True, slots=True)
class BatchExecutionResult:
    batch: EmbeddingBatch
    artifact_fingerprint: str
    stats: BatchExecutionStats


class EmbeddingBatchService:
    def __init__(
        self,
        gateway: ModelGateway,
        planner: BatchPlanner,
        *,
        cache: EmbeddingCache | None = None,
        max_inputs: int = 1024,
    ):
        if type(max_inputs) is not int or max_inputs < 1:
            raise ModelError("Invalid service input limit.")

        self._gateway = gateway
        self._planner = planner
        self._cache = cache
        self._max_inputs = max_inputs

    @staticmethod
    def _validate_vector(
        config: EmbeddingConfig,
        key: EmbeddingCacheKey,
        vector: Vector,
    ) -> Vector:
        try:
            batch = EmbeddingBatch(
                config=config,
                purpose=key.purpose,
                input_hashes=(key.input_sha256,),
                vectors=(vector,),
            )

            return batch.vectors[0]

        except Exception:
            raise ModelError("Invalid cached embedding.") from None

    def embed(
        self,
        key: str,
        texts: tuple[str, ...],
        *,
        purpose: Purpose,
    ) -> BatchExecutionResult:
        if purpose not in ("document", "query"):
            raise ModelError("Invalid embedding purpose.")

        if not 1 <= len(texts) <= self._max_inputs:
            raise ModelError("Invalid service input count.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Invalid embedding input.")

        identity = self._gateway.describe(key)

        config, artifact_fingerprint, runtime_batch_size = identity

        try:
            keys = tuple(
                EmbeddingCacheKey(
                    config_fingerprint=config.fingerprint,
                    artifact_fingerprint=artifact_fingerprint,
                    purpose=purpose,
                    input_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
                for text in texts
            )
        except UnicodeError:
            raise ModelError("Invalid text encoding.") from None

        unique = {}

        for cache_key, text in zip(keys, texts, strict=True):
            previous = unique.setdefault(cache_key, text)

            if previous != text:
                raise ModelError("Input hash collision.")

        resolved = {}
        missing_keys = []
        missing_texts = []

        if self._cache is not None and hasattr(self._cache, "get_many"):
            prefetched = self._cache.get_many(tuple(unique.keys()))
        else:
            prefetched = None

        for cache_key, text in unique.items():
            if prefetched is not None:
                vector = prefetched.get(cache_key)
            elif self._cache is not None:
                vector = self._cache.get(cache_key)
            else:
                vector = None

            if vector is None:
                missing_keys.append(cache_key)
                missing_texts.append(text)

            else:
                resolved[cache_key] = self._validate_vector(
                    config,
                    cache_key,
                    vector,
                )

        cache_hits = len(resolved)

        token_counts = []

        for offset in range(0, len(missing_texts), 256):
            chunk = tuple(missing_texts[offset : offset + 256])

            token_counts.extend(
                self._gateway.count_tokens(
                    key,
                    chunk,
                    purpose=purpose,
                )
            )

        plan = self._planner.plan(
            tuple(token_counts),
            max_batch_size=runtime_batch_size,
            max_tokens=config.max_tokens,
        )

        generated = {}

        for planned in plan:
            if self._gateway.describe(key) != identity:
                raise ModelError("Provider identity changed.")

            batch_texts = tuple(missing_texts[index] for index in planned.indices)

            batch_keys = tuple(missing_keys[index] for index in planned.indices)

            result = self._gateway.embed(
                key,
                batch_texts,
                purpose=purpose,
            )

            expected_hashes = tuple(cache_key.input_sha256 for cache_key in batch_keys)

            if (
                result.config != config
                or result.purpose != purpose
                or result.input_hashes != expected_hashes
                or self._gateway.describe(key) != identity
            ):
                raise ModelError("Embedding provenance mismatch.")

            for cache_key, vector in zip(
                batch_keys,
                result.vectors,
                strict=True,
            ):
                generated[cache_key] = vector

        if len(generated) != len(missing_keys):
            raise ModelError("Embedding coverage mismatch.")

        resolved.update(generated)

        result = EmbeddingBatch(
            config=config,
            purpose=purpose,
            input_hashes=tuple(cache_key.input_sha256 for cache_key in keys),
            vectors=tuple(resolved[cache_key] for cache_key in keys),
        )

        if self._gateway.describe(key) != identity:
            raise ModelError("Provider identity changed.")

        if self._cache is not None and generated:
            if hasattr(self._cache, "put_many"):
                self._cache.put_many(tuple(generated.items()))
            else:
                for cache_key, vector in generated.items():
                    self._cache.put(cache_key, vector)

        return BatchExecutionResult(
            batch=result,
            artifact_fingerprint=artifact_fingerprint,
            stats=BatchExecutionStats(
                input_count=len(texts),
                unique_count=len(unique),
                duplicate_count=len(texts) - len(unique),
                cache_hits=cache_hits,
                cache_misses=len(missing_keys),
                generated_count=len(generated),
                batch_count=len(plan),
                padded_tokens=sum(batch.padded_tokens for batch in plan),
            ),
        )
