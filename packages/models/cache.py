"""Embedding cache identities and bounded in-memory storage."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Literal, Protocol

from packages.models.errors import ModelError

Vector = tuple[float, ...]
Purpose = Literal["document", "query"]


@dataclass(frozen=True, slots=True)
class EmbeddingCacheKey:
    config_fingerprint: str
    artifact_fingerprint: str
    purpose: Purpose
    input_sha256: str

    def __post_init__(self):
        for digest in (
            self.config_fingerprint,
            self.artifact_fingerprint,
            self.input_sha256,
        ):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ModelError("Invalid cache fingerprint.")

        if self.purpose not in ("document", "query"):
            raise ModelError("Invalid cache purpose.")


class EmbeddingCache(Protocol):
    def get(self, key: EmbeddingCacheKey) -> Vector | None: ...

    def put(self, key: EmbeddingCacheKey, vector: Vector) -> None: ...


class BatchEmbeddingCache(EmbeddingCache, Protocol):
    def get_many(
        self,
        keys: tuple[EmbeddingCacheKey, ...],
    ) -> dict[EmbeddingCacheKey, Vector]: ...

    def put_many(
        self,
        entries: tuple[tuple[EmbeddingCacheKey, Vector], ...],
    ) -> None: ...


class InMemoryEmbeddingCache:
    """Process-local bounded LRU cache."""

    def __init__(self, *, max_entries: int = 1024):
        if type(max_entries) is not int or max_entries < 1:
            raise ModelError("Invalid cache capacity.")

        self._max_entries = max_entries
        self._entries: OrderedDict[EmbeddingCacheKey, Vector] = OrderedDict()
        self._lock = RLock()

    def get(self, key: EmbeddingCacheKey) -> Vector | None:
        with self._lock:
            vector = self._entries.get(key)

            if vector is not None:
                self._entries.move_to_end(key)

            return vector

    def put(self, key: EmbeddingCacheKey, vector: Vector) -> None:
        with self._lock:
            self._entries[key] = tuple(vector)
            self._entries.move_to_end(key)

            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
