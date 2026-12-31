"""Contract for an optional cross-encoder that reads query and candidate together."""

from typing import Protocol

RERANK_DEPTH = 20


class CrossEncoder(Protocol):
    @property
    def name(self) -> str: ...

    def scores(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]: ...
