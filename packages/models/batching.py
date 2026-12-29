"""Deterministic token-aware embedding batch planning."""

from dataclasses import dataclass

from packages.models.errors import ModelError


@dataclass(frozen=True, slots=True)
class BatchBand:
    max_tokens: int
    batch_size: int

    def __post_init__(self):
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ModelError("Invalid batch token boundary.")

        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ModelError("Invalid batch size.")


@dataclass(frozen=True, slots=True)
class BatchPolicy:
    bands: tuple[BatchBand, ...]
    max_padded_tokens: int = 4096

    def __post_init__(self):
        if not self.bands:
            raise ModelError("Batch policy requires at least one band.")

        if type(self.max_padded_tokens) is not int or self.max_padded_tokens < 1:
            raise ModelError("Invalid padded token budget.")

        previous = 0

        for band in self.bands:
            if band.max_tokens <= previous:
                raise ModelError("Batch boundaries must be increasing.")

            previous = band.max_tokens

        if previous > self.max_padded_tokens:
            raise ModelError("Token budget cannot fit a single input.")

    def band_index(self, token_count: int) -> int:
        if type(token_count) is not int or token_count < 1:
            raise ModelError("Invalid token count.")

        for index, band in enumerate(self.bands):
            if token_count <= band.max_tokens:
                return index

        raise ModelError("Input exceeds batch policy token limit.")


@dataclass(frozen=True, slots=True)
class PlannedBatch:
    indices: tuple[int, ...]
    token_counts: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.indices)

    @property
    def padded_tokens(self) -> int:
        return self.size * max(self.token_counts)


def create_default_batch_policy() -> BatchPolicy:
    return BatchPolicy(
        bands=(
            BatchBand(32, 32),
            BatchBand(64, 32),
            BatchBand(128, 32),
            BatchBand(256, 16),
            BatchBand(512, 8),
            BatchBand(768, 4),
        ),
        max_padded_tokens=4096,
    )


class BatchPlanner:
    def __init__(self, policy: BatchPolicy):
        self._policy = policy

    def plan(
        self,
        token_counts: tuple[int, ...],
        *,
        max_batch_size: int,
        max_tokens: int,
    ) -> tuple[PlannedBatch, ...]:
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ModelError("Invalid runtime batch limit.")

        if type(max_tokens) is not int or max_tokens < 1:
            raise ModelError("Invalid runtime token limit.")

        groups = [[] for _ in self._policy.bands]

        for index, count in enumerate(token_counts):
            band_index = self._policy.band_index(count)

            if count > max_tokens:
                raise ModelError("Input exceeds runtime token limit.")

            groups[band_index].append((index, count))

        batches = []

        for band, group in zip(
            self._policy.bands,
            groups,
            strict=True,
        ):
            if not group:
                continue

            group.sort(key=lambda item: (item[1], item[0]))

            batch_limit = min(
                band.batch_size,
                max_batch_size,
            )

            current = []

            for item in group:
                proposed_size = len(current) + 1
                proposed_tokens = proposed_size * item[1]

                if current and (
                    proposed_size > batch_limit or proposed_tokens > self._policy.max_padded_tokens
                ):
                    batches.append(self._make_batch(current))
                    current = []

                current.append(item)

            if current:
                batches.append(self._make_batch(current))

        return tuple(batches)

    @staticmethod
    def _make_batch(items) -> PlannedBatch:
        return PlannedBatch(
            indices=tuple(index for index, _ in items),
            token_counts=tuple(count for _, count in items),
        )
