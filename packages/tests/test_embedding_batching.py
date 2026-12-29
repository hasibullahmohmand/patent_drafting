"""Unit tests for deterministic embedding batch planning."""

import pytest

from packages.models.batching import (
    BatchBand,
    BatchPlanner,
    BatchPolicy,
    create_default_batch_policy,
)
from packages.models.errors import ModelError


@pytest.fixture
def planner():
    return BatchPlanner(create_default_batch_policy())


def test_empty_plan(planner):
    assert (
        planner.plan(
            (),
            max_batch_size=32,
            max_tokens=768,
        )
        == ()
    )


def test_all_inputs_preserved(planner):
    counts = (45, 680, 25, 210, 60, 420, 110, 30)

    batches = planner.plan(
        counts,
        max_batch_size=32,
        max_tokens=768,
    )

    indices = [index for batch in batches for index in batch.indices]

    assert sorted(indices) == list(range(len(counts)))

    for batch in batches:
        assert batch.token_counts == tuple(counts[index] for index in batch.indices)


def test_deterministic_plan(planner):
    counts = (128, 32, 512, 64, 768, 256) * 20

    first = planner.plan(
        counts,
        max_batch_size=32,
        max_tokens=768,
    )

    second = planner.plan(
        counts,
        max_batch_size=32,
        max_tokens=768,
    )

    assert first == second


@pytest.mark.parametrize(
    "tokens,expected_size",
    [
        (32, 32),
        (64, 32),
        (128, 32),
        (256, 16),
        (512, 8),
        (768, 4),
    ],
)
def test_band_batch_sizes(planner, tokens, expected_size):
    batches = planner.plan(
        (tokens,) * 64,
        max_batch_size=32,
        max_tokens=768,
    )

    assert all(batch.size == expected_size for batch in batches)


def test_runtime_batch_limit(planner):
    batches = planner.plan(
        (32,) * 100,
        max_batch_size=8,
        max_tokens=768,
    )

    assert all(batch.size <= 8 for batch in batches)


def test_padded_token_budget(planner):
    batches = planner.plan(
        (32, 64, 128, 256, 512, 768) * 30,
        max_batch_size=32,
        max_tokens=768,
    )

    assert all(batch.padded_tokens <= 4096 for batch in batches)


def test_custom_token_budget():
    policy = BatchPolicy(
        bands=(BatchBand(512, 32),),
        max_padded_tokens=1024,
    )

    batches = BatchPlanner(policy).plan(
        (512,) * 10,
        max_batch_size=32,
        max_tokens=512,
    )

    assert len(batches) == 5
    assert all(batch.size == 2 for batch in batches)


def test_runtime_token_limit(planner):
    with pytest.raises(ModelError):
        planner.plan(
            (513,),
            max_batch_size=32,
            max_tokens=512,
        )


@pytest.mark.parametrize(
    "count",
    [0, -1, 769, True, 1.5],
)
def test_invalid_token_count(planner, count):
    with pytest.raises(ModelError):
        planner.plan(
            (count,),
            max_batch_size=32,
            max_tokens=768,
        )


@pytest.mark.parametrize(
    "max_tokens,batch_size",
    [(0, 8), (768, 0), (-1, 8), (768, -1)],
)
def test_invalid_runtime_limits(
    planner,
    max_tokens,
    batch_size,
):
    with pytest.raises(ModelError):
        planner.plan(
            (32,),
            max_batch_size=batch_size,
            max_tokens=max_tokens,
        )


@pytest.mark.parametrize(
    "max_tokens,batch_size",
    [(0, 8), (32, 0), (-1, 8), (32, -1)],
)
def test_invalid_band(max_tokens, batch_size):
    with pytest.raises(ModelError):
        BatchBand(max_tokens, batch_size)


def test_empty_policy():
    with pytest.raises(ModelError):
        BatchPolicy(bands=())


def test_unsorted_policy():
    with pytest.raises(ModelError):
        BatchPolicy(
            bands=(
                BatchBand(128, 8),
                BatchBand(64, 8),
            )
        )


def test_duplicate_policy_boundary():
    with pytest.raises(ModelError):
        BatchPolicy(
            bands=(
                BatchBand(128, 8),
                BatchBand(128, 4),
            )
        )


def test_impossible_token_budget():
    with pytest.raises(ModelError):
        BatchPolicy(
            bands=(BatchBand(768, 4),),
            max_padded_tokens=512,
        )


def test_partial_final_batch(planner):
    batches = planner.plan(
        (32,) * 35,
        max_batch_size=32,
        max_tokens=768,
    )

    assert tuple(batch.size for batch in batches) == (32, 3)
