"""Run a local BGE-M3 embedding smoke test using synthetic data."""

import math
import time
from pathlib import Path

import torch

from packages.models.providers.bge_m3 import (
    BgeM3EmbeddingProvider,
    create_bge_config,
)

ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_PATH = (
    ROOT / "storage/models/bge-m3" / "5617a9f61b028005a4858fdac845db406aefb181" / "runtime"
)


def cosine_similarity(first, second):
    return math.fsum(a * b for a, b in zip(first, second, strict=True))


def main():
    config = create_bge_config()

    assert torch.cuda.is_available(), "CUDA unavailable."

    torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()

    provider = BgeM3EmbeddingProvider(config, ARTIFACT_PATH)

    torch.cuda.synchronize()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", config.model_id)
    print("Precision:", config.precision)
    print("Model load seconds:", round(time.perf_counter() - started, 3))
    print("Config fingerprint:", config.fingerprint)
    print("Artifact fingerprint:", provider.artifact_fingerprint)

    texts = (
        "Sera icerisindeki hava sicakligini olcen sensor.",
        "Seradaki ortam sicakligini algilayan olcum birimi.",
        "Topraktaki nem miktarini olcen sensor.",
        "Bir muzisyenin konser programi.",
    )

    started = time.perf_counter()

    vectors = provider.embed_documents(texts)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    assert len(vectors) == len(texts)

    print("\nVector validation:")

    for index, vector in enumerate(vectors):
        norm = math.hypot(*vector)

        assert len(vector) == config.dimension
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(norm, 1.0, abs_tol=1e-3)

        print(f"Vector {index}: dimension={len(vector)}, norm={norm:.6f}")

    print("\nCosine similarities:")

    similarities = [cosine_similarity(vectors[0], vector) for vector in vectors[1:]]

    for index, similarity in enumerate(similarities, start=1):
        print(f"Text 0 vs Text {index}: {similarity:.6f}")

    print(
        "Related vs unrelated ordering:",
        similarities[0] > similarities[2],
    )

    query_vector = provider.embed_queries((texts[0],))[0]

    query_similarity = cosine_similarity(vectors[0], query_vector)

    print("\nQuery/document consistency:", round(query_similarity, 6))

    assert math.isclose(query_similarity, 1.0, abs_tol=1e-3)

    print("\nInference seconds:", round(elapsed, 3))
    print("Texts per second:", round(len(texts) / elapsed, 2))

    print(
        "Peak allocated VRAM GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    )

    print(
        "Peak reserved VRAM GiB:",
        round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    )

    print("\nBGE-M3 SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
