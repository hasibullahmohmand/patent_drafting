"""Benchmark local BGE-M3 inference using synthetic inputs."""

import gc
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from packages.models.errors import ModelError
from packages.models.providers.bge_m3 import (
    BgeM3EmbeddingProvider,
    create_bge_config,
)

ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_PATH = (
    ROOT / "storage/models/bge-m3" / "5617a9f61b028005a4858fdac845db406aefb181" / "runtime"
)

OUTPUT_DIR = ROOT / "storage/models/benchmarks"

BATCH_SIZES = (1, 4, 8, 16, 32)
TOKEN_LENGTHS = (32, 128, 256, 512)

WARMUP_RUNS = 2
MEASURED_RUNS = 5

BASE_TEXTS = (
    "Sera ortaminda hava sicakligini olcen sensor.",
    "Toprak nemini algilayan elektronik olcum birimi.",
    "Sulama sistemindeki su akisinin kontrol edilmesi.",
    "Bitki yetistirme alanindaki ortam kosullarinin izlenmesi.",
)


def token_count(tokenizer, text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )["input_ids"]
    )


def make_text(tokenizer, base, target_tokens):
    low = 1
    high = target_tokens
    best = ""

    while low <= high:
        middle = (low + high) // 2
        candidate = " ".join([base] * middle)

        if token_count(tokenizer, candidate) <= target_tokens:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1

    if not best:
        raise RuntimeError("Unable to construct benchmark input.")

    return best


def benchmark_case(provider, batch_size, target_tokens):
    tokenizer = provider._tokenizer

    texts = tuple(
        make_text(
            tokenizer,
            BASE_TEXTS[index % len(BASE_TEXTS)],
            target_tokens,
        )
        for index in range(batch_size)
    )

    lengths = [token_count(tokenizer, text) for text in texts]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    for _ in range(WARMUP_RUNS):
        provider.embed_documents(texts)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    durations = []

    for _ in range(MEASURED_RUNS):
        torch.cuda.synchronize()

        started = time.perf_counter()

        vectors = provider.embed_documents(texts)

        torch.cuda.synchronize()

        durations.append(time.perf_counter() - started)

        assert len(vectors) == batch_size
        assert all(len(vector) == 1024 for vector in vectors)

    median_seconds = statistics.median(durations)

    return {
        "status": "success",
        "batch_size": batch_size,
        "target_tokens": target_tokens,
        "actual_max_tokens": max(lengths),
        "actual_mean_tokens": statistics.mean(lengths),
        "median_seconds": median_seconds,
        "mean_seconds": statistics.mean(durations),
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "texts_per_second": batch_size / median_seconds,
        "tokens_per_second": sum(lengths) / median_seconds,
        "peak_allocated_gib": (torch.cuda.max_memory_allocated() / 1024**3),
        "peak_reserved_gib": (torch.cuda.max_memory_reserved() / 1024**3),
        "durations_seconds": durations,
    }


def main():
    assert torch.cuda.is_available(), "CUDA unavailable."

    config = create_bge_config(max_tokens=512)

    started = time.perf_counter()

    provider = BgeM3EmbeddingProvider(
        config,
        ARTIFACT_PATH,
        max_batch_size=max(BATCH_SIZES),
    )

    torch.cuda.synchronize()

    load_seconds = time.perf_counter() - started

    results = []

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", config.model_id)
    print("Precision:", config.precision)
    print("Load seconds:", round(load_seconds, 3))

    for target_tokens in TOKEN_LENGTHS:
        for batch_size in BATCH_SIZES:
            try:
                result = benchmark_case(
                    provider,
                    batch_size,
                    target_tokens,
                )

                print(
                    f"Batch={batch_size:2d} "
                    f"Tokens={target_tokens:3d} "
                    f"Speed={result['texts_per_second']:8.2f}/s "
                    f"VRAM={result['peak_reserved_gib']:.3f} GiB",
                    flush=True,
                )

            except (ModelError, torch.cuda.OutOfMemoryError) as error:
                result = {
                    "status": "failed",
                    "batch_size": batch_size,
                    "target_tokens": target_tokens,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }

                print(
                    f"Batch={batch_size} Tokens={target_tokens} FAILED",
                    flush=True,
                )

            results.append(result)

            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "config": config.model_dump(mode="json"),
        "config_fingerprint": config.fingerprint,
        "artifact_fingerprint": provider.artifact_fingerprint,
        "model_load_seconds": load_seconds,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "results": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = OUTPUT_DIR / f"bge_m3_{timestamp}.json"

    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    successful = [result for result in results if result["status"] == "success"]

    print("\nSuccessful cases:", len(successful))
    print("Failed cases:", len(results) - len(successful))

    for target_tokens in TOKEN_LENGTHS:
        candidates = [result for result in successful if result["target_tokens"] == target_tokens]

        if candidates:
            best = max(
                candidates,
                key=lambda result: result["texts_per_second"],
            )

            print(
                f"Best for {target_tokens} tokens: "
                f"batch={best['batch_size']}, "
                f"speed={best['texts_per_second']:.2f}/s"
            )

    print("Report:", output_path)

    if len(successful) != len(results):
        print("BENCHMARK COMPLETED WITH FAILED CASES")
    else:
        print("ALL BENCHMARK CASES PASSED")


if __name__ == "__main__":
    main()
