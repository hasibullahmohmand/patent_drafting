"""Exploratory benchmark for versioned BM25 retrieval."""

import json
import platform
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import BM25Config, SearchQuery
from packages.rag.bm25 import (
    BM25IndexBuilder,
    BM25IndexStore,
    LexicalRetrievalService,
)

BENCHMARK_VERSION = "1"

TOP_K = 20
WARMUP_RUNS = 3
MEASURED_RUNS = 30

DEFAULT_OUTPUT_DIR = Path(
    "storage/evaluation/bm25"
)

BENCHMARK_QUERIES = (
    (
        "Q01",
        "Sensör",
        "Motor içerisindeki sıcaklığı ölçerek "
        "kontrol ünitesine veri ileten unsur.",
        "Motor kontrol sistemi",
        ("Motor", "Kontrol ünitesi"),
    ),
    (
        "Q02",
        "Sensör",
        "Akışkan basıncını ölçerek ölçüm "
        "verisini kontrol ünitesine ileten unsur.",
        "Basınç ölçüm sistemi",
        ("Akışkan", "Kontrol ünitesi"),
    ),
    (
        "Q03",
        "Kontrol ünitesi",
        "Sensörlerden alınan verileri işleyerek "
        "sistemin çalışmasını kontrol eden unsur.",
        "Kontrol sistemi",
        ("Sensör", "İşlemci"),
    ),
    (
        "Q04",
        "Gövde",
        "Sistem bileşenlerini taşıyan ve dış "
        "etkilere karşı koruyan yapı.",
        "Mekanik sistem",
        ("Bağlayıcı", "Kapak"),
    ),
    (
        "Q05",
        "Eyleyici",
        "Elektrik enerjisini mekanik harekete "
        "dönüştüren unsur.",
        "Hareket kontrol sistemi",
        ("Motor", "Kontrol ünitesi"),
    ),
    (
        "Q06",
        "Bağlayıcı",
        "Mekanik parçaların birbirine "
        "sabitlenmesini sağlayan unsur.",
        "Mekanik bağlantı sistemi",
        ("Gövde", "Vida"),
    ),
    (
        "Q07",
        "Anten",
        "Elektromanyetik sinyallerin alınmasını "
        "ve iletilmesini sağlayan unsur.",
        "Haberleşme sistemi",
        ("Alıcı", "Verici"),
    ),
    (
        "Q08",
        "İşlemci",
        "Görüntü verilerini işleyerek "
        "nesnelerin tespit edilmesini sağlar.",
        "Görüntü işleme sistemi",
        ("Kamera", "Bellek"),
    ),
    (
        "Q09",
        "Soğutma sistemi",
        "Sistem içerisinde oluşan ısının "
        "uzaklaştırılmasını sağlayan yapı.",
        "Isıl yönetim sistemi",
        ("Akışkan", "Fan"),
    ),
    (
        "Q10",
        "Algılayıcı",
        "Isıl değişimleri tespit ederek "
        "ölçüm sinyali oluşturan unsur.",
        "Isıl ölçüm sistemi",
        ("Ölçüm birimi",),
    ),
    (
        "Q11",
        "CAN-BUS",
        "5G haberleşme modülü ile "
        "veri iletimi sağlayan sistem.",
        None,
        ("Haberleşme modülü",),
    ),
    (
        "Q12",
        "zzqxv987654321",
        "zzqxv123456789",
        None,
        (),
    ),
    (
        "Q13",
        "!!!",
        "???",
        None,
        (),
    ),
)


def calculate_latency_stats(
    values: list[float],
) -> dict:
    ordered = sorted(values)

    p95_index = (
        (95 * len(ordered) + 99) // 100
    ) - 1

    return {
        "runs": len(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "mean_ms": mean(values),
        "p50_ms": median(values),
        "p95_ms": ordered[p95_index],
    }


def calculate_jaccard(
    first: set[int],
    second: set[int],
) -> float | None:
    union = first | second

    if not union:
        return None

    return len(first & second) / len(union)


def benchmark_query(
    service: LexicalRetrievalService,
    query: SearchQuery,
    query_id: str,
) -> dict:

    expected = service.search(query)

    for _ in range(WARMUP_RUNS):
        assert service.search(query) == expected

    durations = []

    for _ in range(MEASURED_RUNS):
        start = perf_counter()

        result = service.search(query)

        elapsed = (
            perf_counter() - start
        ) * 1000

        durations.append(elapsed)

        if result != expected:
            raise AssertionError(
                f"Non-deterministic result: {query_id}"
            )

    if query_id in {"Q12", "Q13"}:
        assert not expected.has_hits

    return {
        "query_id": query_id,
        "query": query.model_dump(mode="json"),
        "representation_type": (
            query.representation_type.value
        ),
        "query_tokens": list(expected.query_tokens),
        "hit_count": expected.hit_count,
        "latency": calculate_latency_stats(durations),
        "deterministic": True,
        "hits": [
            hit.model_dump(mode="json")
            for hit in expected.hits
        ],
    }


def compare_representations(
    query_results: list[dict],
) -> list[dict]:

    grouped = {}

    for result in query_results:
        grouped.setdefault(
            result["query_id"],
            {},
        )[result["representation_type"]] = result

    comparisons = []

    for query_id, results in sorted(grouped.items()):
        for first, second in combinations(
            ("A", "B", "C"),
            2,
        ):
            first_hits = results[first]["hits"]
            second_hits = results[second]["hits"]

            first_ids = {
                hit["definition_id"]
                for hit in first_hits
            }

            second_ids = {
                hit["definition_id"]
                for hit in second_hits
            }

            first_top = (
                first_hits[0]["definition_id"]
                if first_hits
                else None
            )

            second_top = (
                second_hits[0]["definition_id"]
                if second_hits
                else None
            )

            comparisons.append({
                "query_id": query_id,
                "first": first,
                "second": second,
                "first_hit_count": len(first_ids),
                "second_hit_count": len(second_ids),
                "common_count": len(
                    first_ids & second_ids
                ),
                "jaccard": calculate_jaccard(
                    first_ids,
                    second_ids,
                ),
                "top1_agreement": (
                    first_top == second_top
                    if first_top is not None
                    and second_top is not None
                    else None
                ),
                "only_first": sorted(
                    first_ids - second_ids
                ),
                "only_second": sorted(
                    second_ids - first_ids
                ),
            })

    return comparisons


def run_benchmark(
    factory,
    source_import_id: int,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:

    builder = BM25IndexBuilder()
    store = BM25IndexStore()

    summaries = []
    query_results = []

    for kind in SearchRepresentationType:
        print(f"\nBuilding index {kind.value}")

        start = perf_counter()

        with factory.snapshot() as uow:
            index = builder.build(
                uow.corporate_repository,
                source_import_id,
                kind,
                config=BM25Config(),
            )

        build_seconds = perf_counter() - start

        start = perf_counter()
        path = store.save(index)
        save_seconds = perf_counter() - start

        start = perf_counter()

        service = LexicalRetrievalService.from_store(
            factory,
            store,
            index.manifest,
        )

        load_seconds = perf_counter() - start

        storage_bytes = sum(
            file.stat().st_size
            for file in path.rglob("*")
            if file.is_file()
        )

        current_results = []

        for (
            query_id,
            element_name,
            description,
            title,
            terms,
        ) in BENCHMARK_QUERIES:

            query = SearchQuery(
                element_name=element_name,
                technical_description=description,
                patent_title=title,
                context_terms=terms,
                representation_type=kind,
                top_k=TOP_K,
            )

            result = benchmark_query(
                service,
                query,
                query_id,
            )

            current_results.append(result)

            print(
                query_id,
                f"hits={result['hit_count']}",
                f"mean={result['latency']['mean_ms']:.3f} ms",
            )

        query_results.extend(current_results)

        summary = {
            "representation_type": kind.value,
            "manifest": index.manifest.model_dump(
                mode="json"
            ),
            "document_count": len(index.documents),
            "vocabulary_size": len(
                index.engine.vocab_dict
            ),
            "build_seconds": build_seconds,
            "save_seconds": save_seconds,
            "validated_load_seconds": load_seconds,
            "storage_bytes": storage_bytes,
            "mean_query_latency_ms": mean(
                result["latency"]["mean_ms"]
                for result in current_results
            ),
            "mean_hit_count": mean(
                result["hit_count"]
                for result in current_results
            ),
            "all_deterministic": all(
                result["deterministic"]
                for result in current_results
            ),
        }

        summaries.append(summary)

    comparisons = compare_representations(
        query_results
    )

    report = {
        "benchmark_version": BENCHMARK_VERSION,
        "source_import_id": source_import_id,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "top_k": TOP_K,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "indexes": summaries,
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, payload in (
        ("summary.json", report),
        ("query_results.json", query_results),
        ("comparisons.json", comparisons),
    ):
        (output_dir / filename).write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    return report
