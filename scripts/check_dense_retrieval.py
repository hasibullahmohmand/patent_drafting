"""Read-only acceptance check of local dense + hybrid retrieval on the real corpus and GPU.

    uv run --all-packages --group embedding python scripts/check_dense_retrieval.py
    uv run --all-packages --group embedding python scripts/check_dense_retrieval.py --model bge-m3

Checks, for representations A, B and C: the approved model runtime loads, every corpus record
has a vector in this model's space, hybrid search answers, and a repeated search is identical.
Nothing is written. Quality is NOT judged here; that needs expert relevance labels.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Synthetic wording; no corporate or invention text.
QUERIES = (
    ("Sensör", "Akış hattındaki basıncı ölçen algılayıcı"),
    ("Valf", "Akışkan debisini kumandaya göre sınırlayan eleman"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="qwen3-embedding-0.6b (default) or bge-m3")
    args = parser.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from patent_api.config import load_database_settings
    from patent_api.embedding_cli import DEFAULT_EMBEDDING_MODEL, resolve_embedding_model_id
    from patent_api.services.corporate_retrieval import CorporateRetrievalRuntime

    from packages.domain.enums import SearchRepresentationType
    from packages.domain.retrieval import SearchQuery
    from packages.rag.suitability import SuitabilityRerankingService, TargetElementContext

    settings = load_database_settings(ROOT / ".env")
    wanted = resolve_embedding_model_id(
        args.model or os.getenv("PATENT_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    )
    os.environ["PATENT_EMBEDDING_MODEL"] = wanted
    os.environ.pop("PATENT_RETRIEVAL_MODE", None)

    failures = 0
    runtime_owner = CorporateRetrievalRuntime(settings, suitability=SuitabilityRerankingService())
    for representation in SearchRepresentationType:
        try:
            started = time.perf_counter()
            runtime = runtime_owner.get(representation)
            meta = runtime[2]
            if meta["embedding_model_name"] != wanted or runtime[1] is None:
                raise RuntimeError(f"dense search is not active (method={meta['method']})")
            for name, text in QUERIES:
                query = SearchQuery(
                    element_name=name,
                    technical_description=text,
                    representation_type=representation,
                    top_k=5,
                )
                target = TargetElementContext(
                    element_name=name, category="general_component", technical_function=text
                )
                runs = [
                    runtime_owner.search(
                        query=query,
                        target=target,
                        aliases=(),
                        runtime=runtime,
                        promotions=[],
                        top_k=5,
                    )
                    for _ in range(2)
                ]
                ids = [[a.candidate.definition_id for a in r.assessments] for r in runs]
                if not ids[0] or ids[0] != ids[1]:
                    raise RuntimeError(f"query '{name}' is empty or not repeatable")
                if not any(h.dense_rank is not None for h in runtime[1].search(query).hits):
                    raise RuntimeError(f"query '{name}' returned no dense score")
            print(
                f"PASS {representation.value}: {meta['method']}, "
                f"{meta['document_count']} records, {time.perf_counter() - started:.1f}s"
            )
        except Exception as exc:  # report every representation, then fail
            failures += 1
            print(f"FAIL {representation.value}: {type(exc).__name__}: {exc}")
    print("RESULT:", "FAIL" if failures else "PASS", wanted)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
