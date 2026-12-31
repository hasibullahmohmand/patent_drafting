"""CLI and central model-agnostic factory for corporate corpus dense embeddings."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from packages.domain.embedding_storage import EmbeddingModelIdentity
from packages.domain.enums import SearchRepresentationType
from packages.models.artifacts import (
    BGE_MODEL_ID,
    BGE_REVISION,
    QWEN3_MODEL_ID,
    QWEN3_REVISION,
)
from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import (
    BatchBand,
    BatchPlanner,
    BatchPolicy,
    create_default_batch_policy,
)
from packages.models.gateway import ModelGateway
from packages.models.providers.bge_m3 import (
    BgeM3EmbeddingProvider,
    create_bge_config,
)
from packages.models.providers.qwen3_embedding import (
    Qwen3EmbeddingProvider,
    create_qwen3_config,
)
from packages.models.registry import ModelRegistry
from packages.rag.corpus_embedding import (
    CorpusEmbeddingProgress,
    CorpusEmbeddingService,
    CorpusSelection,
)
from patent_api.config import load_database_settings
from patent_api.repositories.embedding_cache import PostgresEmbeddingCache
from patent_api.repositories.embedding_unit_of_work import (
    PostgresEmbeddingUnitOfWorkFactory,
)
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)

DEFAULT_ARTIFACT_PATH = Path("storage/models/bge-m3") / BGE_REVISION / "runtime"
DEFAULT_QWEN3_ARTIFACT_PATH = (
    Path("storage/models/qwen3-embedding-0.6b") / QWEN3_REVISION / "runtime"
)

# One default for the CLI and the API, so they never use different embedding spaces.
DEFAULT_EMBEDDING_MODEL = QWEN3_MODEL_ID

_MODEL_ALIASES: dict[str, str] = {
    "bge-m3": BGE_MODEL_ID,
    "baai/bge-m3": BGE_MODEL_ID,
    "qwen3-embedding-0.6b": QWEN3_MODEL_ID,
    "qwen/qwen3-embedding-0.6b": QWEN3_MODEL_ID,
}


def resolve_embedding_model_id(name: str) -> str:
    """Resolve an explicit model alias or canonical HF ID; fail closed on unknown names."""
    key = name.strip().lower()
    if key not in _MODEL_ALIASES:
        raise ValueError(
            f"Unsupported embedding model '{name}'. "
            f"Supported: {sorted(_MODEL_ALIASES.keys())}."
        )
    return _MODEL_ALIASES[key]


def default_artifact_path_for(model_id: str) -> Path:
    canonical = resolve_embedding_model_id(model_id)
    if canonical == QWEN3_MODEL_ID:
        return Path(
            os.getenv("PATENT_QWEN3_ARTIFACT_PATH", str(DEFAULT_QWEN3_ARTIFACT_PATH))
        )
    return Path(os.getenv("PATENT_BGE_ARTIFACT_PATH", str(DEFAULT_ARTIFACT_PATH)))


def create_embedding_provider(
    *,
    model: str,
    device: str = "cuda",
    precision: str = "float16",
    max_tokens: int | None = None,
    artifact_path: Path | None = None,
    max_batch_size: int = 32,
) -> Any:
    """Create a validated local embedding provider by explicit model ID/alias."""
    canonical = resolve_embedding_model_id(model)
    resolved_path = artifact_path or default_artifact_path_for(canonical)
    if canonical == QWEN3_MODEL_ID:
        cfg = create_qwen3_config(
            device=device,
            precision=precision,
            max_tokens=max_tokens if max_tokens is not None else 1280,
        )
        return Qwen3EmbeddingProvider(cfg, resolved_path, max_batch_size=max_batch_size)
    cfg = create_bge_config(
        device=device,
        precision=precision,
        max_tokens=max_tokens if max_tokens is not None else 768,
    )
    return BgeM3EmbeddingProvider(cfg, resolved_path, max_batch_size=max_batch_size)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate persistent dense embeddings for corporate search representations.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("PATENT_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
        help="Embedding model: qwen3-embedding-0.6b | bge-m3 (default: %(default)s).",
    )
    parser.add_argument(
        "--source-import-id",
        type=int,
        default=1,
        help="Primary source_import_id (default: 1).",
    )
    parser.add_argument(
        "--representation-type",
        choices=("A", "B", "C", "all"),
        default="all",
        help="Representation type slice to embed (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "execute"),
        default="dry-run",
        help="dry-run (write-free) or execute (default: dry-run).",
    )
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--precision",
        choices=("float16", "float32", "bfloat16"),
        default="float16",
    )
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=None,
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_database_settings(args.env_file)

    source_uow_factory = PostgresSourceUnitOfWorkFactory(settings)
    embedding_uow_factory = PostgresEmbeddingUnitOfWorkFactory(settings)

    provider = create_embedding_provider(
        model=args.model,
        device=args.device,
        precision=args.precision,
        max_tokens=args.max_tokens,
        artifact_path=args.artifact_path,
        max_batch_size=args.max_batch_size,
    )
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )

    registry = ModelRegistry()
    model_key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=args.max_batch_size)
    cache = PostgresEmbeddingCache(embedding_uow_factory, identity)
    default_policy = create_default_batch_policy()
    if provider.config.max_tokens > default_policy.bands[-1].max_tokens:
        policy = BatchPolicy(
            bands=(
                *default_policy.bands,
                BatchBand(max_tokens=provider.config.max_tokens, batch_size=2),
            ),
            max_padded_tokens=max(
                default_policy.max_padded_tokens, provider.config.max_tokens * 2
            ),
        )
    else:
        policy = default_policy
    batch_service = EmbeddingBatchService(
        gateway,
        BatchPlanner(policy),
        cache=cache,
        max_inputs=max(1024, args.page_size),
    )

    service = CorpusEmbeddingService(
        source_uow_factory=source_uow_factory,
        embedding_uow_factory=embedding_uow_factory,
        gateway=gateway,
        batch_service=batch_service,
    )

    rep_types = (
        (
            SearchRepresentationType.DEFINITION_ONLY,
            SearchRepresentationType.NAME_DEFINITION,
            SearchRepresentationType.CONTEXTUAL,
        )
        if args.representation_type == "all"
        else (SearchRepresentationType(args.representation_type),)
    )

    reports = []
    for rep_type in rep_types:
        selection = CorpusSelection(
            source_import_id=args.source_import_id,
            representation_type=rep_type,
        )

        def _on_progress(
            progress: CorpusEmbeddingProgress,
            rep_label: str = rep_type.value,
        ) -> None:
            if not args.quiet:
                print(
                    f"[{rep_label}] page {progress.page_index}/{progress.total_pages} "
                    f"reps={progress.processed_representations}/{progress.total_representations} "
                    f"gen={progress.generated_vectors} bound={progress.created_bindings} "
                    f"elapsed={progress.elapsed_seconds:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        report = service.run(
            selection,
            model_key,
            dry_run=(args.mode == "dry-run"),
            page_size=args.page_size,
            progress_callback=_on_progress,
        )
        reports.append(report.to_dict())

    payload = {
        "mode": args.mode,
        "model_id": provider.config.model_id,
        "config_fingerprint": identity.config_fingerprint,
        "artifact_fingerprint": identity.artifact_fingerprint,
        "reports": reports,
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)

    if args.report_path is not None:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(serialized, encoding="utf-8")

    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
