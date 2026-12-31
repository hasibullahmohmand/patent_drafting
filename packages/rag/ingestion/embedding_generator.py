"""Unified resumable embedding pipeline for definition-level and patent-level pgvector tables.

Usage:
    # Definition-level (default):
    python -m packages.rag.ingestion.embedding_generator --export-texts data/processed/texts_all_5reps.jsonl.gz
    python -m packages.rag.ingestion.embedding_generator --import-embeddings "data/processed/<bundle>.zip"

    # Patent-level (ARIES Phase 1):
    python -m packages.rag.ingestion.embedding_generator --scope patent --export-texts data/processed/patent_texts_2reps.jsonl.gz --runtime-zip data/processed/patent_embed_runtime.zip
    python -m packages.rag.ingestion.embedding_generator --scope patent --generate-bundle data/processed/patent_texts_2reps.jsonl.gz --output-bundle data/processed/<model>_patent_embeddings.zip --model patentsberta-fp16
    python -m packages.rag.ingestion.embedding_generator --import-embeddings "data/processed/<bundle>.zip"
    python -m packages.rag.ingestion.embedding_generator --verify
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import struct
import time
from typing import Any, Sequence

from packages.models.embeddings.base import (
    BaseEmbedder,
    EmbeddingModelSpec,
    OllamaEmbedder,
    validate_vectors,
)
from packages.models.embeddings.factory import (
    DEFAULT_COMPARISON_MODEL_KEYS,
    DEFAULT_PATENT_MODEL_KEYS,
    create_embedder,
    get_model_spec,
)
from packages.rag.database.connection import get_connection, load_env
from packages.rag.database.repositories import (
    count_element_definitions,
    count_existing_embeddings,
    fetch_definitions_for_embedding,
    fetch_embedding_coverage,
    fetch_existing_patent_embeddings_meta,
    fetch_patent_embedding_coverage,
    fetch_patents_by_file_names,
    fetch_patents_for_embedding,
    fetch_table_counts,
    upsert_definition_embeddings,
    upsert_embedding_model,
    upsert_embedding_representation,
    upsert_patent_embeddings,
)
from packages.rag.ingestion.embedding_bundle import (
    encode_exported_texts_to_bundle,
    load_embedding_bundle,
    package_colab_runtime,
)
from packages.rag.ingestion.text_builder import (
    DEFAULT_ACTIVE_REPRESENTATIONS,
    DEFAULT_PATENT_REPRESENTATIONS,
    RepresentationSpec,
    compute_patent_source_hash,
    dedupe_elements_preserve_order,
    get_representation_spec,
    list_representation_specs,
    normalize_surface_text,
    render_patent_representation,
    render_representation,
)

DEFAULT_MIGRATION_PATH = Path("deploy/postgres/migrations/001_add_patent_embeddings.sql")


@dataclass(frozen=True)
class RepresentationRunSummary:
    """Outcome metrics for one text representation within an embedding run."""

    representation_name: str
    representation_version: int
    representation_id: int
    total_definitions: int
    skipped_existing: int
    embedded_count: int
    elapsed_seconds: float
    sample_embedded_text: str | None


@dataclass(frozen=True)
class EmbeddingRunSummary:
    """Outcome metrics for a complete embedding generation run."""

    model_key: str
    model_name: str
    model_id: int
    dimensions: int
    runtime: str
    quantization: str
    dry_run: bool
    representations: list[RepresentationRunSummary]
    db_counts: dict[str, int] | None
    total_elapsed_seconds: float


@dataclass(frozen=True)
class ExportSummary:
    """Outcome metrics for exporting rendered texts for offline GPU embedding."""

    output_path: str
    representations: list[str]
    exported_rows: int
    elapsed_seconds: float
    scope: str = "definition"
    runtime_zip_path: str | None = None
    missing_title_warnings: int = 0


@dataclass(frozen=True)
class ImportSummary:
    """Outcome metrics for importing precomputed embeddings into PostgreSQL."""

    input_path: str
    model_key: str
    model_id: int
    dimensions: int
    imported_rows: int
    representation_counts: dict[str, int]
    db_counts: dict[str, int]
    elapsed_seconds: float
    scope: str = "definition"
    skipped_unchanged: int = 0
    updated_rows: int = 0
    id_remapped_warnings: int = 0


def sync_registries(
    cur: Any,
    *,
    model_specs: Sequence[EmbeddingModelSpec],
    representation_specs: Sequence[RepresentationSpec],
) -> tuple[dict[str, int], dict[str, int]]:
    """Idempotently register model and representation specs in PostgreSQL."""
    model_ids: dict[str, int] = {}
    for spec in model_specs:
        model_ids[spec.key] = upsert_embedding_model(cur, spec)

    rep_ids: dict[str, int] = {}
    for rep in representation_specs:
        rep_ids[rep.name] = upsert_embedding_representation(cur, rep)

    return model_ids, rep_ids


def _lookup_existing_ids_readonly(
    cur: Any,
    *,
    model_spec: EmbeddingModelSpec,
    rep_specs: Sequence[RepresentationSpec],
) -> tuple[int | None, dict[str, int]]:
    """Read-only lookup of already-registered model and representation IDs for dry-run."""
    cur.execute(
        """
        SELECT id
        FROM embedding_models
        WHERE name = %s
          AND version = %s
          AND quantization = %s
          AND dimensions = %s
          AND runtime = %s;
        """,
        (
            model_spec.name,
            model_spec.version,
            model_spec.quantization,
            model_spec.dimensions,
            model_spec.runtime,
        ),
    )
    model_row = cur.fetchone()
    model_id = int(model_row[0]) if model_row is not None else None

    rep_ids: dict[str, int] = {}
    for rep in rep_specs:
        cur.execute(
            """
            SELECT id
            FROM embedding_representations
            WHERE name = %s AND version = %s;
            """,
            (rep.name, rep.version),
        )
        rep_row = cur.fetchone()
        if rep_row is not None:
            rep_ids[rep.name] = int(rep_row[0])

    return model_id, rep_ids


def _resolve_target_specs(
    model_key: str,
    representation_names: Sequence[str],
    *,
    sync_catalog: bool,
    scope: str = "definition",
) -> tuple[
    EmbeddingModelSpec,
    list[RepresentationSpec],
    list[EmbeddingModelSpec],
    list[RepresentationSpec],
]:
    model_spec = get_model_spec(model_key)
    deduped_rep_names = list(dict.fromkeys(representation_names))
    if not deduped_rep_names:
        raise ValueError("At least one representation name must be provided.")
    rep_specs = [get_representation_spec(name, scope=scope) for name in deduped_rep_names]

    if sync_catalog:
        models_to_sync: list[EmbeddingModelSpec] = [
            get_model_spec(k) for k in DEFAULT_COMPARISON_MODEL_KEYS
        ]
        if model_spec.key not in {m.key for m in models_to_sync}:
            models_to_sync.append(model_spec)
        reps_to_sync = list_representation_specs(scope="definition")
        if scope == "patent":
            reps_to_sync.extend(list_representation_specs(scope="patent"))
    else:
        models_to_sync = [model_spec]
        reps_to_sync = rep_specs

    return model_spec, rep_specs, models_to_sync, reps_to_sync


def _run_patent_embedding_generation(
    *,
    model_spec: EmbeddingModelSpec,
    rep_specs: Sequence[RepresentationSpec],
    models_to_sync: Sequence[EmbeddingModelSpec],
    reps_to_sync: Sequence[RepresentationSpec],
    effective_batch_size: int,
    limit: int | None,
    overwrite: bool,
    dry_run: bool,
    dsn: str | None,
    env_file: Path | str | None,
    ollama_base_url: str | None,
    device: str | None,
    embedder: BaseEmbedder | None,
    show_progress: bool,
    started: float,
) -> EmbeddingRunSummary:
    rep_summaries: list[RepresentationRunSummary] = []
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        if dry_run:
            with conn.transaction():
                with conn.cursor() as cur:
                    patents = fetch_patents_for_embedding(cur, limit=limit)
                    existing_model_id, existing_rep_ids = _lookup_existing_ids_readonly(
                        cur, model_spec=model_spec, rep_specs=rep_specs
                    )
                    for rep_spec in rep_specs:
                        rep_started = time.perf_counter()
                        rep_id = existing_rep_ids.get(rep_spec.name)
                        existing_meta = (
                            fetch_existing_patent_embeddings_meta(
                                cur, model_id=existing_model_id, representation_id=rep_id
                            )
                            if (not overwrite and existing_model_id is not None and rep_id is not None)
                            else {}
                        )
                        pending_texts: list[str] = []
                        skipped = 0
                        for rec in patents:
                            text = render_patent_representation(rec, rep_spec)
                            sh = compute_patent_source_hash(
                                rec,
                                representation_name=rep_spec.name,
                                representation_version=rep_spec.version,
                                embedded_text=text,
                            )
                            if not overwrite and existing_meta.get(rec.patent_id) == (sh, text):
                                skipped += 1
                            else:
                                pending_texts.append(text)
                        rep_summaries.append(
                            RepresentationRunSummary(
                                representation_name=rep_spec.name,
                                representation_version=rep_spec.version,
                                representation_id=rep_id or 0,
                                total_definitions=len(patents),
                                skipped_existing=skipped,
                                embedded_count=len(pending_texts),
                                elapsed_seconds=round(time.perf_counter() - rep_started, 3),
                                sample_embedded_text=pending_texts[0] if pending_texts else None,
                            )
                        )
            return EmbeddingRunSummary(
                model_key=model_spec.key,
                model_name=model_spec.name,
                model_id=existing_model_id or 0,
                dimensions=model_spec.dimensions,
                runtime=model_spec.runtime,
                quantization=model_spec.quantization,
                dry_run=True,
                representations=rep_summaries,
                db_counts=None,
                total_elapsed_seconds=round(time.perf_counter() - started, 3),
            )

        active_embedder = embedder or create_embedder(
            model_spec.key, base_url=ollama_base_url, device=device
        )
        try:
            if isinstance(active_embedder, OllamaEmbedder):
                active_embedder.check_available()
            with conn.transaction():
                with conn.cursor() as cur:
                    model_ids, rep_ids = sync_registries(
                        cur, model_specs=models_to_sync, representation_specs=reps_to_sync
                    )
                    patents = fetch_patents_for_embedding(cur, limit=limit)
            model_id = model_ids[model_spec.key]

            for rep_spec in rep_specs:
                rep_started = time.perf_counter()
                rep_id = rep_ids[rep_spec.name]
                with conn.transaction():
                    with conn.cursor() as cur:
                        existing_meta = (
                            fetch_existing_patent_embeddings_meta(
                                cur, model_id=model_id, representation_id=rep_id
                            )
                            if not overwrite
                            else {}
                        )

                pending: list[tuple[int, str, str]] = []
                skipped = 0
                for rec in patents:
                    text = render_patent_representation(rec, rep_spec)
                    sh = compute_patent_source_hash(
                        rec,
                        representation_name=rep_spec.name,
                        representation_version=rep_spec.version,
                        embedded_text=text,
                    )
                    if not overwrite and existing_meta.get(rec.patent_id) == (sh, text):
                        skipped += 1
                    else:
                        pending.append((rec.patent_id, text, sh))

                if pending:
                    texts = [t for _, t, _ in pending]
                    vectors = active_embedder.embed_documents(
                        texts, batch_size=effective_batch_size
                    )
                    rows = [
                        (pid, model_id, rep_id, text, sh, vec)
                        for (pid, text, sh), vec in zip(pending, vectors)
                    ]
                    with conn.transaction():
                        with conn.cursor() as cur:
                            upsert_patent_embeddings(cur, rows)
                if show_progress:
                    print(
                        f"[{model_spec.key} | {rep_spec.name}] embedded={len(pending)}, "
                        f"skipped={skipped}",
                        flush=True,
                    )
                rep_summaries.append(
                    RepresentationRunSummary(
                        representation_name=rep_spec.name,
                        representation_version=rep_spec.version,
                        representation_id=rep_id,
                        total_definitions=len(patents),
                        skipped_existing=skipped,
                        embedded_count=len(pending),
                        elapsed_seconds=round(time.perf_counter() - rep_started, 3),
                        sample_embedded_text=pending[0][1] if pending else None,
                    )
                )

            with conn.transaction():
                with conn.cursor() as cur:
                    db_counts = fetch_table_counts(cur)
        finally:
            active_embedder.unload()

    return EmbeddingRunSummary(
        model_key=model_spec.key,
        model_name=model_spec.name,
        model_id=model_id,
        dimensions=model_spec.dimensions,
        runtime=model_spec.runtime,
        quantization=model_spec.quantization,
        dry_run=False,
        representations=rep_summaries,
        db_counts=db_counts,
        total_elapsed_seconds=round(time.perf_counter() - started, 3),
    )


def run_embedding_generation(
    *,
    model_key: str = "qwen3-embedding-0.6b",
    representation_names: Sequence[str] | None = None,
    scope: str = "definition",
    batch_size: int | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    sync_catalog: bool = False,
    dry_run: bool = False,
    dsn: str | None = None,
    env_file: Path | str | None = None,
    ollama_base_url: str | None = None,
    device: str | None = None,
    embedder: BaseEmbedder | None = None,
    show_progress: bool = True,
) -> EmbeddingRunSummary:
    """Generate and persist dense embeddings for definitions or patents in resumable batches."""
    started = time.perf_counter()
    load_env(env_file)

    effective_reps = (
        representation_names
        if representation_names is not None
        else (DEFAULT_PATENT_REPRESENTATIONS if scope == "patent" else DEFAULT_ACTIVE_REPRESENTATIONS)
    )
    model_spec, rep_specs, models_to_sync, reps_to_sync = _resolve_target_specs(
        model_key,
        effective_reps,
        sync_catalog=sync_catalog,
        scope=scope,
    )
    effective_batch_size = batch_size or model_spec.default_batch_size
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

    if scope == "patent":
        return _run_patent_embedding_generation(
            model_spec=model_spec,
            rep_specs=rep_specs,
            models_to_sync=models_to_sync,
            reps_to_sync=reps_to_sync,
            effective_batch_size=effective_batch_size,
            limit=limit,
            overwrite=overwrite,
            dry_run=dry_run,
            dsn=dsn,
            env_file=env_file,
            ollama_base_url=ollama_base_url,
            device=device,
            embedder=embedder,
            show_progress=show_progress,
            started=started,
        )

    rep_summaries: list[RepresentationRunSummary] = []

    with get_connection(dsn=dsn, env_file=env_file) as conn:
        if dry_run:
            with conn.transaction():
                with conn.cursor() as cur:
                    total_definitions = count_element_definitions(cur)
                    existing_model_id, existing_rep_ids = _lookup_existing_ids_readonly(
                        cur,
                        model_spec=model_spec,
                        rep_specs=rep_specs,
                    )
                    for rep_spec in rep_specs:
                        rep_started = time.perf_counter()
                        rep_id = existing_rep_ids.get(rep_spec.name)
                        has_pair = existing_model_id is not None and rep_id is not None
                        only_missing = (not overwrite) and has_pair
                        skipped_existing = (
                            count_existing_embeddings(
                                cur,
                                model_id=existing_model_id,
                                representation_id=rep_id,
                            )
                            if (not overwrite and has_pair)
                            else 0
                        )
                        records = fetch_definitions_for_embedding(
                            cur,
                            model_id=existing_model_id if only_missing else None,
                            representation_id=rep_id if only_missing else None,
                            only_missing=only_missing,
                            limit=limit,
                        )
                        sample_text: str | None = None
                        for rec in records:
                            rendered = render_representation(rec, rep_spec)
                            if sample_text is None:
                                sample_text = rendered
                        rep_summaries.append(
                            RepresentationRunSummary(
                                representation_name=rep_spec.name,
                                representation_version=rep_spec.version,
                                representation_id=rep_id or 0,
                                total_definitions=total_definitions,
                                skipped_existing=skipped_existing,
                                embedded_count=len(records),
                                elapsed_seconds=round(
                                    time.perf_counter() - rep_started, 3
                                ),
                                sample_embedded_text=sample_text,
                            )
                        )

            return EmbeddingRunSummary(
                model_key=model_spec.key,
                model_name=model_spec.name,
                model_id=existing_model_id or 0,
                dimensions=model_spec.dimensions,
                runtime=model_spec.runtime,
                quantization=model_spec.quantization,
                dry_run=True,
                representations=rep_summaries,
                db_counts=None,
                total_elapsed_seconds=round(time.perf_counter() - started, 3),
            )

        active_embedder = embedder or create_embedder(
            model_spec.key,
            base_url=ollama_base_url,
            device=device,
        )
        if isinstance(active_embedder, OllamaEmbedder):
            active_embedder.check_available()

        with conn.transaction():
            with conn.cursor() as cur:
                model_ids, rep_ids = sync_registries(
                    cur,
                    model_specs=models_to_sync,
                    representation_specs=reps_to_sync,
                )
        model_id = model_ids[model_spec.key]

        for rep_spec in rep_specs:
            rep_started = time.perf_counter()
            rep_id = rep_ids[rep_spec.name]

            with conn.transaction():
                with conn.cursor() as cur:
                    total_definitions = count_element_definitions(cur)
                    skipped_existing = (
                        count_existing_embeddings(
                            cur,
                            model_id=model_id,
                            representation_id=rep_id,
                        )
                        if not overwrite
                        else 0
                    )
                    pending = fetch_definitions_for_embedding(
                        cur,
                        model_id=model_id if not overwrite else None,
                        representation_id=rep_id if not overwrite else None,
                        only_missing=not overwrite,
                        limit=limit,
                    )

            sample_text: str | None = None
            total_pending = len(pending)
            total_batches = (
                (total_pending + effective_batch_size - 1) // effective_batch_size
                if total_pending
                else 0
            )
            processed = 0

            for batch_idx, start in enumerate(
                range(0, total_pending, effective_batch_size),
                start=1,
            ):
                batch = pending[start : start + effective_batch_size]
                embedded_texts = [
                    render_representation(rec, rep_spec) for rec in batch
                ]
                if sample_text is None and embedded_texts:
                    sample_text = embedded_texts[0]

                vectors = active_embedder.embed_documents(
                    embedded_texts,
                    batch_size=effective_batch_size,
                )
                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"Embedder returned {len(vectors)} vectors for batch of {len(batch)}."
                    )

                rows: list[tuple[int, int, int, str, Sequence[float]]] = []
                for rec, text, vec in zip(batch, embedded_texts, vectors):
                    if len(vec) != model_spec.dimensions:
                        raise ValueError(
                            f"Vector dimension mismatch for definition_id={rec.definition_id}: "
                            f"expected {model_spec.dimensions}, got {len(vec)}."
                        )
                    rows.append((rec.definition_id, model_id, rep_id, text, vec))

                with conn.transaction():
                    with conn.cursor() as cur:
                        upsert_definition_embeddings(cur, rows)

                processed += len(batch)
                if show_progress and (batch_idx % 10 == 0 or batch_idx == total_batches):
                    elapsed = max(time.perf_counter() - rep_started, 1e-6)
                    rate = processed / elapsed
                    remaining = max(total_pending - processed, 0)
                    eta = remaining / rate if rate > 0 else 0.0
                    pct = (processed / total_pending) * 100.0 if total_pending else 100.0
                    print(
                        f"[{model_spec.key} | {rep_spec.name}] "
                        f"{processed}/{total_pending} ({pct:.1f}%) "
                        f"| {rate:.1f} defs/s | ETA {eta:.1f}s",
                        flush=True,
                    )

            rep_summaries.append(
                RepresentationRunSummary(
                    representation_name=rep_spec.name,
                    representation_version=rep_spec.version,
                    representation_id=rep_id,
                    total_definitions=total_definitions,
                    skipped_existing=skipped_existing,
                    embedded_count=processed,
                    elapsed_seconds=round(time.perf_counter() - rep_started, 3),
                    sample_embedded_text=sample_text,
                )
            )

        with conn.transaction():
            with conn.cursor() as cur:
                db_counts = fetch_table_counts(cur)

    return EmbeddingRunSummary(
        model_key=model_spec.key,
        model_name=model_spec.name,
        model_id=model_id,
        dimensions=model_spec.dimensions,
        runtime=model_spec.runtime,
        quantization=model_spec.quantization,
        dry_run=False,
        representations=rep_summaries,
        db_counts=db_counts,
        total_elapsed_seconds=round(time.perf_counter() - started, 3),
    )


def _print_summary(summary: EmbeddingRunSummary) -> None:
    mode = "DRY-RUN" if summary.dry_run else "COMMITTED"
    print(
        f"Embedding Generation [{mode}] ({summary.total_elapsed_seconds:.3f}s)"
    )
    print(
        f"  Model: {summary.model_name} (key={summary.model_key}, id={summary.model_id}, "
        f"runtime={summary.runtime}, quant={summary.quantization}, dims={summary.dimensions})"
    )
    for rep in summary.representations:
        action = "To embed" if summary.dry_run else "Embedded"
        print(
            f"  Representation '{rep.representation_name}' v{rep.representation_version} "
            f"(id={rep.representation_id}): total_defs={rep.total_definitions}, "
            f"skipped_existing={rep.skipped_existing}, {action.lower()}={rep.embedded_count}, "
            f"elapsed={rep.elapsed_seconds:.3f}s"
        )
        if rep.sample_embedded_text is not None:
            preview = rep.sample_embedded_text.replace("\n", " | ")
            if len(preview) > 180:
                preview = preview[:177] + "..."
            print(f"    Sample text: {preview}")

    if summary.db_counts is not None:
        print("  Database table counts:")
        for table, count in summary.db_counts.items():
            print(f"    {table:26s} {count}")


def export_texts_for_embedding(
    output_path: Path | str,
    *,
    representation_names: Sequence[str] | None = None,
    scope: str = "definition",
    runtime_zip_path: Path | str | None = None,
    repo_root: Path | str = Path("."),
    limit: int | None = None,
    dsn: str | None = None,
    env_file: Path | str | None = None,
) -> ExportSummary:
    """Export rendered definition or patent texts to UTF-8 JSONL (optionally ``.gz``)."""
    started = time.perf_counter()
    load_env(env_file)

    effective_reps = (
        representation_names
        if representation_names is not None
        else (DEFAULT_PATENT_REPRESENTATIONS if scope == "patent" else DEFAULT_ACTIVE_REPRESENTATIONS)
    )
    deduped_rep_names = list(dict.fromkeys(effective_reps))
    if not deduped_rep_names:
        raise ValueError("At least one representation name must be provided.")
    rep_specs = [get_representation_spec(name, scope=scope) for name in deduped_rep_names]

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    missing_titles = 0
    opener = gzip.open if target.suffix.lower() == ".gz" else open

    if scope == "patent":
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                patents = fetch_patents_for_embedding(cur, limit=limit)
        with opener(target, "wt", encoding="utf-8") as handle:
            for rep_spec in rep_specs:
                for rec in patents:
                    if not dedupe_elements_preserve_order(rec.all_elements):
                        raise ValueError(f"Patent {rec.file_name!r} has empty all_elements.")
                    if "title" in rep_spec.template and not normalize_surface_text(rec.title or ""):
                        missing_titles += 1
                    rendered = render_patent_representation(rec, rep_spec)
                    payload = {
                        "patent_id": int(rec.patent_id),
                        "patent_code": normalize_surface_text(rec.patent_code),
                        "file_name": normalize_surface_text(rec.file_name),
                        "all_elements_source": str(rec.all_elements_source),
                        "representation_name": rep_spec.name,
                        "representation_version": rep_spec.version,
                        "embedded_text": rendered,
                        "source_hash": compute_patent_source_hash(
                            rec,
                            representation_name=rep_spec.name,
                            representation_version=rep_spec.version,
                            embedded_text=rendered,
                        ),
                    }
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    exported += 1
    elif scope == "definition":
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                records = fetch_definitions_for_embedding(
                    cur, only_missing=False, limit=limit
                )
        with opener(target, "wt", encoding="utf-8") as handle:
            for rep_spec in rep_specs:
                for rec in records:
                    rendered = render_representation(rec, rep_spec)
                    payload = {
                        "definition_id": rec.definition_id,
                        "representation_name": rep_spec.name,
                        "representation_version": rep_spec.version,
                        "embedded_text": rendered,
                    }
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    exported += 1
    else:
        raise ValueError(f"Unsupported scope {scope!r}. Choose 'definition' or 'patent'.")

    runtime_zip_out = (
        str(package_colab_runtime(repo_root, runtime_zip_path))
        if runtime_zip_path is not None
        else None
    )
    return ExportSummary(
        output_path=str(target),
        representations=[rep.name for rep in rep_specs],
        exported_rows=exported,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        scope=scope,
        runtime_zip_path=runtime_zip_out,
        missing_title_warnings=missing_titles,
    )


def _import_patent_embeddings(
    conn: Any,
    *,
    source: Path,
    model_spec: EmbeddingModelSpec,
    file_rep_specs: Sequence[RepresentationSpec],
    records: Sequence[dict[str, Any]],
    vector_payload: bytes | list[list[float]],
    started: float,
) -> ImportSummary:
    dims = model_spec.dimensions
    stride = dims * 4
    rep_counts: Counter[str] = Counter()
    inserted = updated = skipped_unchanged = id_remapped = 0
    file_names = sorted({str(r["file_name"]) for r in records})

    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM definition_embeddings;")
            defs_before = int(cur.fetchone()[0])

            model_ids, rep_ids = sync_registries(
                cur, model_specs=[model_spec], representation_specs=file_rep_specs
            )
            model_id = model_ids[model_spec.key]

            patents_by_file = fetch_patents_by_file_names(cur, file_names)
            missing_files = sorted(set(file_names) - set(patents_by_file.keys()))
            if missing_files:
                raise ValueError(
                    f"Bundle references {len(missing_files)} patent file_name(s) missing from "
                    f"local patents table: {', '.join(missing_files[:10])}"
                )

            existing_meta = {
                rid: fetch_existing_patent_embeddings_meta(
                    cur, model_id=model_id, representation_id=rid
                )
                for rid in rep_ids.values()
            }

            if isinstance(vector_payload, (bytes, bytearray, memoryview)):
                raw_vectors = [
                    list(struct.unpack_from(f"<{dims}f", vector_payload, i * stride))
                    for i in range(len(records))
                ]
            else:
                raw_vectors = vector_payload

            validated_vectors = validate_vectors(
                raw_vectors,
                expected_count=len(records),
                expected_dimensions=dims,
                normalize=model_spec.normalize,
            )

            stale_files: list[str] = []
            code_mismatches: list[str] = []
            rows_to_upsert: list[tuple[int, int, int, str, str, Sequence[float]]] = []
            for rec, vec in zip(records, validated_vectors):
                fname = str(rec["file_name"])
                rep_name = str(rec["representation_name"])
                rep_ver = int(rec.get("representation_version", 1))
                embedded_text = str(rec["embedded_text"])
                artifact_hash = str(rec["source_hash"])
                local_patent = patents_by_file[fname]

                if "patent_code" in rec and str(rec["patent_code"]) != local_patent.patent_code:
                    code_mismatches.append(
                        f"{fname}: artifact={rec['patent_code']} vs db={local_patent.patent_code}"
                    )
                    continue
                if "patent_id" in rec and int(rec["patent_id"]) != local_patent.patent_id:
                    id_remapped += 1

                expected_hash = compute_patent_source_hash(
                    local_patent,
                    representation_name=rep_name,
                    representation_version=rep_ver,
                    embedded_text=embedded_text,
                )
                if artifact_hash != expected_hash:
                    stale_files.append(f"{fname} ({rep_name} v{rep_ver})")
                    continue

                rid = rep_ids[rep_name]
                rep_counts[rep_name] += 1
                prev = existing_meta[rid].get(local_patent.patent_id)
                if prev is not None and prev == (artifact_hash, embedded_text):
                    skipped_unchanged += 1
                    continue

                rows_to_upsert.append(
                    (local_patent.patent_id, model_id, rid, embedded_text, artifact_hash, vec)
                )
                if prev is None:
                    inserted += 1
                else:
                    updated += 1

            if code_mismatches:
                raise ValueError(
                    "Patent code mismatch(es): " + "; ".join(code_mismatches[:5])
                )
            if stale_files:
                raise ValueError(
                    "Stale patent embedding(s) detected; source data changed since export for: "
                    + ", ".join(stale_files[:10])
                )
            if rows_to_upsert:
                upsert_patent_embeddings(cur, rows_to_upsert)

            db_counts = fetch_table_counts(cur)
            if db_counts["definition_embeddings"] != defs_before:
                raise RuntimeError("Safety check failed: definition_embeddings count changed.")

    return ImportSummary(
        input_path=str(source),
        model_key=model_spec.key,
        model_id=model_id,
        dimensions=dims,
        imported_rows=inserted + updated,
        representation_counts=dict(rep_counts),
        db_counts=db_counts,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        scope="patent",
        skipped_unchanged=skipped_unchanged,
        updated_rows=updated,
        id_remapped_warnings=id_remapped,
    )


def import_embeddings_from_file(
    input_path: Path | str,
    *,
    model_key: str | None = None,
    scope: str | None = None,
    batch_size: int = 256,
    sync_catalog: bool = False,
    dsn: str | None = None,
    env_file: Path | str | None = None,
    show_progress: bool = True,
) -> ImportSummary:
    """Import precomputed definition or patent embeddings from a ``.zip`` bundle, dir, or ``.jsonl[.gz]``."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    started = time.perf_counter()
    load_env(env_file)

    source = Path(input_path)
    model_spec, detected_scope, _manifest, records, vector_payload = load_embedding_bundle(
        source, model_key=model_key, expected_scope=scope
    )
    total_rows = len(records)

    unique_rep_keys = list(
        dict.fromkeys(
            (str(r["representation_name"]), int(r.get("representation_version", 1)))
            for r in records
        )
    )
    file_rep_specs = [
        get_representation_spec(rep_name, version=rep_ver, scope=detected_scope)
        for rep_name, rep_ver in unique_rep_keys
    ]

    if detected_scope == "patent":
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            return _import_patent_embeddings(
                conn,
                source=source,
                model_spec=model_spec,
                file_rep_specs=file_rep_specs,
                records=records,
                vector_payload=vector_payload,
                started=started,
            )

    if sync_catalog:
        models_to_sync = [get_model_spec(k) for k in DEFAULT_COMPARISON_MODEL_KEYS]
        if model_spec.key not in {m.key for m in models_to_sync}:
            models_to_sync.append(model_spec)
        reps_to_sync = list_representation_specs(scope="definition")
        existing_rep_pairs = {(r.name, r.version) for r in reps_to_sync}
        for r in file_rep_specs:
            if (r.name, r.version) not in existing_rep_pairs:
                reps_to_sync.append(r)
    else:
        models_to_sync = [model_spec]
        reps_to_sync = file_rep_specs

    rep_counts: Counter[str] = Counter()
    dims = model_spec.dimensions
    row_stride = dims * 4

    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                model_ids, rep_ids = sync_registries(
                    cur,
                    model_specs=models_to_sync,
                    representation_specs=reps_to_sync,
                )
        model_id = model_ids[model_spec.key]

        total_batches = (total_rows + batch_size - 1) // batch_size if total_rows else 0
        imported = 0

        for batch_idx, start in enumerate(range(0, total_rows, batch_size), start=1):
            end = min(start + batch_size, total_rows)
            batch_records = records[start:end]

            if isinstance(vector_payload, (bytes, bytearray, memoryview)):
                raw_batch = [
                    list(
                        struct.unpack_from(
                            f"<{dims}f",
                            vector_payload,
                            idx * row_stride,
                        )
                    )
                    for idx in range(start, end)
                ]
            else:
                raw_batch = vector_payload[start:end]

            validated_vectors = validate_vectors(
                raw_batch,
                expected_count=len(batch_records),
                expected_dimensions=dims,
                normalize=model_spec.normalize,
            )

            db_rows: list[tuple[int, int, int, str, Sequence[float]]] = []
            for rec, vec in zip(batch_records, validated_vectors):
                rep_name = str(rec["representation_name"])
                rep_id = rep_ids[rep_name]
                db_rows.append((int(rec["definition_id"]), model_id, rep_id, str(rec["embedded_text"]), vec))
                rep_counts[rep_name] += 1

            with conn.transaction():
                with conn.cursor() as cur:
                    upsert_definition_embeddings(cur, db_rows)

            imported += len(db_rows)
            if show_progress and (batch_idx % 10 == 0 or batch_idx == total_batches):
                pct = (imported / total_rows) * 100.0 if total_rows else 100.0
                print(
                    f"[import | {model_spec.key}] {imported}/{total_rows} ({pct:.1f}%)",
                    flush=True,
                )

        with conn.transaction():
            with conn.cursor() as cur:
                db_counts = fetch_table_counts(cur)

    return ImportSummary(
        input_path=str(source),
        model_key=model_spec.key,
        model_id=model_id,
        dimensions=dims,
        imported_rows=imported,
        representation_counts=dict(rep_counts),
        db_counts=db_counts,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        scope="definition",
    )


def apply_migration(
    migration_path: Path | str = DEFAULT_MIGRATION_PATH,
    *,
    dry_run: bool = False,
    dsn: str | None = None,
    env_file: Path | str | None = None,
) -> dict[str, Any]:
    """Apply an additive SQL migration atomically while verifying ``definition_embeddings``."""
    sql_path = Path(migration_path)
    if not sql_path.is_file():
        raise FileNotFoundError(f"Migration file not found: {sql_path}")
    sql_text = sql_path.read_text(encoding="utf-8")

    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM definition_embeddings;")
                defs_before = int(cur.fetchone()[0])
                if dry_run:
                    return {
                        "dry_run": True,
                        "migration_path": str(sql_path),
                        "definition_embeddings_before": defs_before,
                    }
                cur.execute(sql_text)
                counts = fetch_table_counts(cur)
                if counts["definition_embeddings"] != defs_before:
                    raise RuntimeError(
                        f"Unexpected definition_embeddings count change: {defs_before} -> "
                        f"{counts['definition_embeddings']}"
                    )
                cur.execute(
                    """
                    SELECT tgname, tgrelid::regclass::text
                    FROM pg_trigger
                    WHERE NOT tgisinternal
                      AND tgrelid::regclass::text IN ('definition_embeddings', 'patent_embeddings')
                    ORDER BY tgrelid::regclass::text, tgname;
                    """
                )
                triggers = [(str(r[0]), str(r[1])) for r in cur.fetchall()]
    return {
        "dry_run": False,
        "migration_path": str(sql_path),
        "definition_embeddings_before": defs_before,
        "counts": counts,
        "triggers": triggers,
    }


def verify_database(
    *,
    dsn: str | None = None,
    env_file: Path | str | None = None,
) -> dict[str, Any]:
    """Verify table counts, patent representation scope, vector dimensions, and coverage."""
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            counts = fetch_table_counts(cur)
            patent_coverage = fetch_patent_embedding_coverage(cur)
            def_coverage = fetch_embedding_coverage(cur)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM patent_embeddings pe
                JOIN embedding_representations er ON er.id = pe.representation_id
                WHERE er.scope <> 'patent';
                """
            )
            bad_scope = int(cur.fetchone()[0])
            cur.execute(
                """
                SELECT COUNT(*)
                FROM patent_embeddings pe
                JOIN embedding_models em ON em.id = pe.model_id
                WHERE vector_dims(pe.embedding) <> em.dimensions;
                """
            )
            bad_dims = int(cur.fetchone()[0])
            cur.execute(
                "SELECT id, name, version, scope FROM embedding_representations ORDER BY scope ASC, id ASC;"
            )
            reps = [
                {"id": int(r[0]), "name": str(r[1]), "version": int(r[2]), "scope": str(r[3])}
                for r in cur.fetchall()
            ]
    return {
        "counts": counts,
        "representations": reps,
        "patent_embedding_coverage": patent_coverage,
        "definition_embedding_pairs": len(def_coverage),
        "bad_scope_count": bad_scope,
        "bad_dim_count": bad_dims,
    }


def _print_export_summary(summary: ExportSummary) -> None:
    print(f"Exported Texts [scope={summary.scope}] ({summary.elapsed_seconds:.3f}s)")
    print(f"  Output path:     {summary.output_path}")
    if summary.runtime_zip_path:
        print(f"  Colab runtime:   {summary.runtime_zip_path}")
    print(f"  Representations: {', '.join(summary.representations)}")
    print(f"  Exported rows:   {summary.exported_rows}")
    if summary.missing_title_warnings:
        print(f"  Missing titles:  {summary.missing_title_warnings}")


def _print_import_summary(summary: ImportSummary) -> None:
    print(f"Imported Embeddings [COMMITTED, scope={summary.scope}] ({summary.elapsed_seconds:.3f}s)")
    print(f"  Input path:    {summary.input_path}")
    print(
        f"  Model:         {summary.model_key} (id={summary.model_id}, dims={summary.dimensions})"
    )
    print(f"  Imported rows: {summary.imported_rows}" + (
        f" (updated={summary.updated_rows}, skipped_unchanged={summary.skipped_unchanged})"
        if summary.scope == "patent"
        else ""
    ))
    if summary.id_remapped_warnings:
        print(f"  ID remapped:   {summary.id_remapped_warnings} (matched by stable file_name)")
    for rep_name, count in summary.representation_counts.items():
        print(f"    {rep_name:24s} {count}")
    print("  Database table counts:")
    for table, count in summary.db_counts.items():
        print(f"    {table:26s} {count}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified embedding pipeline for element_definitions and patent_embeddings."
    )
    parser.add_argument(
        "--scope",
        choices=("definition", "patent"),
        default="definition",
        help="Target embedding scope (default: definition).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Registered embedding model key (default: qwen3-embedding-0.6b for live runs; inferred from manifest on .zip import).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of model keys for --generate-bundle (defaults to active patent models for --scope patent).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        default=None,
        help="Representation names (defaults to name_definition full_context for definition, all_elements title_all_elements for patent).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size per embedding request or DB commit.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of records to embed or export per representation.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device override for HuggingFace models (e.g. cpu, cuda).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite already-stored embeddings.",
    )
    parser.add_argument(
        "--sync-catalog",
        action="store_true",
        help="Also register comparison models and representations.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate without calling the embedder or writing to PostgreSQL.",
    )
    parser.add_argument(
        "--export-texts",
        type=Path,
        default=None,
        help="Export rendered texts to a .jsonl or .jsonl.gz file and exit.",
    )
    parser.add_argument(
        "--runtime-zip",
        type=Path,
        default=None,
        help="Optional output path for patent_embed_runtime.zip alongside --export-texts.",
    )
    parser.add_argument(
        "--generate-bundle",
        type=Path,
        default=None,
        help="Encode an exported .jsonl[.gz] text file into a local .zip bundle using the shared Colab core.",
    )
    parser.add_argument(
        "--output-bundle",
        type=Path,
        default=None,
        help="Output .zip path (or output directory for multiple --models) for --generate-bundle.",
    )
    parser.add_argument(
        "--import-embeddings",
        nargs="+",
        type=Path,
        default=None,
        help="Import one or more precomputed .zip bundles, directories, or .jsonl[.gz] files and exit.",
    )
    parser.add_argument(
        "--apply-migration",
        action="store_true",
        help="Apply deploy/postgres/migrations/001_add_patent_embeddings.sql atomically.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify database counts, representation scopes, and vector dimensions.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=None,
        help="Optional Ollama base URL override.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file.",
    )
    args = parser.parse_args(argv)

    if args.apply_migration:
        res = apply_migration(dry_run=args.dry_run, env_file=args.env_file)
        if res["dry_run"]:
            print(f"[DRY-RUN] Migration: {res['migration_path']} (definition_embeddings={res['definition_embeddings_before']})")
        else:
            print(f"[COMMITTED] Migration: {res['migration_path']}")
            print(f"  definition_embeddings preserved: {res['definition_embeddings_before']} -> {res['counts']['definition_embeddings']}")
            print(f"  patent_embeddings rows:          {res['counts']['patent_embeddings']}")
            print(f"  active triggers:                 {res['triggers']}")
        return 0

    if args.verify:
        report = verify_database(env_file=args.env_file)
        print("Database Verification Report")
        for tbl, cnt in report["counts"].items():
            print(f"  {tbl:28s} {cnt}")
        print("  Patent representations:")
        for r in report["representations"]:
            if r["scope"] == "patent":
                print(f"    id={r['id']} {r['name']} v{r['version']} (scope={r['scope']})")
        print(f"  Scope violations:     {report['bad_scope_count']}")
        print(f"  Dimension violations: {report['bad_dim_count']}")
        print(f"  Patent coverage entries ({len(report['patent_embedding_coverage'])}):")
        for c in report["patent_embedding_coverage"]:
            print(
                f"    model_id={c['model_id']} ({c['model_name']} {c['quantization']} {c['expected_dimensions']}d) "
                f"| rep={c['representation_name']} v{c['representation_version']} "
                f"| count={c['vector_count']} | dims=[{c['min_dims']}, {c['max_dims']}]"
            )
        return 0

    if args.export_texts is not None:
        export_summary = export_texts_for_embedding(
            args.export_texts,
            representation_names=args.representations,
            scope=args.scope,
            runtime_zip_path=args.runtime_zip,
            limit=args.limit,
            env_file=args.env_file,
        )
        _print_export_summary(export_summary)
        return 0

    if args.generate_bundle is not None:
        target_models = (
            list(args.models)
            if args.models
            else ([args.model] if args.model else list(DEFAULT_PATENT_MODEL_KEYS if args.scope == "patent" else ("qwen3-embedding-0.6b",)))
        )
        if len(target_models) == 1 and args.output_bundle is not None and args.output_bundle.suffix.lower() == ".zip":
            encode_exported_texts_to_bundle(
                args.generate_bundle,
                model_key=target_models[0],
                output_zip=args.output_bundle,
                device=args.device,
                batch_size=args.batch_size,
                base_url=args.ollama_base_url,
            )
        else:
            out_dir = args.output_bundle or args.generate_bundle.parent
            suffix = "patent_embeddings" if args.scope == "patent" else "embeddings"
            for mk in target_models:
                encode_exported_texts_to_bundle(
                    args.generate_bundle,
                    model_key=mk,
                    output_zip=out_dir / f"{mk}_{suffix}.zip",
                    device=args.device,
                    batch_size=args.batch_size,
                    base_url=args.ollama_base_url,
                )
        return 0

    if args.import_embeddings is not None:
        for path in args.import_embeddings:
            import_summary = import_embeddings_from_file(
                path,
                model_key=args.model,
                scope=args.scope if args.scope == "patent" else None,
                batch_size=args.batch_size or 256,
                sync_catalog=args.sync_catalog,
                env_file=args.env_file,
            )
            _print_import_summary(import_summary)
        return 0

    summary = run_embedding_generation(
        model_key=args.model or "qwen3-embedding-0.6b",
        representation_names=args.representations,
        scope=args.scope,
        batch_size=args.batch_size or 32,
        limit=args.limit,
        overwrite=args.overwrite,
        sync_catalog=args.sync_catalog,
        dry_run=args.dry_run,
        device=args.device,
        env_file=args.env_file,
        ollama_base_url=args.ollama_base_url,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
