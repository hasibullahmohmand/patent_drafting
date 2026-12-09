"""Resumable batch embedding generation pipeline from PostgreSQL to pgvector.

Usage:
    python -m packages.rag.ingestion.embedding_generator \\
        --model qwen3-embedding-0.6b \\
        --representations name_definition full_context \\
        [--batch-size 32] [--limit 64] [--sync-catalog] [--dry-run] [--env-file .env]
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
import zipfile

from packages.models.embeddings.base import (
    BaseEmbedder,
    EmbeddingModelSpec,
    OllamaEmbedder,
    validate_vectors,
)
from packages.models.embeddings.factory import (
    DEFAULT_COMPARISON_MODEL_KEYS,
    create_embedder,
    get_model_spec,
)
from packages.rag.database.connection import get_connection, load_env
from packages.rag.database.repositories import (
    count_element_definitions,
    count_existing_embeddings,
    fetch_definitions_for_embedding,
    fetch_table_counts,
    upsert_definition_embeddings,
    upsert_embedding_model,
    upsert_embedding_representation,
)
from packages.rag.ingestion.text_builder import (
    DEFAULT_ACTIVE_REPRESENTATIONS,
    RepresentationSpec,
    get_representation_spec,
    list_representation_specs,
    render_representation,
)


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
    rep_specs = [get_representation_spec(name) for name in deduped_rep_names]

    if sync_catalog:
        models_to_sync: list[EmbeddingModelSpec] = [
            get_model_spec(k) for k in DEFAULT_COMPARISON_MODEL_KEYS
        ]
        if model_spec.key not in {m.key for m in models_to_sync}:
            models_to_sync.append(model_spec)
        reps_to_sync = list_representation_specs()
    else:
        models_to_sync = [model_spec]
        reps_to_sync = rep_specs

    return model_spec, rep_specs, models_to_sync, reps_to_sync


def run_embedding_generation(
    *,
    model_key: str = "qwen3-embedding-0.6b",
    representation_names: Sequence[str] = DEFAULT_ACTIVE_REPRESENTATIONS,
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
    """Generate and persist dense embeddings for definitions in resumable batches."""
    started = time.perf_counter()
    load_env(env_file)

    model_spec, rep_specs, models_to_sync, reps_to_sync = _resolve_target_specs(
        model_key,
        representation_names,
        sync_catalog=sync_catalog,
    )
    effective_batch_size = batch_size or model_spec.default_batch_size
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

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
    representation_names: Sequence[str] = DEFAULT_ACTIVE_REPRESENTATIONS,
    limit: int | None = None,
    dsn: str | None = None,
    env_file: Path | str | None = None,
) -> ExportSummary:
    """Export rendered definition texts to UTF-8 JSONL (optionally ``.gz``) for offline GPU runs."""
    started = time.perf_counter()
    load_env(env_file)

    deduped_rep_names = list(dict.fromkeys(representation_names))
    if not deduped_rep_names:
        raise ValueError("At least one representation name must be provided.")
    rep_specs = [get_representation_spec(name) for name in deduped_rep_names]

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            records = fetch_definitions_for_embedding(
                cur,
                only_missing=False,
                limit=limit,
            )

    exported = 0
    opener = gzip.open if target.suffix.lower() == ".gz" else open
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

    return ExportSummary(
        output_path=str(target),
        representations=[rep.name for rep in rep_specs],
        exported_rows=exported,
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )


def _parse_bundle_payload(
    manifest_bytes: bytes,
    records_bytes: bytes,
    vectors_bytes: bytes,
    *,
    source: Path,
    model_key: str | None,
) -> tuple[EmbeddingModelSpec, list[tuple[int, str, int, str]], bytes]:
    """Validate and unpack ``manifest.json``, ``records.jsonl``, and ``vectors.f32``."""
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("format") != "patent_rag_embeddings_v1":
        raise ValueError(
            f"Unsupported bundle format in {source}: {manifest.get('format')!r}"
        )
    if manifest.get("dtype") != "float32":
        raise ValueError(
            f"Unsupported bundle dtype in {source}: {manifest.get('dtype')!r}"
        )

    manifest_model_key = str(manifest.get("model_key", "")).strip()
    if not manifest_model_key:
        raise ValueError(f"Bundle manifest.json in {source} is missing 'model_key'.")
    if model_key is not None and model_key != manifest_model_key:
        raise ValueError(
            f"Model key mismatch: --model={model_key!r} does not match "
            f"manifest model_key={manifest_model_key!r}."
        )

    resolved_key = model_key or manifest_model_key
    model_spec = get_model_spec(resolved_key)
    manifest_dims = int(manifest.get("dimensions", -1))
    if manifest_dims != model_spec.dimensions:
        raise ValueError(
            f"Dimension mismatch in {source}: manifest has {manifest_dims}, "
            f"model {model_spec.key!r} expects {model_spec.dimensions}."
        )

    expected_count = int(manifest.get("count", -1))
    records_raw = records_bytes.decode("utf-8").splitlines()
    records: list[tuple[int, str, int, str]] = []
    for line in records_raw:
        if not line.strip():
            continue
        item = json.loads(line)
        records.append(
            (
                int(item["definition_id"]),
                str(item["representation_name"]),
                int(item.get("representation_version", 1)),
                str(item["embedded_text"]),
            )
        )

    if len(records) != expected_count:
        raise ValueError(
            f"Record count mismatch in {source}: manifest expects {expected_count}, "
            f"found {len(records)} rows in records.jsonl."
        )

    expected_bytes = expected_count * model_spec.dimensions * 4
    if len(vectors_bytes) != expected_bytes:
        raise ValueError(
            f"Binary vector byte length mismatch in {source}: expected "
            f"{expected_bytes} bytes, got {len(vectors_bytes)}."
        )
    return model_spec, records, vectors_bytes


def _load_import_bundle(
    source: Path,
    *,
    model_key: str | None,
) -> tuple[EmbeddingModelSpec, list[tuple[int, str, int, str]], bytes | list[list[float]]]:
    """Load and validate an extracted bundle directory, ``.zip`` bundle, or ``.jsonl[.gz]`` file."""
    if not source.exists():
        raise FileNotFoundError(f"Embedding import path not found: {source}")

    required = ("manifest.json", "records.jsonl", "vectors.f32")
    if source.is_dir():
        missing = [name for name in required if not (source / name).is_file()]
        if missing:
            raise ValueError(
                f"Bundle directory {source} is missing required files: {', '.join(missing)}"
            )
        return _parse_bundle_payload(
            (source / "manifest.json").read_bytes(),
            (source / "records.jsonl").read_bytes(),
            (source / "vectors.f32").read_bytes(),
            source=source,
            model_key=model_key,
        )

    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            names = set(zf.namelist())
            missing = sorted(set(required) - names)
            if missing:
                raise ValueError(
                    f"Zip bundle {source} is missing required files: {', '.join(missing)}"
                )
            return _parse_bundle_payload(
                zf.read("manifest.json"),
                zf.read("records.jsonl"),
                zf.read("vectors.f32"),
                source=source,
                model_key=model_key,
            )

    if model_key is None:
        raise ValueError(
            "--model is required when importing from a .jsonl or .jsonl.gz file."
        )
    model_spec = get_model_spec(model_key)

    opener = gzip.open if source.suffix.lower() == ".gz" else open
    records = []
    vectors: list[list[float]] = []
    with opener(source, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            records.append(
                (
                    int(item["definition_id"]),
                    str(item["representation_name"]),
                    int(item.get("representation_version", 1)),
                    str(item["embedded_text"]),
                )
            )
            vectors.append([float(x) for x in item["embedding"]])

    return model_spec, records, vectors


def import_embeddings_from_file(
    input_path: Path | str,
    *,
    model_key: str | None = None,
    batch_size: int = 256,
    sync_catalog: bool = False,
    dsn: str | None = None,
    env_file: Path | str | None = None,
    show_progress: bool = True,
) -> ImportSummary:
    """Import precomputed embeddings from a Colab ``.zip`` bundle or ``.jsonl[.gz]`` into PostgreSQL."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    started = time.perf_counter()
    load_env(env_file)

    source = Path(input_path)
    model_spec, records, vector_payload = _load_import_bundle(source, model_key=model_key)
    total_rows = len(records)

    unique_rep_keys = list(
        dict.fromkeys((rep_name, rep_ver) for _, rep_name, rep_ver, _ in records)
    )
    file_rep_specs = [
        get_representation_spec(rep_name, version=rep_ver)
        for rep_name, rep_ver in unique_rep_keys
    ]

    if sync_catalog:
        models_to_sync = [get_model_spec(k) for k in DEFAULT_COMPARISON_MODEL_KEYS]
        if model_spec.key not in {m.key for m in models_to_sync}:
            models_to_sync.append(model_spec)
        reps_to_sync = list_representation_specs()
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
            for (def_id, rep_name, _, embedded_text), vec in zip(
                batch_records, validated_vectors
            ):
                rep_id = rep_ids[rep_name]
                db_rows.append((def_id, model_id, rep_id, embedded_text, vec))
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
    )


def _print_export_summary(summary: ExportSummary) -> None:
    print(f"Exported Texts ({summary.elapsed_seconds:.3f}s)")
    print(f"  Output path:     {summary.output_path}")
    print(f"  Representations: {', '.join(summary.representations)}")
    print(f"  Exported rows:   {summary.exported_rows}")


def _print_import_summary(summary: ImportSummary) -> None:
    print(f"Imported Embeddings [COMMITTED] ({summary.elapsed_seconds:.3f}s)")
    print(f"  Input path:    {summary.input_path}")
    print(
        f"  Model:         {summary.model_key} (id={summary.model_id}, dims={summary.dimensions})"
    )
    print(f"  Imported rows: {summary.imported_rows}")
    for rep_name, count in summary.representation_counts.items():
        print(f"    {rep_name:24s} {count}")
    print("  Database table counts:")
    for table, count in summary.db_counts.items():
        print(f"    {table:26s} {count}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate, export, or import dense pgvector embeddings for element_definitions."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Registered embedding model key (default: qwen3-embedding-0.6b for live runs; inferred from manifest on .zip import).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        default=list(DEFAULT_ACTIVE_REPRESENTATIONS),
        help="Representation names to generate or export (default: name_definition full_context).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size per embedding request or DB commit (default: 32 for live runs, 256 for import).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of definitions to embed or export per representation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite already-stored embeddings.",
    )
    parser.add_argument(
        "--sync-catalog",
        action="store_true",
        help="Also register all 3 comparison models and all 5 representations.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render and validate candidate texts without calling the embedder or writing to PostgreSQL.",
    )
    parser.add_argument(
        "--export-texts",
        type=Path,
        default=None,
        help="Export rendered definition texts to a .jsonl or .jsonl.gz file and exit.",
    )
    parser.add_argument(
        "--import-embeddings",
        type=Path,
        default=None,
        help="Import precomputed embeddings from a .zip bundle or .jsonl[.gz] file and exit.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=None,
        help="Optional Ollama base URL override (default: OLLAMA_BASE_URL or http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file.",
    )
    args = parser.parse_args(argv)

    if args.export_texts is not None and args.import_embeddings is not None:
        parser.error("Use either --export-texts or --import-embeddings, not both.")

    if args.export_texts is not None:
        export_summary = export_texts_for_embedding(
            args.export_texts,
            representation_names=args.representations,
            limit=args.limit,
            env_file=args.env_file,
        )
        _print_export_summary(export_summary)
        return 0

    if args.import_embeddings is not None:
        import_summary = import_embeddings_from_file(
            args.import_embeddings,
            model_key=args.model,
            batch_size=args.batch_size or 256,
            sync_catalog=args.sync_catalog,
            env_file=args.env_file,
        )
        _print_import_summary(import_summary)
        return 0

    summary = run_embedding_generation(
        model_key=args.model or "qwen3-embedding-0.6b",
        representation_names=args.representations,
        batch_size=args.batch_size or 32,
        limit=args.limit,
        overwrite=args.overwrite,
        sync_catalog=args.sync_catalog,
        dry_run=args.dry_run,
        env_file=args.env_file,
        ollama_base_url=args.ollama_base_url,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
