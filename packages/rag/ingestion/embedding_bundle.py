"""DB-free shared helpers for embedding bundles, offline encoding, and Colab runtime packaging.

Reuses the existing ``patent_rag_embeddings_v1`` bundle format
(``manifest.json``, ``records.jsonl``, ``vectors.f32``) for both
``definition`` and ``patent`` scopes so local execution and Google Colab run
the exact same encoding and validation code without any database dependencies.
"""

from __future__ import annotations

import gzip
import json
import math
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
from packages.models.embeddings.factory import create_embedder, get_model_spec
from packages.rag.ingestion.text_builder import get_representation_spec

BUNDLE_FORMAT = "patent_rag_embeddings_v1"

RUNTIME_PACKAGE_FILES: tuple[str, ...] = (
    "packages/models/embeddings/__init__.py",
    "packages/models/embeddings/base.py",
    "packages/models/embeddings/config.py",
    "packages/models/embeddings/embeddinggemma.py",
    "packages/models/embeddings/factory.py",
    "packages/models/embeddings/patentsberta.py",
    "packages/models/embeddings/qwen.py",
    "packages/models/embeddings/remote_provider.py",
    "packages/rag/ingestion/excel_loader.py",
    "packages/rag/ingestion/validators.py",
    "packages/rag/ingestion/text_builder.py",
    "packages/rag/ingestion/embedding_bundle.py",
)

RUNTIME_SYNTHETIC_INITS: tuple[str, ...] = (
    "packages/__init__.py",
    "packages/models/__init__.py",
    "packages/rag/__init__.py",
    "packages/rag/ingestion/__init__.py",
)


def _open_text_maybe_gz(path: Path, mode: str) -> Any:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def audit_token_lengths(
    texts: Sequence[str],
    embedder: BaseEmbedder,
    *,
    labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Warn on formatted texts exceeding ``embedder.spec.max_tokens`` without dropping records."""
    max_tokens = embedder.spec.max_tokens
    warnings: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        formatted = embedder.format_document(text)
        tok_count = embedder.count_tokens(formatted)
        estimated = False
        if tok_count is None:
            tok_count = math.ceil(len(formatted) / 2.2)
            estimated = True
        if tok_count > max_tokens:
            warnings.append(
                {
                    "index": idx,
                    "label": labels[idx] if labels is not None else str(idx),
                    "token_count": int(tok_count),
                    "max_tokens": int(max_tokens),
                    "char_length": len(formatted),
                    "estimated": estimated,
                }
            )
    return warnings


def _validate_records(
    records: Sequence[dict[str, Any]],
    *,
    scope: str,
    source_label: str,
) -> None:
    required = (
        {"file_name", "representation_name", "embedded_text", "source_hash"}
        if scope == "patent"
        else {"definition_id", "representation_name", "embedded_text"}
    )
    seen: set[tuple[str, str, int]] = set()
    for idx, item in enumerate(records, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Malformed record #{idx} in {source_label}.")
        missing = sorted(required - set(item.keys()))
        if missing:
            raise ValueError(
                f"Record #{idx} in {source_label} missing fields: {', '.join(missing)}"
            )
        rep_name = str(item["representation_name"])
        rep_ver = int(item.get("representation_version", 1))
        get_representation_spec(rep_name, version=rep_ver, scope=scope)
        entity_key = str(item["file_name"]) if scope == "patent" else str(item["definition_id"])
        dup_key = (entity_key, rep_name, rep_ver)
        if dup_key in seen:
            raise ValueError(f"Duplicate record in {source_label}: {dup_key}")
        seen.add(dup_key)


def _check_vectors_f32(
    vectors_bytes: bytes,
    *,
    expected_count: int,
    expected_dimensions: int,
    check_unit_norm: bool = True,
) -> tuple[float | None, float | None]:
    expected_bytes = expected_count * expected_dimensions * 4
    if len(vectors_bytes) != expected_bytes:
        raise ValueError(
            f"Binary vector byte length mismatch: expected {expected_bytes} bytes, "
            f"got {len(vectors_bytes)}."
        )
    if expected_count == 0:
        return None, None
    stride = expected_dimensions * 4
    min_norm = float("inf")
    max_norm = 0.0
    for idx in range(expected_count):
        vals = struct.unpack_from(f"<{expected_dimensions}f", vectors_bytes, idx * stride)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite value (NaN/Inf) in vector index {idx}.")
        norm = math.sqrt(sum(v * v for v in vals))
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError(f"Zero-norm vector detected at index {idx}.")
        if check_unit_norm and abs(norm - 1.0) > 1e-2:
            raise ValueError(f"Expected unit L2-norm at index {idx}, got {norm:.6f}.")
        min_norm = min(min_norm, norm)
        max_norm = max(max_norm, norm)
    return round(min_norm, 6), round(max_norm, 6)


def write_embedding_bundle(
    output_zip: Path | str,
    *,
    model_spec: EmbeddingModelSpec,
    records: Sequence[dict[str, Any]],
    vectors: Sequence[Sequence[float]],
    scope: str = "definition",
    truncation_warnings: Sequence[dict[str, Any]] = (),
    elapsed_seconds: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Validate and write a ``patent_rag_embeddings_v1`` zip bundle."""
    target = Path(output_zip)
    target.parent.mkdir(parents=True, exist_ok=True)
    _validate_records(records, scope=scope, source_label=target.name)

    validated = validate_vectors(
        vectors,
        expected_count=len(records),
        expected_dimensions=model_spec.dimensions,
        normalize=model_spec.normalize,
    )
    vectors_bytes = b"".join(
        struct.pack(f"<{model_spec.dimensions}f", *vec) for vec in validated
    )
    norm_min, norm_max = _check_vectors_f32(
        vectors_bytes,
        expected_count=len(records),
        expected_dimensions=model_spec.dimensions,
        check_unit_norm=model_spec.normalize,
    )

    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "scope": scope,
        "model_key": model_spec.key,
        "model_id": model_spec.model_id,
        "dimensions": model_spec.dimensions,
        "quantization": model_spec.quantization,
        "runtime": model_spec.runtime,
        "dtype": "float32",
        "count": len(records),
        "norm_min": norm_min,
        "norm_max": norm_max,
        "truncation_warnings": list(truncation_warnings),
    }
    if elapsed_seconds is not None:
        manifest["elapsed_seconds"] = round(elapsed_seconds, 3)

    records_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    tmp_zip = target.with_suffix(target.suffix + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        zf.writestr("records.jsonl", records_jsonl.encode("utf-8"))
        zf.writestr("vectors.f32", vectors_bytes)
    tmp_zip.replace(target)
    return target, manifest


def _parse_bundle_payload(
    manifest_bytes: bytes,
    records_bytes: bytes,
    vectors_bytes: bytes,
    *,
    source: Path,
    model_key: str | None,
    expected_scope: str | None,
) -> tuple[EmbeddingModelSpec, str, dict[str, Any], list[dict[str, Any]], bytes]:
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"Unsupported bundle format in {source}: {manifest.get('format')!r}")
    if manifest.get("dtype") != "float32":
        raise ValueError(f"Unsupported bundle dtype in {source}: {manifest.get('dtype')!r}")

    scope = str(manifest.get("scope", "definition"))
    if scope not in {"definition", "patent"}:
        raise ValueError(f"Unsupported bundle scope in {source}: {scope!r}")
    if expected_scope is not None and scope != expected_scope:
        raise ValueError(
            f"Bundle scope mismatch in {source}: expected {expected_scope!r}, got {scope!r}."
        )

    manifest_model_key = str(manifest.get("model_key", "")).strip()
    if not manifest_model_key:
        raise ValueError(f"Bundle manifest.json in {source} is missing 'model_key'.")
    if model_key is not None and model_key != manifest_model_key:
        raise ValueError(
            f"Model key mismatch: --model={model_key!r} does not match "
            f"manifest model_key={manifest_model_key!r}."
        )

    model_spec = get_model_spec(model_key or manifest_model_key)
    manifest_dims = int(manifest.get("dimensions", -1))
    if manifest_dims != model_spec.dimensions:
        raise ValueError(
            f"Dimension mismatch in {source}: manifest has {manifest_dims}, "
            f"model {model_spec.key!r} expects {model_spec.dimensions}."
        )
    for field in ("quantization", "runtime"):
        if field in manifest and manifest[field] != getattr(model_spec, field):
            raise ValueError(
                f"Model {field} mismatch in {source}: manifest has {manifest[field]!r}, "
                f"model {model_spec.key!r} expects {getattr(model_spec, field)!r}."
            )

    records = [
        json.loads(line)
        for line in records_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    expected_count = int(manifest.get("count", -1))
    if len(records) != expected_count:
        raise ValueError(
            f"Record count mismatch in {source}: manifest expects {expected_count}, "
            f"found {len(records)} rows in records.jsonl."
        )
    _validate_records(records, scope=scope, source_label=str(source))
    _check_vectors_f32(
        vectors_bytes,
        expected_count=expected_count,
        expected_dimensions=model_spec.dimensions,
        check_unit_norm=False,
    )
    return model_spec, scope, manifest, records, vectors_bytes


def load_embedding_bundle(
    source: Path | str,
    *,
    model_key: str | None = None,
    expected_scope: str | None = None,
) -> tuple[EmbeddingModelSpec, str, dict[str, Any], list[dict[str, Any]], bytes | list[list[float]]]:
    """Load and validate a ``.zip`` bundle, extracted directory, or ``.jsonl[.gz]`` file."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Embedding import path not found: {path}")

    required = ("manifest.json", "records.jsonl", "vectors.f32")
    if path.is_dir():
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            raise ValueError(
                f"Bundle directory {path} is missing required files: {', '.join(missing)}"
            )
        return _parse_bundle_payload(
            (path / "manifest.json").read_bytes(),
            (path / "records.jsonl").read_bytes(),
            (path / "vectors.f32").read_bytes(),
            source=path,
            model_key=model_key,
            expected_scope=expected_scope,
        )

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            missing = sorted(set(required) - set(zf.namelist()))
            if missing:
                raise ValueError(
                    f"Zip bundle {path} is missing required files: {', '.join(missing)}"
                )
            return _parse_bundle_payload(
                zf.read("manifest.json"),
                zf.read("records.jsonl"),
                zf.read("vectors.f32"),
                source=path,
                model_key=model_key,
                expected_scope=expected_scope,
            )

    if model_key is None:
        raise ValueError("--model is required when importing from a .jsonl or .jsonl.gz file.")
    model_spec = get_model_spec(model_key)
    records: list[dict[str, Any]] = []
    vectors: list[list[float]] = []
    with _open_text_maybe_gz(path, "rt") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            vectors.append([float(x) for x in item.pop("embedding")])
            records.append(item)

    scope = "patent" if records and "source_hash" in records[0] and "file_name" in records[0] else "definition"
    if expected_scope is not None and scope != expected_scope:
        raise ValueError(
            f"JSONL scope mismatch in {path}: expected {expected_scope!r}, got {scope!r}."
        )
    _validate_records(records, scope=scope, source_label=str(path))
    manifest = {
        "format": BUNDLE_FORMAT,
        "scope": scope,
        "model_key": model_spec.key,
        "dimensions": model_spec.dimensions,
        "count": len(records),
    }
    return model_spec, scope, manifest, records, vectors


def encode_exported_texts_to_bundle(
    input_path: Path | str,
    *,
    model_key: str,
    output_zip: Path | str,
    device: str | None = None,
    batch_size: int | None = None,
    token: str | None = None,
    base_url: str | None = None,
    embedder: BaseEmbedder | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Encode an exported ``.jsonl[.gz]`` text file into a validated ``.zip`` bundle."""
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Exported texts file not found: {source}")

    with _open_text_maybe_gz(source, "rt") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"No records found in {source}.")

    scope = "patent" if "source_hash" in records[0] and "file_name" in records[0] else "definition"
    _validate_records(records, scope=scope, source_label=str(source))

    spec = get_model_spec(model_key)
    active = embedder or create_embedder(
        spec.key,
        base_url=base_url,
        device=device,
        token=token,
    )
    eff_batch = batch_size or spec.default_batch_size
    if eff_batch <= 0:
        raise ValueError(f"batch_size must be positive, got {eff_batch}.")

    texts = [str(r["embedded_text"]) for r in records]
    labels = [
        f"{r['file_name']}:{r['representation_name']}"
        if scope == "patent"
        else f"def:{r['definition_id']}:{r['representation_name']}"
        for r in records
    ]
    started = time.perf_counter()
    try:
        if isinstance(active, OllamaEmbedder):
            active.check_available()
        trunc_warnings = audit_token_lengths(texts, active, labels=labels)
        if show_progress and trunc_warnings:
            print(
                f"[{spec.key}] WARNING: {len(trunc_warnings)} text(s) exceed "
                f"max_tokens={spec.max_tokens}.",
                flush=True,
            )

        vectors: list[list[float]] = []
        indices: Sequence[int] = range(0, len(texts), eff_batch)
        if show_progress:
            try:
                from tqdm.auto import tqdm  # type: ignore[import-not-found]
            except ImportError:
                pass
            else:
                indices = tqdm(indices, desc=spec.key, unit="batch")  # type: ignore[assignment]

        for start in indices:
            batch_texts = texts[start : start + eff_batch]
            vectors.extend(active.embed_documents(batch_texts, batch_size=eff_batch))
    finally:
        active.unload()

    elapsed = time.perf_counter() - started
    out_path, manifest = write_embedding_bundle(
        output_zip,
        model_spec=spec,
        records=records,
        vectors=vectors,
        scope=scope,
        truncation_warnings=trunc_warnings,
        elapsed_seconds=elapsed,
    )
    if show_progress:
        print(
            f"[{spec.key}] Wrote {out_path} ({len(records)} vectors, {spec.dimensions}d, "
            f"norm=[{manifest['norm_min']}, {manifest['norm_max']}]) in {elapsed:.2f}s",
            flush=True,
        )
    return manifest


def package_colab_runtime(repo_root: Path | str, output_zip: Path | str) -> Path:
    """Package only non-confidential shared Python modules for Google Colab execution."""
    root = Path(repo_root)
    target = Path(output_zip)
    target.parent.mkdir(parents=True, exist_ok=True)

    missing = [rel for rel in RUNTIME_PACKAGE_FILES if not (root / rel).is_file()]
    if missing:
        raise FileNotFoundError("Missing runtime files: " + ", ".join(missing))

    tmp_zip = target.with_suffix(target.suffix + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for init_rel in RUNTIME_SYNTHETIC_INITS:
            existing = root / init_rel
            zf.writestr(init_rel, existing.read_bytes() if existing.is_file() else b"")
        for rel in RUNTIME_PACKAGE_FILES:
            zf.writestr(rel, (root / rel).read_bytes())
    tmp_zip.replace(target)
    return target
