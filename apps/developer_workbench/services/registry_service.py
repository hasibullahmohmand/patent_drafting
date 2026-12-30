"""Dynamic database registry loader and secret-safe system status checks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from packages.models.embeddings.config import (
    load_embedding_config,
    validate_embedding_endpoint_url,
)
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS, create_embedding_provider
from packages.models.llms.base import load_llm_config
from packages.models.rerankers.config import (
    load_reranker_config,
    validate_reranker_endpoint_url,
)
from packages.models.rerankers.factory import create_reranker_provider
from packages.rag.database.connection import check_database_health, get_connection, load_env
from packages.rag.database.repositories import (
    fetch_embedding_coverage,
    fetch_patent_embedding_coverage,
    fetch_table_counts,
)

STATUS_CACHE_PATH = Path("evaluations/developer_workbench/cache/system_status.json")


def resolve_corpus_snapshot_hash(
    *,
    dsn: str | None = None,
    env_file: Path | str = ".env",
) -> tuple[str, bool]:
    """Compute a lightweight read-only corpus fingerprint.

    Returns ``(hash_hex16, True)`` when verified against PostgreSQL, or
    ``("unverified", False)`` when PostgreSQL cannot be queried.
    """
    try:
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                counts = fetch_table_counts(cur)
                cur.execute(
                    """
                    SELECT
                        (SELECT COALESCE(MAX(id), 0) FROM patents),
                        (SELECT COALESCE(MAX(id), 0) FROM patent_elements),
                        (SELECT COALESCE(MAX(id), 0) FROM element_definitions),
                        (SELECT COALESCE(MAX(id), 0) FROM patent_embeddings),
                        (SELECT COALESCE(MAX(id), 0) FROM definition_embeddings);
                    """
                )
                max_ids = [int(x) for x in (cur.fetchone() or (0, 0, 0, 0, 0))]
                pat_cov = fetch_patent_embedding_coverage(cur)
                def_cov = fetch_embedding_coverage(cur)
    except Exception:
        return "unverified", False

    active_combos = [
        (c["model_id"], c["representation_id"], c["vector_count"])
        for c in (list(pat_cov) + list(def_cov))
    ]
    payload = {
        "counts": counts,
        "max_ids": max_ids,
        "active_combos": sorted(active_combos),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return digest, True


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_db_url(raw_url: str | None) -> str:
    if not raw_url:
        return "not configured"
    try:
        parsed = urlparse(raw_url)
        user = parsed.username or ""
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        db = parsed.path or ""
        auth = f"{user}:***@" if user else ""
        return f"{parsed.scheme}://{auth}{host}{port}{db}"
    except Exception:
        return "[REDACTED_DSN]"


def load_safe_env_summary(env_file: Path | str = ".env") -> dict[str, Any]:
    """Read `.env` configuration WITHOUT ever exposing secret keys or passwords."""
    load_env(env_file)
    db_url = os.environ.get("DATABASE_URL", "")
    emb_cfg = load_embedding_config(env_file=env_file, require_base_url=False)
    rer_cfg = load_reranker_config(env_file=env_file, require_base_url=False)
    llm_cfg = load_llm_config(env_file=env_file)
    provider_norm = (llm_cfg.provider or "").strip().lower()
    if provider_norm == "openrouter":
        api_key_env_var = "OPENROUTER_API_KEY"
        default_base_url_display = "https://openrouter.ai/api/v1 (OpenRouter)"
    else:
        api_key_env_var = "OPENAI_API_KEY"
        default_base_url_display = "default (OpenAI API)"
    api_key_set = bool(os.environ.get(api_key_env_var, "").strip())

    return {
        "database": {
            "configured": bool(db_url or os.environ.get("POSTGRES_DB")),
            "dsn_redacted": _redact_db_url(db_url) if db_url else "constructed from POSTGRES_*",
            "host": os.environ.get("POSTGRES_HOST", "127.0.0.1"),
            "port": os.environ.get("POSTGRES_PORT", "5432"),
            "db": os.environ.get("POSTGRES_DB", ""),
        },
        "embedding": {
            "provider": emb_cfg.provider,
            "api_base_url": emb_cfg.api_base_url or "not configured",
            "api_key_configured": bool(emb_cfg.api_key),
            "default_model": emb_cfg.default_model or "not set",
            "timeout_seconds": emb_cfg.timeout_seconds,
            "max_retries": emb_cfg.max_retries,
        },
        "reranker": rer_cfg.to_safe_dict(),
        "llm": {
            "provider": llm_cfg.provider or "not configured",
            "model": llm_cfg.model or "not configured",
            "reasoning_effort": llm_cfg.reasoning_effort or "default",
            "base_url": llm_cfg.base_url or default_base_url_display,
            "max_tokens": llm_cfg.max_tokens,
            "timeout_seconds": llm_cfg.timeout_seconds,
            "api_key_env_var": api_key_env_var,
            "api_key_configured": api_key_set,
        },
    }


def fetch_database_registry_snapshot(
    *,
    dsn: str | None = None,
    env_file: Path | str = ".env",
) -> dict[str, Any]:
    """Dynamically load counts, models, representations, 21 combos & duplicate audit."""
    health = check_database_health(dsn=dsn, env_file=env_file)
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            counts = fetch_table_counts(cur)
            cur.execute(
                """
                SELECT id, name, version, quantization, dimensions, runtime, description
                FROM embedding_models
                ORDER BY id ASC;
                """
            )
            models = [
                {
                    "id": int(r[0]),
                    "name": str(r[1]),
                    "version": str(r[2]),
                    "quantization": str(r[3]),
                    "dimensions": int(r[4]),
                    "runtime": str(r[5]),
                    "description": str(r[6]) if r[6] is not None else "",
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT id, name, version, scope, description, template
                FROM embedding_representations
                ORDER BY scope DESC, id ASC;
                """
            )
            representations = [
                {
                    "id": int(r[0]),
                    "name": str(r[1]),
                    "version": int(r[2]),
                    "scope": str(r[3]),
                    "description": str(r[4]) if r[4] is not None else "",
                    "template": str(r[5]),
                }
                for r in cur.fetchall()
            ]
            pat_cov = fetch_patent_embedding_coverage(cur)
            def_cov = fetch_embedding_coverage(cur)
            cur.execute(
                """
                SELECT patent_code, COUNT(*), ARRAY_AGG(id ORDER BY id)
                FROM patents
                GROUP BY patent_code
                HAVING COUNT(*) > 1
                ORDER BY COUNT(*) DESC, patent_code ASC;
                """
            )
            duplicate_codes = [
                {
                    "patent_code": str(r[0]),
                    "count": int(r[1]),
                    "patent_ids": [int(x) for x in r[2]],
                }
                for r in cur.fetchall()
            ]

    active_combos = [
        {**c, "scope": "patent"} for c in pat_cov
    ] + [
        {**c, "scope": "definition"} for c in def_cov
    ]
    total_vectors = int(counts.get("patent_embeddings", 0)) + int(counts.get("definition_embeddings", 0))
    snapshot_payload = {
        "counts": counts,
        "active_combos": [
            (c["model_id"], c["representation_id"], c["vector_count"])
            for c in active_combos
        ],
    }
    corpus_hash = hashlib.sha256(
        json.dumps(snapshot_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "checked_at": _utc_now_iso(),
        "status": "connected",
        "database": health.database,
        "server_version": health.server_version,
        "pgvector_version": health.pgvector_version,
        "tables": health.tables,
        "counts": counts,
        "total_vectors": total_vectors,
        "corpus_snapshot_hash": corpus_hash,
        "models": models,
        "representations": representations,
        "active_combinations": active_combos,
        "active_combination_count": len(active_combos),
        "active_model_keys": list(DEFAULT_PATENT_MODEL_KEYS),
        "duplicate_patent_codes": duplicate_codes,
    }


def load_cached_system_status(path: Path | str = STATUS_CACHE_PATH) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def refresh_system_status(
    *,
    env_file: Path | str = ".env",
    check_remote: bool = True,
    cache_path: Path | str = STATUS_CACHE_PATH,
) -> dict[str, Any]:
    """Explicitly check PostgreSQL and optional remote /health endpoints (no inference calls)."""
    env_summary = load_safe_env_summary(env_file=env_file)
    result: dict[str, Any] = {
        "checked_at": _utc_now_iso(),
        "env": env_summary,
        "postgres": {"status": "unknown"},
        "embedding_service": {"status": "not_checked"},
        "reranker_service": {"status": "not_checked"},
        "llm": {
            "status": "configured" if env_summary["llm"]["api_key_configured"] else "missing_api_key",
            "provider": env_summary["llm"]["provider"],
            "model": env_summary["llm"]["model"],
            "reasoning_effort": env_summary["llm"]["reasoning_effort"],
            "note": "No paid LLM call is executed during health checks.",
        },
    }

    try:
        pg_snap = fetch_database_registry_snapshot(env_file=env_file)
        result["postgres"] = pg_snap
    except Exception as exc:
        result["postgres"] = {
            "status": "disconnected",
            "error": f"{type(exc).__name__}: {exc}",
        }

    if check_remote:
        emb_cfg = load_embedding_config(env_file=env_file, require_base_url=False)
        if not emb_cfg.api_base_url:
            result["embedding_service"] = {
                "status": "not_configured",
                "message": "EMBEDDING_API_BASE_URL is empty.",
            }
        else:
            try:
                emb_provider = create_embedding_provider(emb_cfg)
                h = emb_provider.health_check()
                result["embedding_service"] = {
                    "status": "connected",
                    "service_status": h.status,
                    "device": h.device,
                    "gpu": h.gpu,
                    "latency_seconds": round(h.latency_seconds, 4),
                    "loaded_models": list(h.loaded_models.keys()),
                    "failed_models": h.failed_models,
                    "endpoint_url": h.endpoint_url,
                    "instance_fingerprint": {
                        "device": h.device,
                        "gpu": h.gpu,
                        "loaded_models": sorted(h.loaded_models.keys()),
                    },
                }
            except Exception as exc:
                result["embedding_service"] = {
                    "status": "disconnected",
                    "endpoint_url": emb_cfg.api_base_url,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        rer_cfg = load_reranker_config(env_file=env_file, require_base_url=False)
        if not rer_cfg.api_base_url:
            result["reranker_service"] = {
                "status": "not_configured",
                "message": "RERANKER_API_BASE_URL is empty.",
            }
        else:
            try:
                rer_provider = create_reranker_provider(rer_cfg)
                h = rer_provider.health_check()
                result["reranker_service"] = {
                    "status": "connected",
                    "service_status": h.status,
                    "model": h.model,
                    "model_revision": h.model_revision,
                    "precision": h.precision,
                    "max_length": h.max_length,
                    "loaded": h.loaded,
                    "device": h.device,
                    "gpu": h.gpu,
                    "latency_seconds": round(h.latency_seconds, 4),
                    "endpoint_url": h.endpoint_url,
                    "instance_fingerprint": {
                        "model": h.model,
                        "model_revision": h.model_revision or "unknown",
                        "precision": h.precision or "unknown",
                        "device": h.device,
                        "gpu": h.gpu,
                    },
                }
            except Exception as exc:
                result["reranker_service"] = {
                    "status": "disconnected",
                    "endpoint_url": rer_cfg.api_base_url,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    return result


def _upsert_env_keys(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update ONLY specified KEY=value entries (including commented lines) atomically."""
    if env_path.is_file():
        original_lines = env_path.read_text(encoding="utf-8").splitlines()
    else:
        original_lines = []

    remaining = set(updates.keys())
    new_lines: list[str] = []
    key_patterns = {
        key: re.compile(rf"^\s*#?\s*{re.escape(key)}\s*=")
        for key in updates
    }

    for line in original_lines:
        matched_key: str | None = None
        for key, pat in key_patterns.items():
            if pat.match(line):
                matched_key = key
                break
        if matched_key is not None and matched_key in remaining:
            new_lines.append(f"{matched_key}={updates[matched_key]}")
            remaining.remove(matched_key)
        else:
            new_lines.append(line)

    for key in updates:
        if key in remaining:
            new_lines.append(f"{key}={updates[key]}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(new_lines) + ("\n" if new_lines else "")
    tmp = env_path.with_suffix(env_path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(env_path)


def update_remote_endpoint_urls(
    *,
    embedding_url: str | None = None,
    reranker_url: str | None = None,
    persist_to_env: bool = False,
    env_file: Path | str = ".env",
) -> dict[str, Any]:
    """Validate and update remote embedding/reranker base URLs in memory and optionally `.env`."""
    updates: dict[str, str] = {}

    if embedding_url is not None:
        cleaned_emb = embedding_url.strip()
        validated_emb = validate_embedding_endpoint_url(cleaned_emb) if cleaned_emb else ""
        updates["EMBEDDING_API_BASE_URL"] = validated_emb

    if reranker_url is not None:
        cleaned_rer = reranker_url.strip()
        validated_rer = validate_reranker_endpoint_url(cleaned_rer) if cleaned_rer else ""
        updates["RERANKER_API_BASE_URL"] = validated_rer

    if not updates:
        return {
            "embedding_api_base_url": os.environ.get("EMBEDDING_API_BASE_URL", ""),
            "reranker_api_base_url": os.environ.get("RERANKER_API_BASE_URL", ""),
            "persisted_to_env": False,
        }

    if persist_to_env:
        _upsert_env_keys(Path(env_file), updates)

    for key, val in updates.items():
        os.environ[key] = val

    return {
        "embedding_api_base_url": os.environ.get("EMBEDDING_API_BASE_URL", ""),
        "reranker_api_base_url": os.environ.get("RERANKER_API_BASE_URL", ""),
        "persisted_to_env": bool(persist_to_env),
    }
