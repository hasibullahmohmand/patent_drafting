"""Stage-level persistent cache store with URL-independence and revision safety."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from packages.rag.search.reranking import RerankerScoreCache

DEFAULT_CACHE_ROOT = Path("evaluations/developer_workbench/cache")
DEFAULT_PHASE34_BGE_CACHE_CANDIDATES: tuple[Path, ...] = (
    Path("evaluations/retrieval/phase_3_4/cross_encoder_v1/.cache/bge_scores.json"),
    Path("evaluations/retrieval/phase_3_4/cross_encoder_v1/.cache/reranker_scores_cache.json"),
)
_EXCLUDED_KEY_FIELDS = frozenset(
    {"api_base_url", "base_url", "endpoint_url", "api_key", "token", "password", "dsn"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_UNVERIFIED_CORPUS_HASHES = frozenset({"", "unknown", "unverified", "none"})


def is_verified_corpus_hash(corpus_snapshot_hash: str | None) -> bool:
    """Return True only when a non-empty, verified corpus fingerprint is provided."""
    if not corpus_snapshot_hash:
        return False
    return corpus_snapshot_hash.strip().lower() not in _UNVERIFIED_CORPUS_HASHES


def _strip_volatile_fields(obj: Any) -> Any:
    """Remove Cloudflare tunnel URLs and secrets before computing cache keys."""
    if isinstance(obj, Mapping):
        return {
            str(k): _strip_volatile_fields(v)
            for k, v in obj.items()
            if str(k).lower() not in _EXCLUDED_KEY_FIELDS
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_volatile_fields(x) for x in obj]
    return obj


def compute_stage_cache_key(stage: str, payload: Mapping[str, Any]) -> str:
    """Compute a canonical SHA-256 cache key independent of endpoint URLs/secrets."""
    clean = {"stage": str(stage), "payload": _strip_volatile_fields(dict(payload))}
    canonical = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_query_vector_cache_key(
    *,
    model_key: str,
    model_identity: str,
    model_revision: str | None,
    formatted_query_text: str,
    instruction: str | None = None,
) -> str:
    """Key query vectors independently of candidate_representation, top_k, and scope."""
    return compute_stage_cache_key(
        "query_vector",
        {
            "model_key": model_key,
            "model_identity": model_identity,
            "model_revision": model_revision or "unknown",
            "formatted_query_text": formatted_query_text,
            "instruction": instruction or "",
        },
    )


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class CacheLookupResult:
    """Structured result of checking the persistent workbench cache."""

    status: str  # HIT | MISS | UNKNOWN_REVISION_MISMATCH
    cache_key: str
    entry_path: str | None = None
    original_timestamp: str | None = None
    config_snapshot: dict[str, Any] | None = None
    payload: Any | None = None
    reason: str | None = None


class WorkbenchCacheStore:
    """Persistent stage-level cache under gitignored ``evaluations/developer_workbench/cache``."""

    def __init__(self, root_dir: Path | str = DEFAULT_CACHE_ROOT) -> None:
        self.root_dir = Path(root_dir)
        self.query_vectors_path = self.root_dir / "query_vectors" / "index.json"
        self.bge_cache_path = self.root_dir / "bge_scores.json"
        self.bge_cache = RerankerScoreCache(self.bge_cache_path)

    def _entry_path(self, stage: str, cache_key: str) -> Path:
        safe_stage = "".join(c if (c.isalnum() or c in "_-") else "_" for c in stage)
        return self.root_dir / safe_stage / f"{cache_key}.json"

    def _check_revision_compatibility(
        self,
        cached_entry: Mapping[str, Any],
        *,
        model_revision: str | None,
        instance_fingerprint: Mapping[str, Any] | None,
    ) -> tuple[bool, str | None]:
        cached_rev = str(cached_entry.get("model_revision") or "unknown")
        active_rev = str(model_revision or "unknown")
        if cached_rev == "unknown" or active_rev == "unknown":
            cached_fp = cached_entry.get("instance_fingerprint")
            if cached_fp and instance_fingerprint:
                # Ignore endpoint URLs when comparing model instance fingerprints.
                c_clean = _strip_volatile_fields(cached_fp)
                a_clean = _strip_volatile_fields(instance_fingerprint)
                if c_clean != a_clean:
                    return (
                        False,
                        "Model revision is unknown and server instance fingerprint changed "
                        f"(cached={c_clean}, active={a_clean}). Refusing silent cache reuse.",
                    )
        return True, None

    def check_stage(
        self,
        stage: str,
        payload: Mapping[str, Any],
        *,
        model_revision: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> CacheLookupResult:
        """Inspect whether a compatible cached result exists without modifying disk."""
        key = compute_stage_cache_key(stage, payload)
        path = self._entry_path(stage, key)
        if not path.is_file():
            return CacheLookupResult(status="MISS", cache_key=key, entry_path=str(path))

        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return CacheLookupResult(
                status="MISS",
                cache_key=key,
                entry_path=str(path),
                reason=f"Corrupt cache entry ignored: {exc}",
            )

        compat, reason = self._check_revision_compatibility(
            doc,
            model_revision=model_revision,
            instance_fingerprint=instance_fingerprint,
        )
        if not compat:
            return CacheLookupResult(
                status="UNKNOWN_REVISION_MISMATCH",
                cache_key=key,
                entry_path=str(path),
                original_timestamp=doc.get("saved_at"),
                config_snapshot=doc.get("config_snapshot"),
                reason=reason,
            )

        return CacheLookupResult(
            status="HIT",
            cache_key=key,
            entry_path=str(path),
            original_timestamp=doc.get("saved_at"),
            config_snapshot=doc.get("config_snapshot"),
            payload=doc.get("result"),
        )

    def save_stage(
        self,
        stage: str,
        payload: Mapping[str, Any],
        result: Any,
        *,
        model_revision: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> str:
        """Atomically persist a stage result with its sanitized config and timestamp."""
        key = compute_stage_cache_key(stage, payload)
        path = self._entry_path(stage, key)
        doc = {
            "schema_version": "workbench_cache_v1",
            "stage": stage,
            "cache_key": key,
            "saved_at": _utc_now_iso(),
            "model_revision": model_revision or "unknown",
            "instance_fingerprint": _strip_volatile_fields(dict(instance_fingerprint or {})),
            "config_snapshot": _strip_volatile_fields(dict(payload)),
            "result": result,
        }
        _write_json_atomic(path, doc)
        return key

    def _load_vector_index(self) -> dict[str, Any]:
        if not self.query_vectors_path.is_file():
            return {"schema_version": "workbench_vec_cache_v1", "entries": {}}
        try:
            loaded = json.loads(self.query_vectors_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                return loaded
        except Exception:
            pass
        return {"schema_version": "workbench_vec_cache_v1", "entries": {}}

    def get_query_vector(
        self,
        *,
        model_key: str,
        model_identity: str,
        model_revision: str | None,
        formatted_query_text: str,
        instruction: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> CacheLookupResult:
        """Look up a reusable query embedding vector across candidate representations."""
        key = compute_query_vector_cache_key(
            model_key=model_key,
            model_identity=model_identity,
            model_revision=model_revision,
            formatted_query_text=formatted_query_text,
            instruction=instruction,
        )
        index = self._load_vector_index()
        entry = index["entries"].get(key)
        if not entry:
            return CacheLookupResult(status="MISS", cache_key=key, entry_path=str(self.query_vectors_path))

        compat, reason = self._check_revision_compatibility(
            entry,
            model_revision=model_revision,
            instance_fingerprint=instance_fingerprint,
        )
        if not compat:
            return CacheLookupResult(
                status="UNKNOWN_REVISION_MISMATCH",
                cache_key=key,
                entry_path=str(self.query_vectors_path),
                original_timestamp=entry.get("saved_at"),
                reason=reason,
            )

        return CacheLookupResult(
            status="HIT",
            cache_key=key,
            entry_path=str(self.query_vectors_path),
            original_timestamp=entry.get("saved_at"),
            config_snapshot=entry.get("meta"),
            payload=entry.get("vector"),
        )

    def save_query_vector(
        self,
        *,
        model_key: str,
        model_identity: str,
        model_revision: str | None,
        formatted_query_text: str,
        vector: list[float],
        instruction: str | None = None,
        instance_fingerprint: Mapping[str, Any] | None = None,
    ) -> str:
        """Save a query embedding vector for reuse across candidate representations."""
        key = compute_query_vector_cache_key(
            model_key=model_key,
            model_identity=model_identity,
            model_revision=model_revision,
            formatted_query_text=formatted_query_text,
            instruction=instruction,
        )
        index = self._load_vector_index()
        index["entries"][key] = {
            "saved_at": _utc_now_iso(),
            "model_revision": model_revision or "unknown",
            "instance_fingerprint": _strip_volatile_fields(dict(instance_fingerprint or {})),
            "meta": {
                "model_key": model_key,
                "model_identity": model_identity,
                "dimensions": len(vector),
                "formatted_query_preview": formatted_query_text[:160],
            },
            "vector": [float(x) for x in vector],
        }
        _write_json_atomic(self.query_vectors_path, index)
        return key

    def list_stage_entries(self, stage: str) -> list[dict[str, Any]]:
        """Return lightweight metadata for all saved entries in a cache stage."""
        safe_stage = "".join(c if (c.isalnum() or c in "_-") else "_" for c in stage)
        stage_dir = self.root_dir / safe_stage
        if not stage_dir.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(stage_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "cache_key": doc.get("cache_key", path.stem),
                        "saved_at": doc.get("saved_at"),
                        "model_revision": doc.get("model_revision"),
                        "config_snapshot": doc.get("config_snapshot", {}),
                        "path": str(path),
                    }
                )
            except Exception:
                continue
        return entries

    def load_by_path(self, path: Path | str) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def summary_stats(self) -> dict[str, Any]:
        vec_idx = self._load_vector_index()
        stages = {}
        if self.root_dir.is_dir():
            for child in sorted(self.root_dir.iterdir()):
                if child.is_dir() and child.name != "query_vectors":
                    stages[child.name] = len(list(child.glob("*.json")))
        return {
            "root_dir": str(self.root_dir),
            "query_vector_entries": len(vec_idx["entries"]),
            "bge_score_entries": len(self.bge_cache),
            "stage_entries": stages,
        }
