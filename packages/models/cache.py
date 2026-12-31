"""On-disk cache for model responses (production runs and demos; keyed by everything that shapes output).

A hit returns the stored text and metadata, so a rerun of the same step with the same model, prompt
version, inputs and generation parameters costs nothing. The cache lives under ``data/cache/`` (ignored).
Entries never contain credentials.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from models.env import REPO_ROOT

DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache" / "llm"


class ResponseCache:
    def __init__(self, directory: Path = DEFAULT_CACHE_DIR, *, enabled: bool = True):
        self.dir = Path(directory)
        self.enabled = enabled

    @staticmethod
    def key(**parts) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> dict | None:
        p = self.dir / f"{key}.json"
        if not self.enabled or not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{key}.json").write_text(json.dumps({**value, "cached_at": time.time()}, ensure_ascii=False), encoding="utf-8")
