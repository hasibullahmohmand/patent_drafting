"""Paths and switches of the local API. All data stays under the repository's ignored ``data/`` directory."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA = REPO_ROOT / "data"
DEMO_DIR = DATA / "demo"
LIVE_DIR = DATA / "runs" / "live"
UPLOAD_DIR = DATA / "uploads"
EXPERIMENTS = DATA / "experiments"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def external_calls_enabled() -> bool:
    return os.environ.get("ARIES_ALLOW_EXTERNAL_CALLS") == "1"


def dense_enabled() -> bool:
    return os.environ.get("ARIES_DISABLE_DENSE") != "1"
