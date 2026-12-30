"""Minimal reader for the ignored local ``.env`` file (no third-party dependency).

Values are returned to the caller only; they are never logged, printed or stored in traces.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


def read_env_file(path: Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def get_secret(name: str, path: Path = DEFAULT_ENV_FILE) -> str | None:
    """Value from the ``.env`` file first, then the process environment."""
    return read_env_file(path).get(name) or os.environ.get(name) or None
