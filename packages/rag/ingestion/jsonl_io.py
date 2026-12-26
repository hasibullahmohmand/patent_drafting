"""UTF-8 JSON Lines reading and writing for domain models.

Why this module exists
----------------------
JSONL is diff-friendly, streamable and easy to load into later indexing jobs. Output is
deterministic (fixed field order, ``\\n`` line endings, Turkish characters unescaped) so that
repeated runs over the same input are byte-identical. Files are written to a temporary path
and then renamed, so an interrupted run never leaves a half-written output.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(dumps(record.model_dump(mode="json")) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def read_jsonl(path: Path, model: type[ModelT]) -> list[ModelT]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [model.model_validate_json(line) for line in handle if line.strip()]


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
