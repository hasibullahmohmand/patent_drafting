"""Tolerant JSON-object parsing for model outputs (code fences, trailing commas)."""

from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class ParseError(ValueError):
    """Model output could not be parsed into the expected JSON object."""


def parse_json_object(raw: str, required_keys: tuple[str, ...] = ()) -> dict:
    text = (raw or "").strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ParseError("no_json_object")
    candidate = text[start : end + 1]
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            data = json.loads(attempt)
            break
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        raise ParseError("invalid_json")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ParseError(f"schema_mismatch: missing {missing}")
    return data
