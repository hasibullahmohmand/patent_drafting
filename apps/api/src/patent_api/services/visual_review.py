"""Human review of visual element associations, stored separately from model predictions.

Decisions go to ``data/runs/live/<session_id>/visual_review.json`` (git-ignored). Model predictions in the workflow
state are never modified; the UI shows both side by side.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from patent_api.config import LIVE_DIR

router = APIRouter()
_LOCK = threading.Lock()
_SESSION_RE = re.compile(r"^live_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}$")
BASE_DIR = LIVE_DIR  # monkeypatched in tests


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    coordinate_system: str = "image_pixels_top_left_origin"

    @field_validator("x2")
    @classmethod
    def _x(cls, v, info):
        if v <= info.data.get("x1", v - 1):
            raise ValueError("x2 must be greater than x1")
        return v

    @field_validator("y2")
    @classmethod
    def _y(cls, v, info):
        if v <= info.data.get("y1", v - 1):
            raise ValueError("y2 must be greater than y1")
        return v


class Decision(BaseModel):
    element_id: str = Field(min_length=1, max_length=40)
    image_id: str = Field(min_length=1, max_length=300)
    action: Literal["confirm", "reject", "reassign", "draw"]
    reassign_to: str | None = Field(default=None, max_length=40)
    box: Box | None = None
    reviewer: str = Field(min_length=1, max_length=120)
    note: str = Field(default="", max_length=500)


def _dir(session_id: str):
    if not _SESSION_RE.match(session_id):
        raise HTTPException(422, "invalid session id")
    d = BASE_DIR / session_id
    if not d.is_dir():
        raise HTTPException(404, "session not found")
    return d


def _load(d) -> list[dict]:
    f = d / "visual_review.json"
    return json.loads(f.read_text(encoding="utf-8")).get("decisions", []) if f.exists() else []


@router.get("/api/sessions/{session_id}/visual-review")
def get_review(session_id: str) -> dict:
    return {"session_id": session_id, "label": "human_review_separate_from_model_predictions", "decisions": _load(_dir(session_id))}


@router.post("/api/sessions/{session_id}/visual-review")
def add_review(session_id: str, decision: Decision) -> dict:
    if decision.action == "draw" and decision.box is None:
        raise HTTPException(400, "draw requires a box")
    if decision.action == "reassign" and not decision.reassign_to:
        raise HTTPException(400, "reassign requires reassign_to")
    d = _dir(session_id)
    with _LOCK:
        decisions = _load(d)
        row = {**decision.model_dump(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "human_review"}
        decisions.append(row)
        (d / "visual_review.json").write_text(json.dumps({"decisions": decisions}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"saved": row, "count": len(decisions)}
