"""Explicit expert evidence and resolutions for a particular reviewed draft."""

from typing import Literal
from pydantic import Field
from packages.domain.schemas import Schema


class EvidenceNote(Schema):
    text: str = Field(min_length=10, max_length=10000)
    source: str = Field(min_length=3, max_length=500)
    kind: Literal["current_invention", "prior_art"] = "current_invention"


class ReviewResolution(Schema):
    issue_id: str = Field(min_length=1, max_length=100)
    evidence: str = Field(default="", max_length=10000)  # optional; if given, it must be in the source
    reason: str = Field(min_length=10, max_length=2000)


class SpecificationSection(Schema):
    title: str = Field(min_length=1, max_length=200)
    paragraphs: list[str] = Field(min_length=1, max_length=200)
    warnings: list[str] = Field(default_factory=list)
