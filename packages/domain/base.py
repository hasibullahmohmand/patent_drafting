"""Base models shared by the patent drafting domain."""

from pydantic import BaseModel, ConfigDict


class DomainModel(BaseModel):
    """Base class for validated domain data models."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
        str_strip_whitespace=True,
    )
