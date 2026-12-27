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

class RawSourceModel(DomainModel):
    """Base model preserving original source values."""

    model_config = ConfigDict(
        str_strip_whitespace=False,
        frozen=True,
        allow_inf_nan=False,
    )
