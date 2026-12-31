"""Fixed output formats shared by every agent (structured output)."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    """Base rule: an agent may not add fields that we did not define."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TechnicalElement(Schema):
    """One part of the invention, e.g. a body, a shaft or a sensor."""

    name: str = Field(min_length=1, description="Element name exactly as written in the report")
    function: str = Field(description="What the element does in this invention")
    relations: list[str] = Field(default_factory=list, description="How it connects to other elements")
    evidence: str = Field(min_length=1, description="Sentence from the report that supports this")
    role: Literal["", "known", "new", "dependent"] = Field(
        default="", description="Decision of the expert: known, defended in claim 1, or alternative in a dependent claim"
    )
    report_numbers: list[int] = Field(default_factory=list, description="Research features explicitly linked by the expert")
    text_name: str = Field(default="", description="Name in the document, if the patent uses another one")


class ElementList(Schema):
    """Output of the invention analysis agent."""

    elements: list[TechnicalElement] = Field(min_length=1)


class DefinitionSuggestion(Schema):
    """One possible definition for an element."""

    text: str = Field(min_length=1)
    source_ids: list[str] = Field(
        default_factory=list, description="IDs of the corporate records this text is based on"
    )

    @property
    def has_corporate_source(self) -> bool:
        return bool(self.source_ids)


class DefinitionSuggestions(Schema):
    """Output of the definition agent: exactly three options for the expert."""

    element_name: str = Field(min_length=1)
    suggestions: list[DefinitionSuggestion] = Field(min_length=3, max_length=3)


class Claim(Schema):
    """One patent claim. An independent claim depends on nothing."""

    number: int = Field(ge=1)
    depends_on: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_dependency(self) -> "Claim":
        if self.depends_on is not None and self.depends_on >= self.number:
            raise ValueError("a claim can only depend on an earlier claim")
        return self


class IssueType(str, Enum):
    UNSUPPORTED_FEATURE = "unsupported_feature"
    INCONSISTENT_TERM = "inconsistent_term"
    WRONG_REFERENCE = "wrong_reference"
    NOT_ONE_SENTENCE = "not_one_sentence"


class Issue(Schema):
    """One problem found by the critic."""

    type: IssueType
    quote: str = Field(min_length=1, description="The exact problematic words")
    explanation: str


class CriticReport(Schema):
    """Output of the critic agent. No issues means the draft is approved."""

    issues: list[Issue] = Field(default_factory=list)

    @property
    def approved(self) -> bool:
        return not self.issues
