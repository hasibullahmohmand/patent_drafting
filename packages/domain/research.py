"""Research-report decisions are expert evidence, never model patentability judgments."""

from pydantic import Field, model_validator

from packages.domain.schemas import Schema


class ResearchFeature(Schema):
    number: int = Field(ge=1, le=99)
    text: str = Field(min_length=1)
    novelty: bool | None = None
    inventive_step: bool | None = None
    is_new: bool | None = None  # compatibility with older saved projects
    verdict: str = ""
    documents: list[str] = Field(default_factory=list)
    combination: list[int] = Field(default_factory=list)
    review_required: bool = False
    conflicts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def compatibility(self):
        if self.novelty is not None or self.inventive_step is not None:
            self.is_new = combined_decision(self.novelty, self.inventive_step)
        elif self.is_new is True:
            self.novelty = self.inventive_step = True
        elif self.is_new is False:
            # Old False meant either no novelty or novelty without an inventive step.
            self.review_required = True
        return self


def combined_decision(novelty: bool | None, inventive_step: bool | None) -> bool | None:
    if novelty is False or inventive_step is False:
        return False
    return True if novelty is True and inventive_step is True else None


def feature_role(item: dict) -> str:
    feature = ResearchFeature(**item)
    if feature.review_required or feature.combination:
        return ""
    if feature.novelty is True and feature.inventive_step is True:
        return "new"
    if feature.novelty is True and feature.inventive_step is False:
        return "dependent"
    if feature.novelty is False:
        return "known"
    return ""
