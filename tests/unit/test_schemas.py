import pytest
from pydantic import ValidationError

from packages.domain.schemas import (
    Claim,
    CriticReport,
    DefinitionSuggestion,
    DefinitionSuggestions,
    Issue,
    IssueType,
    TechnicalElement,
)


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        TechnicalElement(name="gövde", function="taşır", evidence="Gövde taşır.", color="mavi")


def test_exactly_three_suggestions_are_required():
    option = DefinitionSuggestion(text="Bir gövde", source_ids=["P0056-1"])
    assert len(DefinitionSuggestions(element_name="gövde", suggestions=[option] * 3).suggestions) == 3
    with pytest.raises(ValidationError):
        DefinitionSuggestions(element_name="gövde", suggestions=[option] * 2)


def test_suggestion_without_source_is_visible():
    assert not DefinitionSuggestion(text="Bir gövde").has_corporate_source


def test_claim_can_only_depend_on_an_earlier_claim():
    assert Claim(number=2, depends_on=1, text="İstem 1'e uygun bir mekanizma.").depends_on == 1
    with pytest.raises(ValidationError):
        Claim(number=2, depends_on=2, text="İstem 2'ye uygun bir mekanizma.")


def test_critic_approves_only_without_issues():
    issue = Issue(type=IssueType.INCONSISTENT_TERM, quote="şase", explanation="Terim gövde olmalı")
    assert CriticReport().approved
    assert not CriticReport(issues=[issue]).approved
