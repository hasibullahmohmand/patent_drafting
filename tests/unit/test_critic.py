import pytest
from langchain_core.runnables import RunnableLambda

from packages.agents.critic import (
    SupportCheck,
    check_one_sentence,
    check_references,
    ends_with_term,
    review_claims,
    review_definition,
)
from packages.domain.schemas import Claim, IssueType

REFERENCES = {"2": "gövde", "3": "kilit pimi", "4": "yatak"}


class FakeCritic:
    def __init__(self, *answers):
        self.answers = list(answers)

    def with_structured_output(self, schema, include_raw):
        return RunnableLambda(lambda _: {"parsed": self.answers.pop(0)})


def found(*quotes):
    return SupportCheck(unsupported=[{"quote": q, "explanation": "buluşta yok"} for q in quotes])


@pytest.mark.parametrize("text", ["bir kilit pimi", "kilit pimine", "bu kilit piminin"])
def test_suffixes_do_not_change_the_term(text):
    assert ends_with_term(text, "kilit pimi")


@pytest.mark.parametrize(
    "text, term",
    [("işlemci birimleri", "işlemci birimi"), ("ikinci kısma", "ikinci kısım"), ("bağlantı kollarına", "bağlantı kolu"), ("flanş uzantılarına", "flanş uzantısı")],
)
def test_plural_and_vowel_loss_do_not_change_the_term(text, term):
    assert ends_with_term(text, term)


def test_abbreviation_is_not_a_reference():
    assert check_references("kapı dizisi (FPGA) içeren gövde (2)", REFERENCES) == []


def test_softened_consonant_is_the_same_word():
    assert ends_with_term("mili taşıyan yatağın", "yatak")


def test_correct_references_give_no_issue():
    assert check_references("Gövdeye (2) giren kilit pimini (3) taşıyan yatağı (4)", REFERENCES) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("bir şase (2)", IssueType.INCONSISTENT_TERM),
        ("bir gövde (3)", IssueType.WRONG_REFERENCE),
        ("bir gövde (9)", IssueType.WRONG_REFERENCE),
    ],
)
def test_reference_mistakes_are_found(text, expected):
    assert [issue.type for issue in check_references(text, REFERENCES)] == [expected]


def test_claim_must_be_one_sentence():
    assert check_one_sentence(Claim(number=1, text="Bir gövde (2) içeren mekanizma.")) == []
    assert check_one_sentence(Claim(number=1, text="Bir gövde (2) içerir. Pim (3) gövdededir."))


def test_unsupported_feature_is_reported():
    report = review_definition(FakeCritic(found("titanyum")), "titanyum gövde", "Gövde yük taşır.")
    assert not report.approved and report.issues[0].quote == "titanyum"


def test_quote_that_is_not_in_the_draft_is_ignored():
    assert review_definition(FakeCritic(found("çelik")), "yük taşıyan gövde", "Gövde yük taşır.").approved


def test_draft_is_not_approved_when_the_check_fails():
    with pytest.raises(ValueError):
        review_definition(FakeCritic(None, None), "gövde", "Gövde yük taşır.")


def test_claim_set_combines_all_checks():
    claims = [Claim(number=1, text="Bir şase (2) içeren mekanizma. Pim serttir.")]
    types = {issue.type for issue in review_claims(FakeCritic(found("serttir")), claims, REFERENCES, "...").issues}
    assert types == {IssueType.NOT_ONE_SENTENCE, IssueType.INCONSISTENT_TERM, IssueType.UNSUPPORTED_FEATURE}
