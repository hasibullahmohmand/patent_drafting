"""The claim plan of the model, its wording, and the rules that stay in code."""

import pytest

from packages.agents.claim_planning import (
    ClaimMaterial,
    ClaimPlanLLMOutput,
    plan_problems,
    plan_to_strategy,
    wording_problems,
)
from packages.documents.parsing import SourceSpan
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ClaimDraft,
    ModularClaimAssembler,
    ProtectionStrategy,
    claim_reference,
    replace_module_text,
)
from packages.drafting.terminology import ApprovedTerms
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.validation.claim_validator import DeterministicClaimValidator

NAMES = {"g": ("gövde", "2"), "k": ("kapak", "3"), "y": ("yay", "4"), "p": ("pim", "")}
DEFINITIONS = {
    "g": "Kapağı (3) taşıyan bir gövde (2)",
    "k": "Gövde (2) üzerinde yer alan bir kapak (3)",
    "y": "Kapağı (3) kapalı tutan en az bir yay (4)",
    "p": "Yayı (4) gövdeye (2) bağlayan en az bir pim",
}
SPANS = tuple(
    SourceSpan(span_id=f"r:{n}", source_id="r", text=t, excerpt_sha256="0" * 64)
    for n, t in enumerate(
        (
            "Yay (4) kapağı (3) kapalı tutar.",
            "Yay 5 mm çapındadır.",
            "Yay yerine mıknatıs kullanılabilir.",
        )
    )
)


def _snapshot() -> TechnicalKnowledgeSnapshot:
    evidence = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="r", original_location="v1|r:0"),
        excerpt=SPANS[0].text,
    )
    return TechnicalKnowledgeSnapshot(
        project_key="X",
        title="Kapak düzeneği",
        version_number=1,
        approved_by="uzman",
        elements=tuple(
            UniversalElement(
                element_id=i,
                canonical_name=name,
                reference_numbers=(number,) if number else (),
                technical_function="Kapağı tutar.",
                status=EpistemicStatus.VERIFIED,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                expert_decision=ExpertDecisionStatus.APPROVED,
                freshness=FreshnessStatus.CURRENT,
                evidence=(evidence,),
            )
            for i, (name, number) in NAMES.items()
        ),
        propositions=(),
    )


TERMS = ApprovedTerms({i: n for i, (n, _) in NAMES.items()}, definitions=DEFINITIONS)


def _material() -> ClaimMaterial:
    return ClaimMaterial(_snapshot(), terms=TERMS, documents=SPANS)


def _claim(claim_id: str, *elements: str, **more) -> dict:
    base = {
        "claim_id": claim_id,
        "title": f"Konu {claim_id}",
        "independent": claim_id == "C1",
        "parent_ids": [] if claim_id == "C1" else ["C1"],
        "characterizing_element_ids": elements,
        "features": [{"text": "Yay kapağı kapalı tutar", "span_ids": ["P1"]}],
    }
    return base | more


def _plan(*claims: dict, **more) -> ClaimPlanLLMOutput:
    return ClaimPlanLLMOutput.model_validate(
        {"subject_name": "Bir kapak düzeneği", "claims": claims, **more}, strict=False
    )


FIRST = _claim("C1", "E03", base_element_ids=["E01", "E02"])


def _strategy(plan: ClaimPlanLLMOutput) -> ProtectionStrategy:
    proposed, _notes = plan_to_strategy(plan, _material())
    assert proposed is not None
    return ProtectionStrategy(
        project_key="X",
        analysis_version=1,
        targets=proposed.targets,
        status="approved",
        approved_by="uzman",
    )


def _draft(strategy: ProtectionStrategy) -> ClaimDraft:
    return ModularClaimAssembler().assemble(
        snapshot=_snapshot(), strategy=strategy, terminology_map=TERMS
    )


def _rules(draft: ClaimDraft, strategy: ProtectionStrategy) -> dict[str, str]:
    report = DeterministicClaimValidator().validate(
        draft=draft, snapshot=_snapshot(), strategy=strategy, approved_terms=TERMS
    )
    return {i.rule_id: i.severity for i in report.issues}


@pytest.mark.parametrize(
    ("number", "parents", "words"),
    [
        (2, (1,), "istem 1'deki gibi"),
        (9, (3,), "istem 3'teki gibi"),
        (12, (10,), "istem 10'daki gibi"),
        (3, (1, 2), "yukarıdaki istemlerden herhangi birindeki gibi"),
        (9, (1, 6), "istem 1 veya istem 6'daki gibi"),
        (9, (2, 3, 4), "istem 2 ila istem 4'teki gibi"),
        (9, (1, 3, 5), "istem 1, istem 3 veya istem 5'teki gibi"),
    ],
)
def test_reference_to_parent_claims(number, parents, words):
    assert claim_reference(number, parents) == words


def test_first_claim_holds_the_working_whole_and_the_rest_hangs_below_it():
    strategy = _strategy(
        _plan(
            FIRST,
            _claim("C2", "E04"),
            _claim("C3", "E03", features=[{"text": "5 mm çapındadır", "span_ids": ["P2"]}]),
        )
    )
    draft = _draft(strategy)
    assert [c.assembled_text for c in draft.claims] == [
        "1. Kapağı (3) taşıyan bir gövde (2), gövde (2) üzerinde yer alan bir kapak (3) içeren, "
        "kapağı (3) kapalı tutan en az bir yay (4) ile karakterize edilen bir kapak düzeneği.",
        "2. Yayı (4) gövdeye (2) bağlayan en az bir pim ile karakterize edilen "
        "istem 1'deki gibi bir kapak düzeneği.",
        "3. “5 mm çapındadır” özelliğine sahip yay (4) ile karakterize edilen "
        "istem 1'deki gibi bir kapak düzeneği.",
    ]
    assert _rules(draft, strategy) == {}


def test_broken_plans_are_named_and_repaired_claims_only_are_used():
    alternative = {"alternative_group": "tutucu"}
    plan = _plan(
        FIRST,
        _claim("C2", "E04", **alternative),
        _claim("C3", "E03", parent_ids=["C2"], **alternative),
        _claim("C4", "E99"),
        _claim("C5", "E04", features=[{"text": "Altından yapılmıştır", "span_ids": ["P77"]}]),
        _claim("C6", "E04", parent_ids=["C9"]),
    )
    problems = " ".join(plan_problems(plan, _material()))
    for words in ("kardeş istem", "E99", "Altından yapılmıştır", "C9"):
        assert words in problems
    proposed, notes = plan_to_strategy(plan, _material())
    assert proposed is not None
    assert [t.target_id for t in proposed.targets] == ["plan-C1", "plan-C2"]
    assert any("Altından" in n for n in notes)
    assert not plan_problems(_plan(FIRST), _material())
    single = _plan(_claim("C1", "E03"))
    assert "tek parçadan" in " ".join(plan_problems(single, _material()))


def test_an_element_that_no_claim_uses_is_told_to_the_expert():
    _proposed, notes = plan_to_strategy(
        _plan(FIRST, left_out=[{"element_id": "E04", "reason": "sıradan parça"}]), _material()
    )
    assert notes == ("Hiçbir istemde yok: pim (sıradan parça)",)


def test_wording_of_the_model_has_to_keep_the_plan():
    material = _material()
    targets = {t.target_id: t for t in _strategy(_plan(FIRST, _claim("C2", "E03"))).targets}
    first, second = targets["plan-C1"], targets["plan-C2"]
    good = "bir gövde [E01], bir kapak [E02] içeren, kapağı [E02] tutan en az bir yay [E03]"
    assert wording_problems(good, first, targets, material) == []
    assert material.render(good).endswith("tutan en az bir yay (4)")
    for text, words in (
        ("gövdeye [E01] pimle [E04] bağlı yay [E03]", "tanıtılmayan unsur: pim"),
        ("7 mm çapında yay [E03]", "olmayan sayı: 7"),
        ("5 mm çapında kapak [E02]", "anılmayan unsur: yay"),
        ("kapağı tutan yay [E03] ile karakterize edilen", "hukuki kalıp"),
        ("tercihen çelik yay [E03]", "tercihen"),
    ):
        assert words in " ".join(wording_problems(text, second, targets, material)), text
    assert wording_problems("5 mm çapında yay [E03]", second, targets, material) == []


def test_new_words_of_the_model_warn_and_new_words_of_the_expert_stop():
    strategy = _strategy(_plan(FIRST, _claim("C2", "E03")))
    draft = _draft(strategy)
    module = draft.claims[1].modules[0]

    def _worded(text: str, *, generated: bool, start: ClaimDraft = draft) -> ClaimDraft:
        return replace_module_text(
            start,
            claim_id=draft.claims[1].claim_id,
            module_id=module.module_id,
            new_text=text,
            title="Kapak düzeneği",
            generated=generated,
        )

    drafted = _worded("eksenel sıkışan yay (4)", generated=True)
    assert _rules(drafted, strategy) == {"WORDING_NOT_IN_SOURCES": "warning"}
    edited = _worded("eksenel sıkışan titanyum yay (4)", generated=False, start=drafted)
    assert _rules(edited, strategy)["UNSUPPORTED_MODULE_TECHNICAL_FEATURE"] == "error"
    unknown = _worded("pimi (9) iten yay (4)", generated=True)
    assert _rules(unknown, strategy)["UNSUPPORTED_NUMERIC_VALUE_OR_UNIT"] == "error"


def test_a_part_must_be_introduced_before_it_is_used():
    strategy = _strategy(_plan(_claim("C1", "E03", base_element_ids=["E01"]), _claim("C2", "E03")))
    assert _rules(_draft(strategy), strategy) == {"ELEMENT_NOT_INTRODUCED": "warning"}
