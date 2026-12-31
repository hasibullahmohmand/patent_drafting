"""Every part gets a reference numeral; the ones of the report stay."""

import pytest

from packages.knowledge.numerals import with_numerals
from packages.knowledge.representation import EpistemicStatus
from packages.tests.test_claim_planning import _snapshot


def _numbers(snapshot) -> dict[str, tuple[str, ...]]:
    return {e.element_id: e.reference_numbers for e in snapshot.elements}


def test_a_part_without_a_number_gets_the_next_free_one():
    given = with_numerals(_snapshot(), source_text="Şekildeki mavi parça (5) bilinmiyor.")
    assert _numbers(given) == {"g": ("2",), "k": ("3",), "y": ("4",), "p": ("6",)}
    assert with_numerals(given) == given


def test_the_expert_chooses_and_a_number_is_used_once():
    chosen = with_numerals(_snapshot(), chosen={"p": " (1a) ", "g": ""})
    assert _numbers(chosen) == {"g": ("5",), "k": ("3",), "y": ("4",), "p": ("1a",)}
    with pytest.raises(ValueError, match="kapak"):
        with_numerals(_snapshot(), chosen={"p": "3"})
    with pytest.raises(ValueError, match="olamaz"):
        with_numerals(_snapshot(), chosen={"p": "on beş"})


def test_letters_follow_their_number_and_doubtful_parts_wait():
    snapshot = _snapshot()
    elements = list(snapshot.elements)
    elements[2] = elements[2].model_copy(update={"reference_numbers": ("14b",)})
    elements.append(
        elements[3].model_copy(update={"element_id": "x", "status": EpistemicStatus.UNKNOWN})
    )
    given = with_numerals(snapshot.model_copy(update={"elements": tuple(elements)}))
    assert _numbers(given)["p"] == ("15",) and _numbers(given)["x"] == ()
