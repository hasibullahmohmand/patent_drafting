"""Regression tests for terminology refinement (element_naming.v2): historical names need functional equivalence.

Observed failure (live run 2026-12-31, synthetic:P9102): "metal braket" was suggested for "menteşe". The texts below are
the synthetic definitions from evaluation.benchmarks.synthetic_cases; model outputs are hand-written fixtures that
reproduce each situation (these are unit tests of the validation logic, not model-quality results).
"""

from agents import element_naming as NM

HINGE = {"id": "E1", "name": "menteşe", "ref": "10", "term": "menteşe", "evidence": "kanadı gövdeye döner şekilde bağlayan bir menteşe (10)"}
SPRING = {"id": "E3", "name": "yay elemanı", "ref": "12", "term": "yay elemanı", "evidence": "mandalı kilitli konuma iten bir yay elemanı (12)"}
ACC_EN = {"id": "E4", "name": "accelerometer", "ref": "4", "term": "accelerometer", "evidence": "an accelerometer (4) measuring the acceleration of the plate"}
TEXT = "Mekanizma; kanadı gövdeye döner şekilde bağlayan bir menteşe (10) ve mandalı kilitli konuma iten bir yay elemanı (12) içermektedir."
HITS = {
    "E1": [{"definition_id": "sdef_013", "element_name": "menteşe", "text": "İki parçayı birbirine göre bir eksen etrafında dönebilecek şekilde bağlayan eleman."},
           {"definition_id": "sdef_014", "element_name": "mafsal", "text": "Bağladığı parçalar arasında dönme hareketine izin veren bağlantı elemanı."},
           {"definition_id": "sdef_028", "element_name": "metal braket", "text": "Ekipmanı gövdeye sabitleyen metal destek parçası."}],
    "E3": [{"definition_id": "sdef_017", "element_name": "yay elemanı", "text": "Gövdenin (2) içine yerleştirilen, 0,8 mm tel çapında çelik helisel yay."}],
    "E4": [{"definition_id": "sdef_011", "element_name": "ivmeölçer", "text": "Bağlı olduğu yapının ivmesini ölçerek elektrik sinyaline dönüştüren sensör."}],
}


def eq(cur, cobj, hist, hobj, relation="synonym", same=True):
    return {"current_action": cur, "current_object": cobj, "historical_action": hist, "historical_object": hobj, "relation": relation, "same_function": same}


def run(element, alts, prior_art=(), suggestions=()):
    parsed = {"names": [{"element_id": element["id"], "alternatives": alts}], "additional_suggestions": list(suggestions)}
    naming, issues = NM.normalize(parsed, [element], HITS, TEXT, prior_art=list(prior_art))
    return naming["names"][element["id"]], naming, issues


def names(entry):
    return [a["name"] for a in entry["alternatives"]]


def test_correct_synonym_is_accepted_with_evidence():
    e, _, issues = run(HINGE, [{"name": "mafsal", "basis": "historical", "sources": ["sdef_014"], "reason": "dönme bağlantısı",
                                "equivalence": eq("döner şekilde bağlayan", "kanadı gövdeye", "dönme hareketine izin veren", "parçalar arasında")}])
    assert names(e) == ["mafsal"] and e["alternatives"][0]["basis"] == "historical" and e["alternatives"][0]["sources"] == ["sdef_014"]
    assert e["alternatives"][0]["equivalence_check"] == "model_judgement+grounded_action_overlap" and not issues
    assert e["original_name"] == "menteşe" and e["ref"] == "10" and e["evidence"] == HINGE["evidence"]  # originals preserved


def test_cross_lingual_synonym_is_accepted_but_labelled_model_only():
    e, _, issues = run(ACC_EN, [{"name": "ivmeölçer", "basis": "historical", "sources": ["sdef_011"], "reason": "translation",
                                 "equivalence": eq("measuring the acceleration", "plate", "ivmesini ölçerek", "yapının", "translation")}])
    assert names(e) == ["ivmeölçer"] and not issues
    assert e["alternatives"][0]["equivalence_check"] == "model_judgement_only:cross_lingual_no_lexical_confirmation"


def test_same_name_different_function_keeps_name_without_historical_provenance():
    # historical "yay elemanı" (sdef_017) is a placed helical spring; the cited text says nothing about pushing the latch
    e, _, issues = run(SPRING, [{"name": "yay elemanı", "basis": "historical", "sources": ["sdef_017"], "reason": "aynı ad",
                                 "equivalence": eq("iten", "mandalı kilitli konuma", "yerleştirilen", "gövdenin içine")}])
    assert e["alternatives"][0]["basis"] == "source_name" and e["alternatives"][0]["sources"] == []
    assert e["rejected"][0]["rejection"] == "actions_differ" and "E3:historical_name_rejected:yay elemanı:actions_differ" in issues


def test_incorrect_retrieved_alternative_metal_braket_is_rejected():
    alt = {"name": "metal braket", "basis": "historical", "sources": ["sdef_028"], "reason": "gövdeye bağlar",
           "equivalence": eq("bağlayan", "kanadı gövdeye", "sabitleyen", "ekipmanı gövdeye")}
    e, _, issues = run(HINGE, [alt])
    assert "metal braket" not in names(e) and e["rejected"][0]["rejection"] == "actions_differ"
    assert names(e) == ["menteşe"] and e["alternatives"][0]["basis"] == "source_name"  # falls back to the document's name
    # P9102 lists "metal braket" as prior art: rejected for that reason first, whatever the model claims
    e, _, issues = run(HINGE, [alt], prior_art=["metal braket", "kauçuk takoz"])
    assert e["rejected"][0]["rejection"] == "prior_art_component"


def test_model_declared_not_equivalent_or_missing_statement_is_rejected():
    e, _, _ = run(HINGE, [{"name": "metal braket", "basis": "historical", "sources": ["sdef_028"], "reason": "x",
                           "equivalence": eq("bağlayan", "kanadı", "sabitleyen", "ekipmanı", "not_equivalent", False)},
                          {"name": "mafsal", "basis": "historical", "sources": ["sdef_014"], "reason": "no statement"}])
    assert {r["rejection"] for r in e["rejected"]} == {"model_declared_not_equivalent:not_equivalent", "equivalence_not_stated"}


def test_ungrounded_function_statements_are_rejected():
    e, _, _ = run(HINGE, [{"name": "mafsal", "basis": "historical", "sources": ["sdef_014"], "reason": "x",
                           "equivalence": eq("titreşimi sönümleyen", "kanadı", "dönme hareketine izin veren", "parçalar")}])
    assert e["rejected"][0]["rejection"] == "current_action_not_in_evidence"
    e, _, _ = run(HINGE, [{"name": "mafsal", "basis": "historical", "sources": ["sdef_014"], "reason": "x",
                           "equivalence": eq("döner şekilde bağlayan", "kanadı", "kilitli konumda tutan", "mandal")}])
    assert e["rejected"][0]["rejection"] == "historical_action_not_in_cited_definition"


def test_original_name_generated_when_no_historical_equivalent():
    e, _, issues = run(HINGE, [{"name": "kanat menteşesi", "basis": "original", "sources": [], "reason": "işleve göre yeni ad"}])
    assert e["alternatives"] == [{"name": "kanat menteşesi", "basis": "original", "sources": [], "source_terms": [], "reason": "işleve göre yeni ad"}]


def test_unsupported_additional_elements_stay_separate():
    e, naming, _ = run(HINGE, [{"name": "kanat menteşesi", "basis": "original", "sources": [], "reason": "x"}],
                       suggestions=[{"name": "aktüatör", "reason": "uzaktan açma", "evidence": None},
                                    {"name": "yay elemanı", "reason": "metinde ipucu", "evidence": "iten bir yay elemanı (12)"}])
    assert "aktüatör" not in names(e)
    extra = naming["additional_suggestions"]
    assert [x["status"] for x in extra] == ["requires_evidence_not_approved"] * 2
    assert extra[0]["evidence_verbatim"] is False and extra[1]["evidence_verbatim"] is True


def test_at_most_three_alternatives():
    alts = [{"name": f"ad {i}", "basis": "original", "sources": [], "reason": ""} for i in range(5)]
    e, _, issues = run(HINGE, alts)
    assert len(e["alternatives"]) == 3 and "E1:more_than_three_names" in issues
