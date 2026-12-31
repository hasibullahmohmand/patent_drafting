"""Validation logic of visual evidence (no fabricated detections) and of the stage judge (evidence-checked scores).

Unit tests of the validation code with hand-written model responses; they are not model-quality results.
"""

from agents import visual_evidence as VE
from evaluation import stage_judge as SJ

FIG = {"figure_id": "Şekil 1", "page": 2, "width": 900, "height": 620,
       "ocr": {"lines": [{"text": "10", "box": [[260, 212], [288, 212], [288, 238], [260, 238]]},
                         {"text": "11", "box": [[312, 292], [338, 292], [338, 318], [312, 318]]}]}}


def test_bbox_is_highlighted_only_when_ocr_confirms_it():
    det = VE.validate({"labels": [{"label": "10", "component": "menteşe", "bbox": [258, 210, 290, 240]},
                                  {"label": "11", "component": "kilit mandalı", "bbox": [600, 500, 640, 540]},
                                  {"label": "14", "component": "aktüatör", "bbox": [10, 10, 30, 30]},
                                  {"label": "12", "component": None, "bbox": [800, 600, 1200, 900]}]}, FIG)
    by = {d["label"]: d for d in det}
    assert by["10"]["status"] == "ocr_confirmed" and by["10"]["highlight"] and by["10"]["validated_bbox"] == [260, 212, 288, 238]
    assert by["11"]["status"] == "label_ocr_confirmed_bbox_mismatch" and not by["11"]["highlight"] and by["11"]["validated_bbox"] is None
    assert by["14"]["status"] == "model_only" and not by["14"]["highlight"]  # label not visible to OCR: never highlighted
    assert by["12"]["bbox_in_image"] is False and not by["12"]["highlight"]


def test_visual_labels_link_to_elements_by_reference_numeral_only():
    det = VE.validate({"labels": [{"label": "(10)", "component": "x", "bbox": None}]}, FIG)
    links = VE.link_to_elements([{"id": "E1", "ref": "10"}, {"id": "E2", "ref": "13"}], det)
    assert [d["label"] for d in links["E1"]] == ["10"] and links["E2"] == []


STATE = {"analysis": {"invention_text": "Mekanizma; kanadı gövdeye döner şekilde bağlayan bir menteşe (10) içermektedir."},
         "extraction": {"excluded_prior_art": ["hidrolik piston"]},
         "selected_definitions": [{"id": "E1", "term": "menteşe", "ref": "10", "definition": "Kanadı gövdeye döner şekilde bağlayan menteşe."}],
         "claims": [{"no": 1, "type": "independent", "depends_on": None, "text": "Mekanizma olup, özelliği; bir menteşe (10) içermesidir."}]}


def test_judge_scores_need_verbatim_evidence_and_missing_stages_are_not_evaluated():
    ref, cand = SJ.stage_inputs("claims", STATE)
    parsed = {"criteria": [{"criterion_id": "supported", "score": 2, "evidence": ["bir menteşe (10)"], "explanation": "in source"},
                           {"criterion_id": "form", "score": 2, "evidence": ["invented quote"], "explanation": "x"},
                           {"criterion_id": "claim_relationships", "score": 5, "evidence": ["bir menteşe (10)"], "explanation": "x"}],
              "errors": [{"type": "x", "description": "y", "evidence": "hidrolik piston"}], "uncertainty": "medium", "verdict": "acceptable"}
    v = SJ.validate(parsed, SJ.RUBRICS["claims"], ref, cand)
    assert v["scores"]["supported"]["valid"] and v["scores"]["form"]["invalid_reason"] == "evidence_not_verbatim"
    assert v["scores"]["claim_relationships"]["invalid_reason"] == "bad_score" and v["scores"]["no_prior_art_or_historical"]["invalid_reason"] == "missing"
    assert v["mean_valid_score"] == 2 and v["valid_criteria"] == 1 and v["errors"][0]["evidence_verbatim"] and v["verdict"] == "acceptable"
    assert SJ.stage_inputs("specification", STATE) is None  # not run -> "not evaluated", never a score
    rec = SJ.evaluate_stage(None, "judge/x", "specification", STATE, data_classification="synthetic")
    assert rec["status"] == "not_evaluated" and "scores" not in rec


def test_judge_does_not_modify_the_state():
    import copy
    import json

    class Msg:
        content = json.dumps({"criteria": [], "verdict": "needs_revision", "uncertainty": "high"})
        response_metadata, usage_metadata = {}, {}

    before = copy.deepcopy(STATE)
    rec = SJ.evaluate_stage(None, "judge/x", "claims", STATE, data_classification="synthetic", invoke=lambda *a, **k: Msg())
    assert STATE == before and rec["status"] == "evaluated" and rec["system_prompt"] == SJ.SYSTEM_PROMPT and "REFERENCE EVIDENCE" in rec["user_prompt"]
