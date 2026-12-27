"""Element extraction agent, output parsing, extraction metrics and reference building (synthetic)."""

from pathlib import Path

from agents.element_suggestions import ElementExtractor, ExtractionRequest, build_messages, parse_model_json
from domain.elements import ExtractedElement, ReferenceElement
from evaluation.benchmarks.pilot_cases import build_reference_elements
from evaluation.extraction_metrics import ReferenceAnnotation, evaluate_case


class FakeGenerator:
    config = {"model_id": "fake"}

    def __init__(self, output):
        self.output = output
        self.calls = []

    def generate(self, system, user, images, max_new_tokens):
        self.calls.append((system, user, images))
        return self.output, {"output_tokens": 5}


REQ = ExtractionRequest("synthetic:P9999", "B", "cdoc_1", "invention_disclosure_form", "Gövde (10) ve conta (12).", (Path("x.png"),))


def test_parse_model_json_variants():
    assert parse_model_json('```json\n{"elements": [], }\n```')[0] == {"elements": []}
    assert parse_model_json("Sure! {\"elements\": [{\"name\": \"conta\"}]} thanks")[0]["elements"][0]["name"] == "conta"
    assert parse_model_json("no json here") == (None, "no_json_object")
    assert parse_model_json('{"elements": "x"}') == (None, "schema_mismatch")


def test_prompt_contains_scientific_constraints():
    system, user = build_messages(REQ)
    for phrase in ("CURRENT invention", "prior-art", "Do not invent", "verbatim evidence", "explicitly written", "valid JSON"):
        assert phrase in system
    assert "1 image(s)" in user and "Gövde (10)" in user


def test_extractor_parses_elements():
    gen = FakeGenerator('{"elements": [{"name": "Conta", "reference": "12", "type": "physical", "evidence": "conta (12)", "source": "text"},'
                        '{"name": "kontrol", "reference": null, "type": "functional", "evidence": "x", "source": "text"}],'
                        '"research_features": [], "excluded_prior_art_elements": []}')
    res = ElementExtractor(gen, run_id="test").extract(REQ)
    assert res.parse_error is None and [e.name for e in res.elements] == ["Conta", "kontrol"]
    assert res.elements[0].source_local_reference == "12" and res.elements[1].source_local_reference is None
    assert res.elements[1].element_type == "functional" and gen.calls[0][2] == [Path("x.png")]


def _ref(rid, patent, excel=(), aliases=()):
    return ReferenceElement(reference_element_id=rid, case_id="c", project_code="P9999", patent_name=patent,
                            patent_reference=None, excel_names=tuple(excel), normalized_name=patent.lower(),
                            accepted_aliases=tuple(aliases), match_status="matched_name")


def _pred(name):
    return ExtractedElement(extracted_element_id=name, case_id="c", run_id="r", condition="A", name=name, element_type="physical")


def test_evaluate_case_tiers_and_unresolved():
    refs = [_ref("r1", "Conta"), _ref("r2", "Ana mahfaza", aliases=("gövde",)), _ref("r3", "Pompa"), _ref("r4", "Kelepçe tutucu")]
    preds = [_pred("conta"), _pred("Gövde"), _pred("CONTA"), _pred("kelepçe"), _pred("yay")]
    res = evaluate_case(preds, refs, manual={("c", "yay"): "no_match"})
    assert res["matched_by_tier"] == {"exact": 1, "alias": 1, "manual": 0}
    assert res["duplicates"] == 1 and res["unresolved"] == 1 and res["unresolved_with_candidate"] == 1
    assert res["strict"]["precision"] == 0.5 and res["strict"]["recall"] == 0.5
    assert res["optimistic_bound"]["recall"] == 0.75 and res["references_verified"] is False
    res2 = evaluate_case(preds, refs, annotations={"r4": ReferenceAnnotation("accept", None, ("kelepçe",))})
    assert res2["matched"] == 3


def test_reference_elements_from_patent_list_and_excel():
    case_data = {
        "documents": [{"document_id": "d1", "case_id": "davinci:P9999", "role": "final_patent", "file_type": "pdf",
                       "processed": True, "archive_relative_path": "a.pdf"}],
        "blocks": [{"document_id": "d1", "block_id": "b1", "order": 0, "administrative": False, "page_number": 3,
                    "text": "parçalar numaralandırılmış olup karşılıkları aşağıda verilmiştir.\n1. Gövde\n2. Conta\n3. Yay\n"
                            "Buluşun detaylı açıklamasında gövde ve conta ve yay ve conta tekrar tekrar anlatılmaktadır ki bu satır uzundur."}],
    }
    kb = [
        {"element_id": "e1", "document_id": "k1", "parent_project_code": "P9999", "name": "gövde", "name_normalized": "gövde", "reference": "1", "definition_ids": ["x1"]},
        {"element_id": "e2", "document_id": "k1", "parent_project_code": "P9999", "name": "sızdırmaz halka", "name_normalized": "sızdırmaz halka", "reference": "2", "definition_ids": ["x2"]},
        {"element_id": "e3", "document_id": "k1", "parent_project_code": "P9999", "name": "kapak", "name_normalized": "kapak", "reference": "9", "definition_ids": ["x3"]},
    ]
    refs = {r.patent_name or r.excel_names[0]: r for r in build_reference_elements(case_data, kb)}
    assert refs["Gövde"].match_status == "matched_name"
    assert refs["Conta"].match_status == "reference_match_name_differs" and "ambiguous_mapping_review" in refs["Conta"].flags
    assert refs["Yay"].match_status == "patent_only"
    assert refs["kapak"].match_status == "excel_only" and "not_in_final_patent_reference_list" in refs["kapak"].flags
    assert all(r.verification_status.value == "auto_generated_unverified" for r in refs.values())
