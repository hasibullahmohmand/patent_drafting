import json
from collections import Counter

import pytest

from domain.provenance import ExclusionStatus
from evaluation.data_quality import build_quality_report, load_outputs
from evaluation.integrity import check_referential_integrity
from rag.ingestion.cli import main as cli_main
from rag.ingestion.excel_reader import file_sha256
from rag.ingestion.pipeline import run_ingestion
from tests.conftest import DOC_A, DOC_B, DOC_C, GOVDE_DEF_1, GOVDE_DEF_2, HEADER, WHITESPACE_DEF, write_workbook


@pytest.fixture
def ingested(synthetic_xlsx, tmp_path):
    result = run_ingestion(synthetic_xlsx, tmp_path / "out")
    return result.knowledge_base, tmp_path / "out"


def _element(kb, file_name, reference):
    doc = next(d for d in kb.documents if d.source_file_name == file_name)
    return next(e for e in kb.elements if e.document_id == doc.document_id and e.reference == reference)


def test_record_accounting(ingested):
    kb, _ = ingested
    statuses = Counter(r.status for r in kb.excluded)
    assert len(kb.definitions) == 7
    assert statuses == {ExclusionStatus.DUPLICATE: 2, ExclusionStatus.INVALID: 2, ExclusionStatus.EMPTY: 1}
    rows = sorted([d.provenance.row_number for d in kb.definitions] + [r.row_number for r in kb.excluded])
    assert rows == list(range(2, 14))


def test_multiple_distinct_definitions_for_one_element(ingested):
    kb, _ = ingested
    govde = _element(kb, DOC_A, "10")
    assert govde.distinct_definition_count == 2
    assert govde.reference_raw_values == ("10", 10)
    assert govde.name_variants_raw == ("gövde", "Gövde")
    texts = {d.definition_text for d in kb.definitions if d.element_id == govde.element_id}
    assert texts == {GOVDE_DEF_1, GOVDE_DEF_2}


def test_identical_names_in_different_patents_stay_separate(ingested):
    kb, _ = ingested
    a, c = _element(kb, DOC_A, "10"), _element(kb, DOC_C, "10")
    assert a.name_normalized == c.name_normalized == "gövde"
    assert a.element_id != c.element_id and a.document_id != c.document_id


def test_documents_and_parent_codes(ingested):
    kb, _ = ingested
    docs = {d.source_file_name: d for d in kb.documents}
    assert set(docs) == {DOC_A, DOC_B, DOC_C}
    assert docs[DOC_A].parent_project_code == docs[DOC_B].parent_project_code == "P9001"
    assert (docs[DOC_A].document_part, docs[DOC_B].document_part) == ("1", "2")
    assert docs[DOC_A].document_id != docs[DOC_B].document_id
    assert docs[DOC_C].parent_project_code == "P9002" and docs[DOC_C].source_file_stem == DOC_C


def test_exact_duplicates_are_excluded_with_provenance(ingested):
    kb, _ = ingested
    kept = next(d for d in kb.definitions if d.provenance.row_number == 2)
    assert kept.provenance.duplicate_row_numbers == (4, 12)
    dups = [r for r in kb.excluded if r.status is ExclusionStatus.DUPLICATE]
    assert {r.duplicate_of_definition_id for r in dups} == {kept.definition_id}
    assert dups[0].raw_values["Tanım"] == GOVDE_DEF_1


def test_missing_and_empty_values(ingested):
    kb, _ = ingested
    by_row = {r.row_number: r for r in kb.excluded}
    assert by_row[7].status is ExclusionStatus.EMPTY
    assert by_row[8].reasons == ("missing_required_field:definition",)
    assert by_row[9].reasons == ("missing_required_field:definition",)
    sensor = next(d for d in kb.definitions if d.provenance.row_number == 13)
    assert sensor.cooccurring_elements == () and sensor.cooccurring_elements_raw is None
    assert "missing_optional_field:cooccurring_elements" in sensor.quality_flags
    assert "unparsed_source_position" in sensor.quality_flags
    assert sensor.source_position.raw == "konum bilinmiyor" and sensor.source_position.components is None


def test_original_definition_text_is_preserved(ingested):
    kb, _ = ingested
    d = next(d for d in kb.definitions if d.provenance.row_number == 6)
    assert d.definition_text == WHITESPACE_DEF
    assert d.definition_text_normalized == "Gövdeye (10) bağlı bir kanat (II)"
    assert "irregular_whitespace:definition" in d.quality_flags


def test_definition_carries_retrieval_context(ingested):
    kb, _ = ingested
    d = next(d for d in kb.definitions if d.provenance.row_number == 5)
    assert d.element_name_raw == "İç Işık Ünitesi" and d.element_name_normalized == "iç ışık ünitesi"
    assert d.patent_title == "Bir İnsansız Hava Aracı"
    assert d.parent_project_code == "P9001" and d.source_file_name == DOC_A
    assert d.cooccurring_elements == ("gövde", "kanat", "iç ışık ünitesi", "İtki ünitesi")
    assert d.source_position.components == (3, 0)
    assert d.provenance.workbook == "sentetik_unsurlar.xlsx" and d.provenance.sheet == "Sheet1"


def test_jsonl_outputs_are_valid_utf8(ingested):
    kb, out = ingested
    expected = {"patents.jsonl": 3, "elements.jsonl": 6, "definitions.jsonl": 7, "excluded_records.jsonl": 5}
    for name, count in expected.items():
        raw = (out / name).read_bytes()
        assert b"\r\n" not in raw
        lines = raw.decode("utf-8").splitlines()
        assert len(lines) == count
        for line in lines:
            json.loads(line)
    assert "İnsansız" in (out / "patents.jsonl").read_text(encoding="utf-8")  # not \u-escaped
    documents, elements, definitions, excluded = load_outputs(out)
    assert len(documents) == 3 and len(definitions) == 7


def test_referential_integrity_passes_and_detects_tampering(ingested):
    kb, out = ingested
    documents, elements, definitions, excluded = load_outputs(out)
    assert check_referential_integrity(documents, elements, definitions, excluded)["passed"]

    broken = [definitions[0].model_copy(update={"document_id": "doc_missing"}), *definitions[1:]]
    result = check_referential_integrity(documents, elements, broken, excluded)
    assert not result["passed"]
    assert result["checks"]["definition_document_exists"]["violations"] == 1


def test_quality_report(ingested):
    kb, out = ingested
    report = build_quality_report(kb.source, *load_outputs(out))
    acc = report["record_accounting"]
    assert acc["all_records_accounted_for"]
    assert (acc["total_data_rows"], acc["empty_rows"], acc["invalid_rows"]) == (12, 1, 2)
    assert (acc["duplicate_rows_excluded"], acc["accepted_definitions"], acc["valid_rows"]) == (2, 7, 9)
    assert report["missing_fields"]["missing_definitions"] == 2
    ent = report["entities"]
    assert ent["unique_source_documents"] == 3 and ent["unique_parent_project_codes"] == 2
    assert ent["unique_document_element_groups"] == 6
    assert ent["elements_with_multiple_distinct_definitions"] == 1
    assert ent["unique_raw_element_names"] == 6  # gövde, Gövde, İç Işık Ünitesi, kanat, menteşe, sensör
    assert ent["unique_normalized_element_names"] == 5
    assert ent["normalized_element_names_in_multiple_documents"] == 1
    assert report["referential_integrity"]["passed"]


def test_repeated_runs_are_byte_identical(synthetic_xlsx, tmp_path):
    run_ingestion(synthetic_xlsx, tmp_path / "run1")
    run_ingestion(synthetic_xlsx, tmp_path / "run2")
    for name in ("patents.jsonl", "elements.jsonl", "definitions.jsonl", "excluded_records.jsonl"):
        assert (tmp_path / "run1" / name).read_bytes() == (tmp_path / "run2" / name).read_bytes()


def test_input_workbook_is_not_modified(synthetic_xlsx, tmp_path):
    before = file_sha256(synthetic_xlsx)
    run_ingestion(synthetic_xlsx, tmp_path / "out")
    assert file_sha256(synthetic_xlsx) == before


def test_cli_end_to_end(synthetic_xlsx, tmp_path):
    out = tmp_path / "cli_out"
    assert cli_main(["--input", str(synthetic_xlsx), "--output-dir", str(out)]) == 0
    report = json.loads((out / "data_quality_report.json").read_text(encoding="utf-8"))
    assert report["record_accounting"]["all_records_accounted_for"]
    assert report["input"]["workbook_file_name"] == "sentetik_unsurlar.xlsx"
    assert str(tmp_path) not in json.dumps(report)  # no local paths leaked


def test_cli_rejects_invalid_schema(tmp_path):
    bad = write_workbook(tmp_path / "bad.xlsx", [], header=HEADER[:3])
    assert cli_main(["--input", str(bad), "--output-dir", str(tmp_path / "o")]) == 2
