import pandas as pd
import pytest

from packages.rag.clean_data import COLUMNS, build, normalize, read_clean


def row(name, definition, document="P0001_a.xlsx", ref="2", position="(0, 0)"):
    return (ref, name, definition, position, "başlık", document, name)


@pytest.fixture
def excel(tmp_path):
    """Write rows to a small workbook, so tests do not need the real one."""

    def write(*rows, name="raw.xlsx"):
        path = tmp_path / name
        pd.DataFrame(rows, columns=list(COLUMNS)).to_excel(path, index=False)
        return path

    return write


def test_turkish_lowercase():
    assert normalize("  IŞIK  İticisi ") == "ışık iticisi"


def test_empty_definition_is_dropped(excel):
    table = build(excel(row("gövde", ""), row("mil", "dönen mil (2)")))
    assert table["name"].tolist() == ["mil"]


def test_repeat_in_one_document_is_merged_and_keeps_both_positions(excel):
    table = build(excel(row("mil", "dönen mil (2)"), row("Mil", "Dönen  mil (2)", position="(3, 1)")))
    assert len(table) == 1 and table["positions"][0] == "(0, 0); (3, 1)"


def test_same_definition_in_another_patent_is_kept(excel):
    table = build(excel(
        row("mil", "dönen mil (2)"),
        row("mil", "dönen mil (2)", "P0002_b.xlsx"), row("yay", "iten yay (3)", "P0002_b.xlsx"),
    ))
    assert table["patent"].tolist() == ["P0001", "P0002", "P0002"]
    assert table["group"].nunique() == 2


def test_document_entered_twice_with_other_letter_case_is_one_document(excel):
    table = build(excel(row("mil", "dönen mil (2)", "P0848_Kuyruk"), row("mil", "dönen mil (2)", "P0848_KUYRUK")))
    assert len(table) == 1


def test_identical_documents_with_different_codes_share_a_group(excel):
    table = build(excel(row("mil", "dönen mil (2)", "P0415_a"), row("mil", "dönen mil (2)", "P0848_b")))
    assert len(table) == 2 and table["group"].nunique() == 1


def test_uninformative_record_is_marked_not_deleted(excel):
    table = build(excel(row("gövde", "En az bir gövde (2)"), row("gövde", "yakıt taşıyan gövde (2)")))
    assert table["is_uninformative"].tolist() == [True, False]


def test_references_to_other_elements_are_listed(excel):
    table = build(excel(row("mil", "kol (3) ile gövde (4) arasında dönen mil (2)")))
    assert table["other_refs"][0] == "3, 4" and table["is_case_specific"][0]


def test_extra_workbook_adds_only_documents_without_a_project_code(excel):
    main = excel(row("mil", "dönen mil (2)"))
    extra = excel(row("sil_6", "hatalı satır", "P0001_a.xlsx"), row("yay", "iten yay (2)", "4193.xlsx"), name="extra.xlsx")
    table = build(main, extra)
    assert table["source"].tolist() == ["main", "extra"] and table["patent"].tolist() == ["P0001", "4193"]


def test_excel_row_leads_back_to_the_original(excel):
    table = build(excel(row("gövde", ""), row("mil", "dönen mil (2)")))
    assert table["excel_row"][0] == 3


def test_wrong_workbook_gives_a_clear_error(tmp_path):
    path = tmp_path / "wrong.xlsx"
    pd.DataFrame({"A": ["1"]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        build(path)


def test_table_is_the_same_after_saving_and_reading(excel, tmp_path):
    table = build(excel(row("ışık", "Bir ışık (2)"), row("mil", "dönen mil (3)", ref="3")))
    table.to_csv(tmp_path / "clean.csv", index=False, encoding="utf-8-sig")
    again = read_clean(tmp_path / "clean.csv")
    assert again["name"].tolist() == ["ışık", "mil"] and again["is_uninformative"].tolist() == [True, False]
