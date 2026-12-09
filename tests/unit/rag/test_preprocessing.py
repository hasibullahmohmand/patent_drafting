"""Unit tests for Turkish-aware validation and preprocessing of consolidated RAG data."""

from __future__ import annotations

import unittest

from packages.rag.ingestion.excel_loader import CORE_COLUMNS, WorkbookSheet
from packages.rag.ingestion.preprocessing import clean_sheet
from packages.rag.ingestion.validators import extract_patent_code, normalize_turkish


def _make_row(
    *,
    ref: str = "10",
    name: str = "gövde",
    definition: str = "Bir gövde (10)",
    konum: str = "(0, 0)",
    title: str = "Hava Aracı",
    file_name: str = "P0022_Bir Hava Aracı.xlsx",
    all_elements: str = "gövde, kanat",
) -> dict[str, str]:
    return {
        "Unsur Referansı": ref,
        "Unsur İsmi": name,
        "Tanım": definition,
        "Konum": konum,
        "Tarifname Başlığı": title,
        "File Name": file_name,
        "Tarifnamede Geçen Tüm Unsurlar": all_elements,
    }


def _make_sheet(rows: list[dict[str, str]]) -> WorkbookSheet:
    return WorkbookSheet(
        sheet_name="Sheet1",
        headers=list(CORE_COLUMNS),
        rows=rows,
        total_xml_rows=len(rows) + 1,
        empty_row_numbers=[],
    )


class TestValidators(unittest.TestCase):
    def test_normalize_turkish_preserves_dotless_i_and_dotted_i(self) -> None:
        self.assertEqual(normalize_turkish("  İkinci   ISITICI \n Gövde  "), "ikinci ısıtıcı gövde")
        self.assertEqual(normalize_turkish("ŞAFT ÇEPERİ"), "şaft çeperi")

    def test_extract_patent_code_patterns(self) -> None:
        self.assertEqual(extract_patent_code("P0022_Bir Hava Aracı.xlsx"), "P0022")
        self.assertEqual(extract_patent_code("P0224A2_1_V-Kuyruk.xlsx"), "P0224")
        self.assertEqual(extract_patent_code("2757.xlsx"), "2757")
        with self.assertRaises(ValueError):
            extract_patent_code("random_file.xlsx")


class TestPreprocessing(unittest.TestCase):
    def test_drops_empty_definition_and_records_provenance(self) -> None:
        sheet = _make_sheet([
            _make_row(definition="Geçerli tanım (10)"),
            _make_row(ref="2", name="Gövde", definition="   "),
        ])
        result = clean_sheet(sheet)
        self.assertEqual(len(result.definitions), 1)
        self.assertEqual(len(result.report.dropped_rows), 1)
        self.assertEqual(result.report.dropped_rows[0].excel_row, 3)
        self.assertEqual(result.report.dropped_rows[0].reason, "empty_definition")

    def test_merges_case_collision_filenames_and_duplicate_definitions(self) -> None:
        sheet = _make_sheet([
            _make_row(
                ref="1",
                name="kuyruk",
                definition="katlanabilen kuyruk (1)",
                konum="(1, 0)",
                title="Helikopter Kuyruk Katlama Sistemi",
                file_name="P0848_Helikopter Kuyruk Katlama Sistemi",
                all_elements="kuyruk",
            ),
            _make_row(
                ref="1",
                name="kuyruk",
                definition="katlanabilen kuyruk (1)",
                konum="(1, 0)",
                title="helikopter kuyruk katlama sistemi",
                file_name="P0848_helikopter kuyruk katlama sistemi",
                all_elements="kuyruk",
            ),
            _make_row(
                ref="1",
                name="kuyruk",
                definition="katlanabilen kuyruk (1)",
                konum="(5, 0)",
                title="Helikopter Kuyruk Katlama Sistemi",
                file_name="P0848_Helikopter Kuyruk Katlama Sistemi",
                all_elements="kuyruk",
            ),
        ])
        result = clean_sheet(sheet)
        self.assertEqual(len(result.patents), 1)
        self.assertEqual(result.patents[0].file_name, "P0848_Helikopter Kuyruk Katlama Sistemi")
        self.assertEqual(result.patents[0].title, "Helikopter Kuyruk Katlama Sistemi")
        self.assertEqual(len(result.elements), 1)
        self.assertEqual(len(result.definitions), 1)
        self.assertEqual(result.definitions[0].source_rows, [2, 3, 4])
        self.assertEqual(result.definitions[0].source_position, "(1, 0)")
        self.assertEqual(
            result.definitions[0].source_provenance,
            [
                {"row": 2, "position": "(1, 0)"},
                {"row": 3, "position": "(1, 0)"},
                {"row": 4, "position": "(5, 0)"},
            ],
        )

    def test_resolves_multi_all_elements_and_zero_overlap_fallback(self) -> None:
        sheet = _make_sheet([
            # P0313_2 pattern: one row has shifted 0-overlap G, another has valid G
            _make_row(
                ref="1",
                name="silah",
                definition="silah (1)",
                file_name="P0313_2_Hava Aracı",
                all_elements="alakasız unsur, başka unsur",
            ),
            _make_row(
                ref="2",
                name="fırlatıcı",
                definition="fırlatıcı (2)",
                file_name="P0313_2_Hava Aracı",
                all_elements="silah, fırlatıcı, gövde",
            ),
            # P0429_1 pattern: all G strings have 0 overlap -> fallback to patent elements
            _make_row(
                ref="1",
                name="şaft",
                definition="şaft (1)",
                file_name="P0429_1_Güç Aktarım Mekanizması",
                all_elements="alakasız a, alakasız b",
            ),
            _make_row(
                ref="2",
                name="rulman",
                definition="rulman (2)",
                file_name="P0429_1_Güç Aktarım Mekanizması",
                all_elements="alakasız a, alakasız b",
            ),
            # Standard single-G patent
            _make_row(
                ref="1",
                name="gövde",
                definition="gövde (1)",
                file_name="P0022_Bir Hava Aracı.xlsx",
                all_elements="gövde, kanat",
            ),
        ])
        result = clean_sheet(sheet)
        by_fn = {p.file_name: p for p in result.patents}
        self.assertEqual(by_fn["P0313_2_Hava Aracı"].all_elements, ["silah", "fırlatıcı", "gövde"])
        self.assertEqual(by_fn["P0313_2_Hava Aracı"].all_elements_source, "selected_highest_overlap")
        self.assertEqual(by_fn["P0429_1_Güç Aktarım Mekanizması"].all_elements, ["şaft", "rulman"])
        self.assertEqual(by_fn["P0429_1_Güç Aktarım Mekanizması"].all_elements_source, "reconstructed_from_elements")
        self.assertEqual(by_fn["P0022_Bir Hava Aracı.xlsx"].all_elements_source, "original_column_g")
        self.assertEqual(result.report.fallback_all_elements_files, ["P0429_1_Güç Aktarım Mekanizması"])


if __name__ == "__main__":
    unittest.main()
