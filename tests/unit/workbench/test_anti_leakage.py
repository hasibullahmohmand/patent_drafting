"""Tests for anti-leakage source patent resolution and pre-Top-K exclusion."""

from __future__ import annotations

import unittest

from apps.developer_workbench.services.anti_leakage import (
    assert_no_leaked_patents,
    assert_retrieval_allowed,
    resolve_exclusions_from_rows,
)


class TestAntiLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = [
            {"id": 96, "patent_code": "P0257", "file_name": "P0257_Bir Akışkan Tahliye Sistemi.xlsx", "title": "akışkan tahliye sistemi"},
            {"id": 208, "patent_code": "P0503", "file_name": "P0503_a.xlsx", "title": "test valf"},
            {"id": 209, "patent_code": "P0503", "file_name": "P0503_b.xlsx", "title": "test valf"},
            {"id": 210, "patent_code": "P0503", "file_name": "P0503_c.xlsx", "title": "başka başlık"},
            {"id": 101, "patent_code": "P0262", "file_name": "P0262_Montaj.xlsx", "title": "montaj sistemi"},
        ]
        self.elem_counts = {96: 20, 208: 10, 209: 12, 210: 8, 101: 22}

    def test_excludes_all_duplicate_alias_rows(self) -> None:
        res = resolve_exclusions_from_rows(
            self.corpus,
            patent_code="P0503",
            is_completed_case=True,
            element_counts_by_patent=self.elem_counts,
        )
        self.assertEqual(res.validation_status, "VERIFIED")
        self.assertEqual(res.excluded_db_patent_ids, (208, 209, 210))
        self.assertEqual(res.eligible_patents_count, 2)
        self.assertEqual(res.eligible_elements_count, 42)
        self.assertEqual(len(res.excluded_duplicate_identities), 3)

    def test_completed_case_not_in_corpus_is_marked_explicitly(self) -> None:
        res = resolve_exclusions_from_rows(
            self.corpus,
            patent_code="P0271",
            title="katadioptrik lens sistemi",
            is_completed_case=True,
            element_counts_by_patent=self.elem_counts,
        )
        self.assertEqual(res.validation_status, "NOT_IN_CORPUS")
        self.assertEqual(res.excluded_db_patent_ids, ())
        self.assertEqual(res.eligible_patents_count, 5)

    def test_unresolved_completed_case_is_blocked(self) -> None:
        res = resolve_exclusions_from_rows(
            self.corpus,
            patent_code=None,
            file_name=None,
            is_completed_case=True,
        )
        self.assertEqual(res.validation_status, "BLOCKED")
        with self.assertRaises(ValueError):
            assert_retrieval_allowed(res)

    def test_assert_no_leaked_patents_raises_on_source_id(self) -> None:
        res = resolve_exclusions_from_rows(
            self.corpus,
            patent_code="P0257",
            is_completed_case=True,
        )
        assert_no_leaked_patents([101, 208], res, stage_label="test")
        with self.assertRaises(ValueError):
            assert_no_leaked_patents([101, 96], res, stage_label="test_bm25")


if __name__ == "__main__":
    unittest.main()
