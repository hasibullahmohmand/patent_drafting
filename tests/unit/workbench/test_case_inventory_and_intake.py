"""Tests for completed case inventory, source vs eval-only quarantine & Mode A intake."""

from __future__ import annotations

from io import BytesIO
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from apps.developer_workbench.services.anti_leakage import classify_case_files, resolve_exclusions_from_rows
from apps.developer_workbench.services.case_inventory_service import (
    build_case_inventory,
    discover_test_folder_cases,
)
from apps.developer_workbench.services.document_intake_service import (
    load_completed_case_bundle,
    process_uploaded_invention_files,
    process_uploaded_test_case_files,
    remove_image_from_intake_bundle,
)
from apps.developer_workbench.state.session_state import hash_signature


class TestCaseInventoryAndIntake(unittest.TestCase):
    def test_six_case_inventory_detects_missing_p0400_and_unmapped_p0271(self) -> None:
        fake_db_map = {
            "P0257": {"patent_ids": [96], "title": "akışkan tahliye sistemi", "element_count": 20, "definition_count": 30},
            "P0485": {"patent_ids": [201], "title": "kelepçe düzeneği", "element_count": 11, "definition_count": 15},
            "P0209": {"patent_ids": [80], "title": "mühimmat destek sistemi", "element_count": 19, "definition_count": 28},
            "P0262": {"patent_ids": [101], "title": "ayarlanabilir ekipman montaj sistemi", "element_count": 22, "definition_count": 35},
            "P0400": {"patent_ids": [163], "title": "sabitleme sistemi", "element_count": 12, "definition_count": 14},
        }
        entries = build_case_inventory(db_case_map=fake_db_map, query_db=False)
        by_code = {e.patent_code: e for e in entries}
        for code in ("P0257", "P0485", "P0271", "P0209", "P0262", "P0400"):
            self.assertIn(code, by_code)

        # P0400 has no folder or expert_references.json under data/evaluation/
        p0400 = by_code["P0400"]
        self.assertFalse(p0400.folder_exists)
        self.assertFalse(p0400.expert_unsur_available)
        self.assertFalse(p0400.loadable_for_extraction)
        self.assertTrue(p0400.db_mapped)
        self.assertEqual(p0400.db_patent_ids, [163])

        # P0271 exists in data/evaluation/ with expert refs but is NOT in PostgreSQL
        p0271 = by_code["P0271"]
        self.assertTrue(p0271.folder_exists)
        self.assertTrue(p0271.expert_unsur_available)
        self.assertFalse(p0271.db_mapped)
        self.assertEqual(p0271.tanim_mapping_status, "not_in_db_corpus")
        self.assertTrue(p0271.loadable_for_extraction)

        # Inventor Notes / Q&A detected across all 5 cases with local folders
        for code in ("P0257", "P0485", "P0271", "P0209", "P0262"):
            self.assertTrue(by_code[code].inventor_notes_available, f"Expected inventor_notes for {code}")
            self.assertGreaterEqual(len(by_code[code].inventor_notes_files), 1)
            self.assertTrue(by_code[code].search_report_available, f"Expected search report for {code}")

    def test_mode_a_intake_succeeds_without_bbf_using_search_report_and_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = process_uploaded_invention_files(
                session_id="no-bbf-sess",
                title="Sensor Mount",
                files=[
                    ("arastirma_raporu.txt", "Araştırma raporu teknik özet.".encode("utf-8"), "search_report"),
                    ("buluscu_soru_cevap.txt", "Soru 1: Kelepçe nasıl bağlanır?".encode("utf-8"), "inventor_notes"),
                    ("onemli_notlar.txt", "Ek not: İki cıvata ile sabitlenir.".encode("utf-8"), "inventor_notes"),
                ],
                uploads_root=tmp,
            )
            self.assertEqual(bundle.origin_tag, "user_input")
            self.assertEqual(len(bundle.source_documents), 3)
            types = [d.document_type for d in bundle.source_documents]
            self.assertEqual(types, ["search_report", "inventor_notes", "inventor_notes"])

    def test_classify_case_files_quarantines_application_as_filed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "BBF.docx").write_bytes(b"bbf")
            (root / "application_as_filed.pdf").write_bytes(b"secret_final")
            (root / "Araştırma Raporu.docx").write_bytes(b"sr")
            classified = classify_case_files(root)
            mv_names = [x["name"] for x in classified["model_visible_inputs"]]
            sr_names = [x["name"] for x in classified["search_reports"]]
            ev_names = [x["name"] for x in classified["evaluation_only_references"]]
            self.assertIn("BBF.docx", mv_names)
            self.assertIn("Araştırma Raporu.docx", sr_names)
            self.assertIn("application_as_filed.pdf", ev_names)
            self.assertNotIn("application_as_filed.pdf", mv_names)

    def test_mode_a_intake_handles_txt_image_and_unsupported_formats(self) -> None:
        buf = BytesIO()
        Image.new("RGB", (64, 48), color=(120, 140, 160)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = process_uploaded_invention_files(
                session_id="test-sess",
                title="Test Bracket",
                files=[
                    ("bbf.txt", "Buluş bir kelepçe düzeneği içerir.".encode("utf-8"), "bbf"),
                    ("drawing.png", png_bytes, "technical_image"),
                    ("legacy.doc", b"binary", "supporting_doc"),
                    ("slides.pptx", b"pptx", "supporting_doc"),
                ],
                uploads_root=tmp,
            )
            self.assertEqual(bundle.origin_tag, "user_input")
            self.assertEqual(len(bundle.source_documents), 1)
            self.assertEqual(len(bundle.source_documents[0].images), 1)
            self.assertEqual(len(bundle.unsupported_files), 2)
            ext_set = {u["extension"] for u in bundle.unsupported_files}
            self.assertEqual(ext_set, {".doc", ".pptx"})

    def test_load_completed_case_bundle_p0257_quarantines_eval_refs(self) -> None:
        bundle = load_completed_case_bundle("P0257", include_images=False, include_search_report=False)
        self.assertEqual(bundle.mode, "completed_case")
        self.assertEqual(bundle.origin_tag, "completed_case_pre_drafting")
        self.assertIsNotNone(bundle.expert_reference)
        self.assertEqual(len(bundle.expert_reference.elements), 20)
        doc_names = [d.metadata.get("file_name", "").lower() for d in bundle.source_documents]
        for name in doc_names:
            self.assertNotIn("application_as_filed", name)
            self.assertNotIn("tarifname", name)
        eval_names = [f["name"].lower() for f in bundle.evaluation_only_files]
        self.assertTrue(any("application_as_filed" in n for n in eval_names))

    def test_discover_test_folder_cases_only_returns_disk_folders_without_db(self) -> None:
        cases = discover_test_folder_cases()
        codes = [c.patent_code for c in cases]
        self.assertEqual(codes, ["P0209", "P0257", "P0262", "P0271", "P0485"])
        self.assertNotIn("P0400", codes)
        by_code = {c.patent_code: c for c in cases}
        self.assertTrue(by_code["P0257"].expert_unsur_available)
        self.assertEqual(by_code["P0257"].expert_unsur_count, 20)
        self.assertGreater(by_code["P0257"].quarantined_eval_only_count, 0)

    def test_process_uploaded_test_case_files_manual_only_and_blocks_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = process_uploaded_test_case_files(
                session_id="test-mode-sess",
                patent_code="P0257",
                title=None,
                files=[
                    ("custom_notes.txt", "Soru 1: Yağ tahliyesi nasıl sağlanır?".encode("utf-8"), "inventor_notes"),
                    ("application_as_filed.pdf", b"%PDF-1.4 fake final filing", "bbf"),
                    ("P0257_Tarifname.docx", b"fake tarifname", "supporting_doc"),
                ],
                uploads_root=tmp,
            )
            self.assertEqual(bundle.mode, "completed_case")
            self.assertEqual(bundle.case_id, "P0257")
            self.assertEqual(bundle.origin_tag, "test_mode_manual_upload")
            # Only the single allowed manually uploaded file is loaded (no auto-load from folder).
            self.assertEqual(len(bundle.source_documents), 1)
            self.assertEqual(bundle.source_documents[0].metadata["file_name"], "custom_notes.txt")
            self.assertTrue(bundle.source_documents[0].document_id.startswith("P0257-"))
            # Ground-truth uploads are blocked and reported.
            blocked_names = {u["file_name"] for u in bundle.unsupported_files}
            self.assertEqual(blocked_names, {"application_as_filed.pdf", "P0257_Tarifname.docx"})
            # Expert reference is attached strictly for evaluation, never in source_documents.
            self.assertIsNotNone(bundle.expert_reference)
            self.assertEqual(len(bundle.expert_reference.elements), 20)
            # Integrates with DB anti-leakage exclusion.
            leakage = resolve_exclusions_from_rows(
                [
                    {"id": 96, "patent_code": "P0257", "file_name": "P0257.xlsx", "title": "akışkan tahliye"},
                    {"id": 101, "patent_code": "P0262", "file_name": "P0262.xlsx", "title": "montaj"},
                ],
                patent_code=bundle.case_id,
                title=bundle.title,
                is_completed_case=True,
            )
            self.assertEqual(leakage.validation_status, "VERIFIED")
            self.assertEqual(leakage.excluded_db_patent_ids, (96,))
            self.assertEqual(leakage.eligible_patents_count, 1)

    def test_remove_image_from_intake_bundle_updates_metadata_and_keeps_disk_file(self) -> None:
        buf1 = BytesIO()
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(buf1, format="PNG")
        buf2 = BytesIO()
        Image.new("RGB", (32, 32), color=(0, 255, 0)).save(buf2, format="PNG")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = process_uploaded_invention_files(
                session_id="rm-img-sess",
                title="Test",
                files=[
                    ("bbf.txt", "Buluş metni.".encode("utf-8"), "bbf"),
                    ("img1.png", buf1.getvalue(), "technical_image"),
                    ("img2.png", buf2.getvalue(), "technical_image"),
                ],
                uploads_root=tmp,
            )
            serialized = {
                "case_id": bundle.case_id,
                "source_documents": [d.model_dump() for d in bundle.source_documents],
                "document_hashes": dict(bundle.document_hashes),
                "image_hashes": dict(bundle.image_hashes),
                "image_inventory": [
                    {"image_id": img.image_id}
                    for img in bundle.source_documents[0].images
                ],
            }
            doc_id = bundle.source_documents[0].document_id
            img1 = bundle.source_documents[0].images[0]
            img2 = bundle.source_documents[0].images[1]
            sig_before = hash_signature(
                {
                    "case_id": serialized["case_id"],
                    "doc_hashes": serialized["document_hashes"],
                    "img_hashes": serialized["image_hashes"],
                }
            )

            updated, removed = remove_image_from_intake_bundle(
                serialized,
                document_id=doc_id,
                image_id=img1.image_id,
            )
            self.assertTrue(removed)
            self.assertEqual([i["image_id"] for i in updated["source_documents"][0]["images"]], [img2.image_id])
            self.assertNotIn(img1.image_id, updated["image_hashes"])
            self.assertIn(img2.image_id, updated["image_hashes"])
            self.assertEqual([i["image_id"] for i in updated["image_inventory"]], [img2.image_id])

            sig_after = hash_signature(
                {
                    "case_id": updated["case_id"],
                    "doc_hashes": updated["document_hashes"],
                    "img_hashes": updated["image_hashes"],
                }
            )
            self.assertNotEqual(sig_before, sig_after)
            # Underlying file on disk remains untouched.
            self.assertTrue(Path(img1.local_path).is_file())


if __name__ == "__main__":
    unittest.main()
