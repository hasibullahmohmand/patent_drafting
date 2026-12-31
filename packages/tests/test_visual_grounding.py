"""Visual grounding: box parsing/rescaling, localization status rules, confidential guard, availability (no network)."""
from __future__ import annotations

import pytest

from agents import visual_grounding as VG

OCR = {"lines": [{"text": "11", "confidence": 0.9, "box": [[100, 100], [120, 100], [120, 115], [100, 115]]},
                 {"text": "(12)", "confidence": 0.8, "box": [[400, 50], [430, 50], [430, 70], [400, 70]]},
                 {"text": "Şekil 1", "confidence": 0.9, "box": [[10, 10], [60, 10], [60, 20], [10, 20]]}]}
FIG = {"image_id": "p2_img1", "figure_id": "Şekil 1", "document_id": "doc_x", "page": 2, "ocr": OCR}
ELS = [{"id": "E2", "name": "kilit mandalı", "ref": "11", "evidence": "kilit mandalı (11)"},
       {"id": "E3", "name": "yay elemanı", "ref": "12", "evidence": "yay elemanı (12)"},
       {"id": "E4", "name": "kol", "ref": "13", "evidence": "kol (13)"}]


def test_qwen_boxes_rescaled_from_resized_input_and_invalid_dropped():
    raw = 'x [{"label": "11", "bbox_2d": [50, 50, 100, 80]}, {"label": "12", "bbox_2d": [90, 10, 80, 20]}, {"label": "13", "bbox_2d": [0, 0, 999, 5]}]'
    out = VG.parse_qwen_boxes(raw, input_size=(200, 100), original_size=(800, 400))
    assert out == [{"label": "11", "box": [200.0, 200.0, 400.0, 320.0]}]
    assert VG.parse_qwen_boxes("no json", (1, 1), (1, 1)) == []


def test_reference_numerals_from_ocr_only():
    refs = VG.ocr_reference_boxes(OCR["lines"])
    assert set(refs) == {"11", "12"} and refs["11"][0]["box"] == [100.0, 100.0, 120.0, 115.0]


def test_status_rules_localized_review_not_localized():
    boxes = {"p2_img1": [{"label": "11", "box": [80.0, 80.0, 200.0, 200.0]},     # contains OCR numeral 11 -> localized
                         {"label": "12", "box": [10.0, 300.0, 60.0, 380.0]}]}    # far from numeral 12 -> requires review
    ev = {r["element_id"]: r for r in VG.build_visual_evidence(ELS, [FIG], boxes, "Qwen/Qwen2.5-VL-3B-Instruct")}
    assert ev["E2"]["localization_status"] == "localized" and ev["E2"]["component_box"] == [80.0, 80.0, 200.0, 200.0]
    assert ev["E2"]["reference_box"] == [100.0, 100.0, 120.0, 115.0] and ev["E2"]["component_box_source"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert ev["E3"]["localization_status"] == "requires review"
    assert ev["E4"]["localization_status"] == "not localized" and ev["E4"]["reference_box"] is None and ev["E4"]["component_box"] is None


def test_ocr_only_never_produces_component_boxes():
    ev = VG.build_visual_evidence(ELS, [FIG], None, None)
    assert all(r["component_box"] is None and r["localization_status"] == "not localized" for r in ev)
    assert next(r for r in ev if r["element_id"] == "E2")["reference_box"] is not None
    assert all(r["coordinate_system"] == VG.COORDINATE_SYSTEM for r in ev)


def test_remote_backend_refuses_confidential():
    with pytest.raises(VG.ConfidentialDataError):
        VG.guard_remote("corporate_confidential", "openrouter")
    VG.guard_remote("synthetic", "openrouter")


def test_availability_checks_without_download(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    st = VG.availability()
    assert st["available"] is False and any("not in local Hugging Face cache" in r for r in st["reasons"])
    assert not any(tmp_path.iterdir())  # nothing downloaded


def test_qwen_backend_with_injected_generator_rescales(tmp_path):
    from PIL import Image

    img = tmp_path / "d.png"
    Image.new("RGB", (400, 200), "white").save(img)

    class Gen:
        def generate(self, system, user, images, max_new_tokens):
            return '[{"label": "11", "bbox_2d": [10, 10, 50, 50]}]', {"input_size": [200, 100]}

    out = VG.QwenVLGroundingBackend(generator=Gen()).localize(img, ELS, "corporate_confidential")  # local: allowed
    assert out == [{"label": "11", "box": [20.0, 20.0, 100.0, 100.0]}]
