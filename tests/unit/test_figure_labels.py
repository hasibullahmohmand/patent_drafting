import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from packages.agents import figure_labels
from packages.agents.figure_labels import join_lines, label_meanings, read_labels, with_labels, with_meanings
from packages.agents.line_drawing import is_line_drawing, to_line_drawing

REFERENCES = {"4": "dişli", "5": "hazne", "12": "levha"}


def label(text, box=(0.1, 0.1, 0.2, 0.15), name=""):
    return {"text": text, "boxes": [list(box)], "name": name, "text_new": "", "keep": False}


def picture(text="5", background="white"):
    page = Image.new("RGB", (600, 400), background)
    draw = ImageDraw.Draw(page)
    draw.text((300, 200), text, fill="black", font=ImageFont.load_default(28), anchor="mm")
    draw.line((330, 200, 500, 300), fill="black", width=2)
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


def test_lines_of_one_text_are_joined_but_a_numeral_stays_alone():
    joined = join_lines([label("9", (0.4, 0.40, 0.42, 0.44)), label("Cluster", (0.38, 0.45, 0.45, 0.48)), label("açıklıklar", (0.37, 0.485, 0.46, 0.515))])
    assert [(item["text"], len(item["boxes"])) for item in joined] == [("9", 1), ("Cluster açıklıklar", 2)]


def test_words_that_repeat_a_numeral_of_the_picture_are_painted_over():
    meanings = {"12": "levha", "FLAT PLATES": "levha", "BUCKETS": "kova"}
    found = with_meanings([label("12"), label("FLAT PLATES"), label("BUCKETS")], meanings)
    assert [item["name"] for item in found] == ["levha", "", "kova"]


def test_the_old_numeral_is_replaced_and_the_line_stays():
    old = np.asarray(Image.open(io.BytesIO(picture())).convert("L"))
    box = (0.47, 0.45, 0.53, 0.55)
    new = np.asarray(Image.open(io.BytesIO(with_labels(picture(), [label("5", box, "dişli")], REFERENCES))).convert("L"))
    erased = np.asarray(Image.open(io.BytesIO(with_labels(picture(), [label("5", box)], REFERENCES))).convert("L"))
    kept = np.asarray(Image.open(io.BytesIO(with_labels(picture(), [{**label("5", box), "keep": True}], REFERENCES))).convert("L"))
    assert (new[180:220, 282:318] < 100).any() and (new != old).any()
    assert (erased[180:220, 282:318] == 255).all()
    assert (kept == old).all()
    assert (new[210:, 340:] == old[210:, 340:]).all()


def test_only_approved_names_are_taken_from_the_model():
    class Model:
        def with_structured_output(self, schema, include_raw):
            self.schema = schema
            return self

        def invoke(self, messages):
            assert sum(part["type"] == "image_url" for part in messages[0].content) == 1
            return {"parsed": self.schema(labels=[{"label": 1, "name": "Dişli"}, {"label": 2, "name": "pompa"}, {"label": 9, "name": "hazne"}])}

    assert label_meanings(Model(), [(1, "Kesit", picture())], ["5", "7"], {"dişli": "döner", "hazne": "yağ toplar"}) == {"5": "dişli"}


def test_a_drawing_on_a_grey_page_keeps_its_single_lines():
    page = picture(background="#eeeeee")
    result = to_line_drawing(page)
    assert not is_line_drawing(page) or is_line_drawing(result)
    pixels = np.asarray(Image.open(io.BytesIO(result)).convert("L"))
    assert np.median(pixels) == 255 and (pixels < 100).mean() < 0.02


def test_the_reader_finds_printed_labels():
    pytest.importorskip("rapidocr_onnxruntime")
    assert [item["text"] for item in read_labels(picture("12"))] == ["12"]


def test_letters_seen_in_lines_are_not_labels(monkeypatch):
    assert not figure_labels.is_label("QQom", 0.46) and not figure_labels.is_label("000", 0.5)
    assert figure_labels.is_label("1a", 0.4) and figure_labels.is_label("BUCKETS", 0.8)
