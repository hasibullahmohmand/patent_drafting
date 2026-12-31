import io

import docx
from PIL import Image

from patent_api.services.export import figure_key, word_file

REFERENCES = {"1": "düzenek", "2": "gövde", "3": "mil", "4": "kapak"}


def figure(**changes):
    picture = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(picture, "PNG")
    label = {"text": "7", "boxes": [[0.1, 0.1, 0.2, 0.2]], "text_new": "", "keep": False}
    return {"number": 1, "caption": "Body (2) görünümü", "image": picture.getvalue(), "marks": [{"name": "kapak", "x": 0.5, "y": 0.5, "suggested": True}],
            "labels": [{**label, "name": "mil"}, {**label, "text": "A", "name": "", "keep": True}, {**label, "text": "5", "name": "gövde"}], **changes}


def test_only_the_numerals_in_the_drawing_are_explained():
    assert figure_key(figure(), REFERENCES) == "(2) gövde, (3) mil"
    assert figure_key(figure(labels=None, marks=[]), REFERENCES) == ""


def test_the_drawing_has_its_caption_and_key_below():
    state = {"claims": [{"number": 1, "text": "Bir gövde (2)."}], "references": REFERENCES, "elements": [{"name": "gövde", "text_name": "body"}]}
    texts = [p.text for p in docx.Document(io.BytesIO(word_file("düzenek", state, [figure()]))).paragraphs]
    place = texts.index("Şekil 1: Gövde görünümü")
    assert texts[place + 1] == "(2) gövde, (3) mil"
