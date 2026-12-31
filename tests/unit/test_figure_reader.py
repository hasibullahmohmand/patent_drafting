import io

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.drawing_regions import find_regions, with_numbers
from packages.agents.figure_reader import find_by_number, read_figure
from packages.evaluation.try_figure_reader import tank


def png(page):
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


class Model:
    model = "qwen"

    def __init__(self, *answers):
        self.answers = list(answers)

    def with_structured_output(self, schema, include_raw):
        return RunnableLambda(lambda _: {"raw": AIMessage(""), "parsed": schema(**self.answers.pop(0))})


def test_model_only_chooses_a_number():
    image = png(tank().page)
    regions = find_regions(image)
    model = Model({"number": 1}, {"number": 2}, {"number": 2}, {"number": 99}, {"name": "kutu"})
    found = find_by_number(model, image, {"tank": "", "kutu": "", "kapak": "", "motor": ""})
    assert found == {"tank": regions[0], "kutu": regions[1]}  # 99 does not exist; the conflict was asked again
    assert with_numbers(image, regions) != image


def test_only_answers_on_which_both_questions_agree_are_kept():
    image = png(tank().page)
    model = Model({"number": 1}, {"number": 2}, {"parts": [{"name": "tank", "number": 1}, {"name": "kutu", "number": 3}]})
    assert list(find_by_number(model, image, {"tank": "", "kutu": ""}, ask="both")) == ["tank"]


def test_proposed_mark_lies_deep_in_the_chosen_area():
    image = png(tank().page)
    point = find_regions(image)[0].point
    answers = [{"parts": [{"name": "tank", "look": "large box"}]}, {"parts": [{"name": "Tank", "number": 1}]}]
    assert read_figure(Model(*answers), image, {"tank": "", "motor": ""}) == [
        {"name": "tank", "x": round(point[0], 4), "y": round(point[1], 4), "suggested": True}]
