"""Figure agent: a multimodal model proposes which area of a drawing is which approved part.

Code finds the areas and writes a number on each (drawing_regions), and the model chooses a number.
So the model cannot point beside a part, and it never invents a part or a numeral: the names come
from the expert and the numerals from the claims. Every mark is a proposal until the expert accepts
it. In a first version the model gave coordinates, and most of them were wrong.
"""

import base64
import io

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image
from pydantic import Field

from packages.agents.drawing_regions import Region, describe, find_regions, with_numbers
from packages.agents.line_drawing import is_line_drawing, to_line_drawing
from packages.domain.schemas import Schema
from packages.rag.corporate_search import normalize

MAX_SIDE = 1280


class Look(Schema):
    name: str
    look: str


class Looks(Schema):
    parts: list[Look]


class AreaNumber(Schema):
    number: int = Field(description="Number in the red circle, or 0")


class NamedNumber(Schema):
    name: str
    number: int


class AreaNumbers(Schema):
    parts: list[NamedNumber]


class PartName(Schema):
    name: str


def as_message(image: bytes, request: str) -> HumanMessage:
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    page.thumbnail((MAX_SIDE, MAX_SIDE))
    output = io.BytesIO()
    page.save(output, "PNG")
    data = base64.b64encode(output.getvalue()).decode()
    return HumanMessage([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                         {"type": "text", "text": request}])


def regions_of_picture(image: bytes) -> list[Region]:
    """Areas of a line drawing. For a colour picture they come from its outlines, but the model still sees the colours."""
    return find_regions(image if is_line_drawing(image) else to_line_drawing(image))


def describe_looks(llm: BaseChatModel, parts: dict[str, str]) -> dict[str, str]:
    """The text says what a part does, not how it looks. The model knows how such parts usually look."""
    listed = "\n".join(f'- "{name}": {text}' for name, text in parts.items())
    request = ("These are the parts of one invention, in Turkish. How would each part look in a technical drawing of it? "
               "Write one short English phrase per part about shape, size and neighbours, for example "
               f'"disc with teeth" or "thin plate under the motor". Copy the names exactly.\n{listed}')
    answer = llm.with_structured_output(Looks, include_raw=True).invoke([HumanMessage(request)])["parsed"]
    names = {normalize(name): name for name in parts}
    return {names[normalize(item.name)]: item.look for item in (answer.parts if answer else []) if normalize(item.name) in names}


def ask_numbers(llm: BaseChatModel, numbered: bytes, parts: dict[str, str], areas: list[str]) -> dict[str, int]:
    """One question per part: which numbered area is it? 0 means none of them."""
    model = llm.with_structured_output(AreaNumber, include_raw=True)
    chosen = {}
    for name, text in parts.items():
        others = ", ".join(other for other in parts if other != name)
        request = (f"The red circles number the areas of a technical drawing:\n{chr(10).join(areas)}\n\n"
                   f'Which area is the part "{name}"? {text}\nOther parts in the drawing: {others}.\n'
                   "Look at the shape and the position. Answer 0 if no area fits.")
        answer = model.invoke([as_message(numbered, request)])["parsed"]
        if answer and 1 <= answer.number <= len(areas):
            chosen[name] = answer.number
    return chosen


def ask_numbers_together(llm: BaseChatModel, numbered: bytes, parts: dict[str, str], areas: list[str]) -> dict[str, int]:
    """All parts in one question, so that the model can exclude the areas of the other parts."""
    listed = "\n".join(f'- "{name}": {text}' for name, text in parts.items())
    request = (f"The red circles number the areas of a technical drawing:\n{chr(10).join(areas)}\n\nGive the number of the "
               f"area for every part. Every part has another number. Leave a part out if no area fits.\n{listed}")
    answer = llm.with_structured_output(AreaNumbers, include_raw=True).invoke([as_message(numbered, request)])["parsed"]
    names = {normalize(name): name for name in parts}
    chosen: dict[str, int] = {}
    for item in answer.parts if answer else []:
        name = names.get(normalize(item.name))
        if name and name not in chosen and 1 <= item.number <= len(areas):
            chosen[name] = item.number
    return chosen


def decide_conflicts(llm: BaseChatModel, numbered: bytes, parts: dict[str, str], chosen: dict[str, int]) -> dict[str, int]:
    """If two parts got the same area, ask which one it is. The other part stays without a proposal."""
    result = {}
    for number in dict.fromkeys(chosen.values()):
        names = [name for name, value in chosen.items() if value == number]
        if len(names) > 1:
            listed = "\n".join(f'- "{name}": {parts[name]}' for name in names)
            request = f"The red circles number the areas of a technical drawing. Which of these parts is area {number}?\n{listed}"
            answer = llm.with_structured_output(PartName, include_raw=True).invoke([as_message(numbered, request)])["parsed"]
            names = [name for name in names if answer and normalize(name) == normalize(answer.name.strip(' "'))]
        if names:
            result[names[0]] = number
    return result


def find_by_number(
    llm: BaseChatModel, image: bytes, parts: dict[str, str], ask: str = "single", looks: bool = False, shapes: bool = False
) -> dict[str, Region]:
    """`ask`: single, together, or both (only the answers on which the two agree).

    `looks` adds how the model imagines every part, `shapes` adds what code knows about every area.
    """
    regions = regions_of_picture(image)
    if not regions:
        return {}
    numbered = with_numbers(image, regions)
    with Image.open(io.BytesIO(numbered)) as page:
        areas = describe(regions, page.width / page.height) if shapes else [f"{i}" for i in range(1, len(regions) + 1)]
    texts = dict(parts)
    if looks:
        texts = {name: f"{text} It may look like: {look}." if (look := imagined.get(name)) else text
                 for imagined in [describe_looks(llm, parts)] for name, text in parts.items()}
    chosen: dict[str, int] = {}
    if ask in ("single", "both"):
        chosen = decide_conflicts(llm, numbered, texts, ask_numbers(llm, numbered, texts, areas))
    if ask in ("together", "both"):
        together = decide_conflicts(llm, numbered, texts, ask_numbers_together(llm, numbered, texts, areas))
        chosen = together if ask == "together" else {n: v for n, v in chosen.items() if together.get(n) == v}
    return {name: regions[number - 1] for name, number in chosen.items()}


def read_figure(llm: BaseChatModel, image: bytes, parts: dict[str, str]) -> list[dict]:
    """Proposed marks for the expert. `parts` are the approved names with the sentences about them.

    Measured with qwen3.5:4b on four invented drawings with 23 parts (packages.evaluation.try_figure_reader):
    all parts in one question 13 right and 10 wrong; one by one 9 and 9; only answers on which both
    agree 5 and 4. So about half of the proposals of this small model are wrong.
    """
    areas = find_by_number(llm, image, parts, ask="together", looks=True, shapes=True)
    return [{"name": name, "x": round(areas[name].point[0], 4), "y": round(areas[name].point[1], 4), "suggested": True}
            for name in parts if name in areas]
