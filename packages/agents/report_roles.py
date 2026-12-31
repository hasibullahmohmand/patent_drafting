"""Connect the numbered elements of the research report with the parts of the invention.

An element is usually a feature: "Kapağın gövdeye menteşe ile bağlanması". It is about its first
part (kapak); the others only explain it. So the verdict is proposed for that part alone, and the
other parts are only linked to the element. A large model is asked which part brings the feature:
"Dişlide yer alan kova" is about the kova. The expert approves or corrects every proposal.
"""

from langchain_core.language_models import BaseChatModel
from pydantic import Field

from packages.agents.element_definitions import ends_with_name
from packages.agents.invention_analysis import ask, find_name, words
from packages.domain.research import feature_role
from packages.domain.schemas import Schema, TechnicalElement

STRONGEST = ("new", "dependent", "known")  # a part with one defended feature is defended


def parts_of(text: str, names: list[str]) -> list[str]:
    """Names in the order of the text. 'pim' does not count inside 'kilit pimi'."""
    sentence, taken, found = words(text), set(), {}
    for name in sorted(names, key=lambda n: -len(n.split())):
        size = len(name.split())
        starts = [i for i in find_name(sentence, name) if not taken & set(range(i, i + size))]
        if starts:
            taken |= {i + n for i in starts for n in range(size)}
            found[name] = starts[0]
    return sorted(found, key=found.get)


SUBJECT_PROMPT = """Araştırma raporundaki her madde bir özelliği anlatır. Her madde için, o özelliği asıl getiren parçaları seç.
- number: Maddenin numarası.
- names: PARÇALAR listesinden, harfi harfine, en çok iki ad.

Kurallar:
1. Yeni eklenen parçayı seç, onun takıldığı veya içinde durduğu parçayı değil.
   Örnek: "Kapağın kenarında yer alan en az bir conta bulunması" -> conta, kapak değil.
2. "Alternatif olarak" veya "tercihen" diye anlatılan parçaları seçme.
3. Madde yalnızca bir parçanın başka bir parçaya bağlanmasıysa bağlanan parçayı seç."""


class Subject(Schema):
    number: int
    names: list[str] = Field(default_factory=list)


class Subjects(Schema):
    rows: list[Subject] = Field(default_factory=list)


def subjects_of(llm: BaseChatModel, parts: list[TechnicalElement], report: list[dict]) -> dict[int, list[str]]:
    """{number of the element: parts it is about}, as a large model sees it. Empty if there is no answer."""
    if not report:
        return {}
    request = "PARÇALAR\n" + "\n".join(f"- {p.name}: {p.function}" for p in parts) + "\n\nMADDELER\n" + "\n".join(f"{r['number']}. {r['text']}" for r in report)
    try:
        rows = ask(llm, Subjects, SUBJECT_PROMPT, request).rows
    except ValueError:
        return {}
    return {row.number: [p.name for p in parts if p.name in {n.strip().lower() for n in row.names} | set(row.names)][:2] for row in rows}


def link_to_report(parts: list[TechnicalElement], report: list[dict], subjects: dict[int, list[str]] | None = None) -> tuple[list[TechnicalElement], list[int]]:
    """(parts with their elements and a proposed role, numbers of the elements that name no part)."""
    names = [part.name for part in parts]
    numbers: dict[str, list[int]] = {name: [] for name in names}
    roles: dict[str, set[str]] = {name: set() for name in names}
    without_part = []
    for item in report:
        inside = parts_of(item["text"], names)
        if not inside:
            without_part.append(item["number"])
            continue
        for name in inside:
            numbers[name].append(item["number"])
        # "... kapatan kapak" is a definition of its last part, "kapağın ... kapatması" is about its first part
        subject = inside[-1] if ends_with_name(item["text"], inside[-1]) else inside[0]
        for name in [n for n in (subjects or {}).get(item["number"], []) if n in inside] or [subject]:
            roles[name].add(feature_role(item))
    return [part.model_copy(update={"report_numbers": numbers[part.name],
                                    "role": next((r for r in STRONGEST if r in roles[part.name]), "")})
            for part in parts], without_part
