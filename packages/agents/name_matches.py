"""Which earlier records are about the same kind of part, although they use another name?

The search finds texts with a close meaning, but parts of one machine are described with the same words: for a
housing it also finds the window in that housing. Its definition is useless for the housing. The code accepts
names that are clearly related ('ana muhafaza', 'birinci mahfaza'); the model is asked only about the others.
"""

from langchain_core.language_models import BaseChatModel
from pydantic import Field

from packages.agents.invention_analysis import ask
from packages.domain.schemas import Schema, TechnicalElement
from packages.rag.corporate_search import normalize

NAMES = 12  # shown to the model for one part

MATCH_PROMPT = """Sen bir patent uzmanına yardım eden bir asistansın.
Her PARÇA için, eski patentlerde geçen ADLAR listesinden yalnızca aynı tür parçanın başka adı olanları seç.
- number: Parçanın numarası.
- names: Seçtiğin adlar, harfi harfine. Uygun ad yoksa boş liste.

Kurallar:
1. Eş anlamlı olmalı: "aktüatör" ile "eyleyici", "hazne" ile "depo" gibi.
2. Birlikte çalışan, birbirine takılan veya birbirinin içinde duran parçalar aynı tür değildir: "kutu" ile "kapak" gibi.
3. Emin değilsen seçme."""


class NameMatch(Schema):
    number: int
    names: list[str] = Field(default_factory=list)


class NameMatches(Schema):
    rows: list[NameMatch] = Field(default_factory=list)


def other_names_of(llm: BaseChatModel, elements: list[TechnicalElement], found: dict[str, list[str]]) -> dict[str, set[str]]:
    """{part: names of earlier records for the same kind of part}. An error means: no other names."""
    asked = [element for element in elements if found.get(element.name)]
    if not asked:
        return {}
    lines = []
    for number, element in enumerate(asked, start=1):
        lines += [f"{number}. PARÇA: {element.name} ({element.function})", f"   ADLAR: {', '.join(found[element.name][:NAMES])}"]
    try:
        rows = ask(llm, NameMatches, MATCH_PROMPT, "\n".join(lines)).rows
    except ValueError:
        return {}
    return {asked[row.number - 1].name: {normalize(n) for n in row.names} & set(found[asked[row.number - 1].name])
            for row in rows if 1 <= row.number <= len(asked)}
