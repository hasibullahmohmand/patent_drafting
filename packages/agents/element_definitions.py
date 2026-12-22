"""Definition agent: writes three definition options for one technical element.

Flow: corporate records -> model -> checks in code -> (if needed) retry with feedback.
"""

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from packages.domain.schemas import DefinitionSuggestions, TechnicalElement
from packages.rag.corporate_search import CorporateRecord, normalize

MAX_ATTEMPTS = 3

# Words that belong to patent style, not to a particular invention.
STYLE_WORDS = normalize(
    """bir en az iki üç adet ve veya ile için gibi göre olan olarak olacak bulunan yer alan sahip
    üzerinde üzerindeki içerisinde içerisine içinde arasında tarafından vasıtasıyla sayesinde
    sağlayan sağlayacak olanak imkan veren şekilde bu sayede söz konusu birinci ikinci
    kullanılan edilen eden yapan her birbirine karşılıklı uygun bağlı"""
).split()

SYSTEM_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Verilen teknik unsur için birbirinden farklı üç tanım önerisi yaz.

Kurallar:
1. Unsur adını harfi harfine kullan, eş anlamlısını yazma.
2. Yalnızca "BU BULUŞ" bölümündeki bilgileri kullan. Orada olmayan özellik, ölçü veya malzeme ekleme.
3. "KURUMSAL KAYITLAR" başka patentlerdendir ve yalnızca cümle kuruluşu için örnektir. Kayıtları kopyalama, oradaki parça, işlev veya özellikleri bu buluşa taşıma.
4. İfade biçimini örnek aldığın kayıtların kimliğini source_ids alanına yaz. Kayıt kullanmadıysan boş bırak.
5. Parantez içinde referans numarası yazma.
6. Her tanım tek bir isim tamlaması olsun ve unsurun adıyla bitsin."""


@dataclass(frozen=True)
class DefinitionResult:
    output: DefinitionSuggestions
    records: list[CorporateRecord]
    attempts: int
    problems: list[str]  # still open after the last attempt; the expert must see these


def describe_invention(element: TechnicalElement, title: str) -> str:
    """Everything we really know about this element in the new invention."""
    relations = "\n".join(f"- {relation}" for relation in element.relations) or "- belirtilmemiş"
    return f"Başlık: {title}\nUnsur: {element.name}\nİşlevi: {element.function}\nBağlantıları:\n{relations}"


def build_request(element: TechnicalElement, title: str, records: list[CorporateRecord]) -> str:
    """Collect everything the model is allowed to know (the context)."""
    examples = "\n".join(f"[{r.source_id}] {r.definition}" for r in records) or "Uygun kayıt yok."
    return f"BU BULUŞ\n{describe_invention(element, title)}\n\nKURUMSAL KAYITLAR\n{examples}"


def copied_words(text: str, invention: str, records: list[CorporateRecord]) -> list[str]:
    """Words that come from an old patent and have no basis in this invention."""

    def beginnings(value: str) -> set[str]:
        # Four letters are enough to match 'girer' with 'giren' and 'delik' with 'deliğe'.
        return {word[:4] for word in re.findall(r"\w+", normalize(value))}

    known = beginnings(invention) | {word[:4] for word in STYLE_WORDS}
    old = beginnings(" ".join(record.definition for record in records))
    words = dict.fromkeys(re.findall(r"\w+", normalize(text)))  # unique, in order
    return [word for word in words if word[:4] in old and word[:4] not in known]


def find_problems(
    output: DefinitionSuggestions, element: TechnicalElement, title: str, records: list[CorporateRecord]
) -> list[str]:
    """Rules that code can check, so we do not ask a model."""
    problems = []
    known_ids = {record.source_id for record in records}
    invention = describe_invention(element, title)
    if normalize(output.element_name) != normalize(element.name):
        problems.append(f"element_name tam olarak '{element.name}' olmalı.")
    texts = [normalize(s.text) for s in output.suggestions]
    if len(set(texts)) < len(texts):
        problems.append("Üç öneri birbirinden farklı olmalı.")
    for number, suggestion in enumerate(output.suggestions, start=1):
        if normalize(element.name) not in texts[number - 1]:
            problems.append(f"{number}. öneride '{element.name}' adı geçmiyor.")
        invented = sorted(set(suggestion.source_ids) - known_ids)
        if invented:
            problems.append(f"{number}. öneride olmayan kaynak yazılmış: {', '.join(invented)}.")
        copied = copied_words(suggestion.text, invention, records)
        if copied:
            problems.append(
                f"{number}. öneriye başka patentten özellik taşınmış: {', '.join(copied)}. "
                "Bunları çıkar, yalnızca BU BULUŞ bölümünü anlat."
            )
    return problems


def remove_invented_sources(output: DefinitionSuggestions, known_ids: set[str]) -> DefinitionSuggestions:
    """A source that does not exist must never reach the expert."""
    cleaned = [
        s.model_copy(update={"source_ids": [i for i in s.source_ids if i in known_ids]})
        for s in output.suggestions
    ]
    return output.model_copy(update={"suggestions": cleaned})


def suggest_definitions(
    llm: BaseChatModel,
    element: TechnicalElement,
    title: str,
    records: list[CorporateRecord],
) -> DefinitionResult:
    """Run the agent. Pass an empty `records` list to test the model without RAG."""
    records = [record for record in records if record.same_name]
    known_ids = {record.source_id for record in records}
    model = llm.with_structured_output(DefinitionSuggestions, include_raw=True)
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(build_request(element, title, records))]

    best: DefinitionSuggestions | None = None
    problems: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        answer = model.invoke(messages)
        output = answer["parsed"]
        if output is None:
            current = ["Cevap istenen biçime uymuyor."]
        else:
            current = find_problems(output, element, title, records)
            if best is None or len(current) <= len(problems):
                best, problems = output, current
            if not current:
                break
        feedback = "Şu hataları düzelt ve üç öneriyi yeniden yaz:\n- " + "\n- ".join(current)
        messages = [*messages[:2], answer["raw"], HumanMessage(feedback)]

    if best is None:
        raise ValueError(f"The model gave no valid answer in {MAX_ATTEMPTS} attempts.")
    return DefinitionResult(remove_invented_sources(best, known_ids), records, attempt, problems)
