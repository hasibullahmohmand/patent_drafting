"""Question agent: finds what is missing in the description and asks the inventor.

The two questions that matter for a claim are found by code, because they are always the same:
what does the part do, and where is it or what is it connected to? The model adds a few
questions about the invention as a whole. The answers become part of the inventor's text.
"""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.invention_analysis import mentions, split_sentences
from packages.domain.schemas import Schema, TechnicalElement
from packages.rag.corporate_search import normalize

MAX_FROM_MODEL = 4
MAX_TEXT = 6000
# The vehicle is where the invention is used; nobody has to say what it is fixed to.
VEHICLES = {"hava aracı", "helikopter", "uçak", "araç", "insansız hava aracı", "iha", "uydu"}
ASKED = re.compile(r"\s*(?:soru|s)\s*\d*\s*[:.)-]", re.IGNORECASE)
ANSWERED = re.compile(r"\s*(?:cevap|yanıt|c)\s*\d*\s*[:.)-]\s*", re.IGNORECASE)
UNKNOWN = {"", "belirtilmemiş", "belirtilmemis", "bilinmiyor", "yok"}
# "Mekanizmanın bir parçasıdır", "Mekanizmada kullanılır": a sentence that does not say what the part does
VAGUE = re.compile(r"\b(parçası|unsuru|elemanı|bileşeni)(dır|dur)?$|\b(kullanıl|bulun|yer al)\w*$")
PLACE = re.compile(
    r"\b(üzeri|içeri|içi|ara(sı|ları)|altı|üstü|yanı|karşı|ucu|çevre|etraf|dış|iç\b|önünde|ön (taraf|yüz|kısım)|arka|öbür taraf|kenar"
    r"|bağl|takıl|tak[ıi]yor|birleş|sabitl|mesnet|geçiyor|geçen|uzan|yerleş|koyduk|mont|saran|kavr)"
)

SYSTEM_PROMPT = """Sen bir patent uzmanısın ve buluşçuya soru soruyorsun.
Buluş metnini oku ve istem yazmak için eksik, belirsiz veya çelişkili olan teknik bilgileri sor.

Kurallar:
1. En fazla dört soru yaz. Her soru tek bir şeyi sorsun, kısa ve açık olsun.
2. Metinde cevabı olan şeyi sorma.
3. Patentlenebilirlik, tarih, maliyet veya kişilerle ilgili soru sorma.
4. Cevabı tahmin edip soruya yazma. Eksik yoksa boş liste döndür."""


class Questions(Schema):
    questions: list[str] = Field(max_length=10)


class Question(Schema):
    part: str = Field(description="Name of the part, or empty for the whole invention")
    kind: str = Field(description="function, place or general")
    question: str = Field(min_length=1)


def is_unknown(value: str) -> bool:
    return normalize(value).strip(" .") in UNKNOWN


def says_nothing(function: str) -> bool:
    text = normalize(function).strip(" .")
    clauses = [part.strip() for part in re.split(r"\bve\b|,", text) if part.strip()]
    return is_unknown(text) or all(
        len(c.split()) <= 6 and "için" not in c.split() and bool(VAGUE.search(c)) for c in clauses
    )


def questions_about(element: TechnicalElement, text: str) -> list[Question]:
    """Missing function and missing place of one part."""
    name = element.name
    result = []
    if normalize(name) in VEHICLES:
        return result
    if says_nothing(element.function):
        result.append(Question(part=name, kind="function", question=f"“{name}” ne işe yarıyor?"))
    about = " ".join(normalize(s) for s in split_sentences(text) if mentions(s, name))
    known = " ".join(normalize(r) for r in element.relations if len(r.split()) > 2)
    if not PLACE.search(f"{about} {known}"):
        result.append(Question(part=name, kind="place", question=f"“{name}” nerede duruyor, hangi parçaya nasıl bağlanıyor?"))
    return result


def ask_model(llm: BaseChatModel, title: str, text: str, names: list[str]) -> list[Question]:
    """A few questions about the invention as a whole. No answer is not an error here."""
    model = llm.with_structured_output(Questions, include_raw=True)
    request = f"BAŞLIK: {title}\nPARÇALAR: {', '.join(names)}\n\nBULUŞ\n{text[:MAX_TEXT]}"
    answer = model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(request)])["parsed"]
    questions = list(dict.fromkeys(q.strip() for q in answer.questions if q.strip().endswith("?"))) if answer else []
    return [Question(part=next((n for n in names if mentions(q, n)), ""), kind="general", question=q) for q in questions[:MAX_FROM_MODEL]]


def write_questions(llm: BaseChatModel, title: str, text: str, elements: list[TechnicalElement]) -> list[Question]:
    missing = [question for element in elements for question in questions_about(element, text)]
    return missing + ask_model(llm, title, text, [element.name for element in elements])


def is_useful(part: str, answer: str) -> bool:
    """'bilinmiyor' says nothing, and 'evet' cannot be understood without its question."""
    return not is_unknown(answer) and (bool(part) or len(answer.split()) > 2)


def answer_sentences(part: str, answer: str) -> list[str]:
    """Every sentence names its part, so that it is found again as a source: 'Yatak elemanı: tutucuların arasında.'"""
    return [s if not part or mentions(s, part) else f"{part[:1].upper()}{part[1:]}: {s}" for s in split_sentences(answer)]


def statements(text: str) -> str:
    """What the inventor said in a question and answer document of any form, without the questions.

    A question must not become a sentence of the invention: "Yay çelik mi?" does not say that it is.
    """
    kept = []
    for line in text.splitlines():
        if ASKED.match(line) and not ANSWERED.search(line):
            continue
        line = ANSWERED.sub("", line, count=1) if ANSWERED.match(line) else line
        said = " ".join(s for s in re.split(r"(?<=[.!?])\s+", line.strip()) if not s.endswith("?"))
        if len(said.split()) > 2:  # headings and "Evet." say nothing without their question
            kept.append(said if said.endswith((".", "!", ":", ";")) else f"{said}.")
    return "\n".join(kept)
