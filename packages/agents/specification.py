"""Specification agent: drafts the description that supports the approved claims.

Everything that must agree with the claims is put together by code from the claims. The model
writes only two short paragraphs, the problem and the purpose, from the inventor's own text.
What the program cannot know (earlier patents, figures) stays as a visible note for the expert.
"""

import re
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.claims import TITLE_NUMERAL, small
from packages.agents.critic import SENTENCE_END, check_support
from packages.agents.element_definitions import new_words
from packages.agents.invention_analysis import mentions, split_sentences
from packages.domain.schemas import Claim, Schema

MAX_ATTEMPTS = 2
MAX_UNKNOWN = 1 / 3  # share of words that the inventor did not use
FORMAL_WORDS = """bu buluş buluşun amacı amaç amaçla ile ilgilidir mevcut bugünkü durum durumda teknik sorun sorunu
    gerekmektedir gerekir nedeniyle neden olmaktadır olur oluşmaktadır sağlamaktır sağlanmaktadır sağlamak
    gerçekleştirilmektedir önlemektir önlemek ayrıca ancak bunun yanında ise da de çok daha hem tarafından"""
FIGURES = "ŞEKİLLERİN KISA AÇIKLAMASI"
MAX_TEXT = 6000  # characters; the problem is told at the beginning of a report

SYSTEM_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Buluş metnine bakarak iki kısa paragraf yaz:
- problem: Bugünkü durumda yaşanan teknik sorun. En fazla üç cümle.
- purpose: Buluşun amacı. "Bu buluşun amacı" diye başlasın, en fazla iki cümle.

Kurallar:
1. Yalnızca metinde yazan bilgileri kullan. Ölçü, malzeme, yarar veya eski patent ekleme.
2. Resmî ve sade bir dil kullan. "Biz", "istiyoruz" gibi ifadeler yazma."""

MISSING_PROBLEM = "[UZMAN: Teknik sorunu yazın.]"
INVENTOR_SAYS = "[UZMAN: Teknik sorunu yazın. Buluşçunun sözü: “{}”]"
MISSING_DOCUMENTS = "[UZMAN: Araştırma raporundaki önceki teknik belgelerini ekleyin.]"
MISSING_PURPOSE = "[UZMAN: Buluşun amacını yazın.]"
BODIES = (  # the part of a claim that describes features, in both claim forms
    re.compile(r"özelliği; (?P<body>.*) içermesidir\.?$", re.DOTALL),
    re.compile(r"^(?P<body>.*) ile karakterize edilen İstem \d+", re.DOTALL),
)


class Background(Schema):
    problem: str = Field(min_length=1)
    purpose: str = Field(min_length=1)


@dataclass(frozen=True)
class Section:
    title: str
    paragraphs: list[str]
    warnings: list[str] = field(default_factory=list)


def keep_supported(paragraph: str, source: str) -> tuple[str, list[str]]:
    """(sentences based on the inventor's text, removed ones).

    A small critic does not notice an invented story about earlier products. Such a sentence
    is easy to recognise: many of its words are nowhere in the inventor's text.
    """
    kept, removed = [], []
    for sentence in SENTENCE_END.sub(lambda match: match.group().strip() + "\n", paragraph).split("\n"):
        count = len(set(re.findall(r"\w+", sentence.lower())))
        unknown = new_words(sentence, f"{source} {FORMAL_WORDS}")
        (removed if count and len(unknown) / count >= MAX_UNKNOWN else kept).append(sentence.strip())
    return " ".join(kept), removed


def without_own_parts(paragraph: str, own_parts: list[str]) -> tuple[str, list[str]]:
    """The problem must not describe the solution: a new part in the prior art would harm the patent."""
    sentences = split_sentences(paragraph)
    removed = [s for s in sentences if any(mentions(s, part) for part in own_parts)]
    return " ".join(s for s in sentences if s not in removed), removed


def write_background(llm: BaseChatModel, title: str, text: str, own_parts: list[str] = ()) -> tuple[Background | None, list[str]]:
    model = llm.with_structured_output(Background, include_raw=True)
    source = text[:MAX_TEXT]
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(f"BAŞLIK: {title}\n\nBULUŞ\n{source}")])["parsed"]
        if answer is not None:
            break
    else:
        return None, ["Model bu bölümü yazamadı."]
    (problem, bad), (purpose, also_bad) = keep_supported(answer.problem, source), keep_supported(answer.purpose, source)
    problem, own = without_own_parts(problem, own_parts)
    warnings = [f"Buluşun kendisini anlattığı için önceki teknikten çıkarıldı: “{sentence}”" for sentence in own]
    warnings += [f"Buluş metninde dayanağı olmadığı için çıkarıldı: “{sentence}”" for sentence in bad + also_bad]
    answer = Background(problem=problem or missing_problem(source, own_parts), purpose=purpose or MISSING_PURPOSE)
    try:
        issues = check_support(llm, f"{problem}\n{purpose}", source)
    except ValueError:
        return answer, [*warnings, "Denetçi bu bölümü kontrol edemedi."]
    for issue in issues:
        if unknown := new_words(issue.quote, f"{source} {FORMAL_WORDS}"):
            warnings.append(f"Buluş metninde geçmiyor: {', '.join(unknown)}")
    return answer, list(dict.fromkeys(warnings))


def missing_problem(text: str, own_parts: list[str]) -> str:
    """A note for the expert, with the first sentence of the inventor that is not about the solution."""
    sentence = next((s for s in split_sentences(text) if not any(mentions(s, part) for part in own_parts)), "")
    return INVENTOR_SAYS.format(sentence) if sentence else MISSING_PROBLEM


def claim_body(claim: Claim) -> str | None:
    """The features of a dependent claim, or None if the expert wrote it in another form."""
    found = next((match for pattern in BODIES if (match := pattern.search(claim.text))), None)
    return small(found["body"]) if found else None


def write_specification(
    llm: BaseChatModel, title: str, text: str, claims: list[Claim], references: dict[str, str],
    own_parts: list[str] = (), documents: list[str] = (),
) -> list[Section]:
    name = f"{references.get(TITLE_NUMERAL, title)}"
    background, warnings = write_background(llm, title, text, own_parts)
    problem = background.problem if background else missing_problem(text, own_parts)
    purpose = background.purpose if background else MISSING_PURPOSE

    details = [f"Buluş konusu {name} ({TITLE_NUMERAL}) aşağıdaki özelliklere sahiptir: {claims[0].text}"]
    for claim in claims[1:]:
        body = claim_body(claim)
        details.append(
            f"Buluşun bir uygulamasında, {name} ({TITLE_NUMERAL}), {body} içermektedir." if body
            else f"Buluşun bir uygulamasında: {claim.text}"
        )
    compare = f"[UZMAN: Raporda incelenen belgelerle farkı yazın: {', '.join(documents)}.]" if documents else MISSING_DOCUMENTS
    return [
        Section("TEKNİK ALAN", [f"Bu buluş, bir {name} ile ilgilidir."]),
        Section("ÖNCEKİ TEKNİK", [problem, compare], warnings),
        Section("BULUŞUN KISA AÇIKLAMASI", [purpose, f"Bu amaca ulaşmak için gerçekleştirilen buluş: {claims[0].text}"]),
        Section(FIGURES, ["[UZMAN: Çizimleri ve şekil açıklamalarını ekleyin.]"]),
        Section("PARÇA REFERANSLARI", [f"{number}. {element}" for number, element in references.items()]),
        Section("BULUŞUN DETAYLI AÇIKLAMASI", details),
    ]
