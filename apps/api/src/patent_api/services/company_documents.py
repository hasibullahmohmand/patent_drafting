"""Read the two company templates: the invention disclosure form and the research report.

Only the parts about the invention are taken. Names and signatures of the form, and the search
queries, classes and descriptions of other patents in the report never reach the model.
"""

import re

from packages.rag.corporate_search import normalize, remove_reference_numbers
from packages.domain.research import ResearchFeature, combined_decision

GAP = r"[\s\S]{0,400}?"
KNOWN = re.compile(rf"tekniğin\s+bilinen\s+durumunu\s+ve{GAP}açıklayınız\.?(?:\s*\([^)]*\))?", re.IGNORECASE)
NEW = re.compile(r"buluşunuzun,?\s+tekniğin\s+bil\w+\s+durumundan\s+farklı\s+olan\s+unsurlarını\s+açıklayınız\.?", re.IGNORECASE)
PICTURES = re.compile(r"buluşunuza\s+ait\s+fotoğraf", re.IGNORECASE)
SIGNATURE = re.compile(r"buluş\s+sahibinin", re.IGNORECASE)

KNOWN_QUESTION = re.compile(r"tekniğin\s+bilinen\s+durumunu\s+ve", re.IGNORECASE)
NEW_QUESTION = re.compile(r"farklı\s+olan\s+unsurlarını\s+açıklayınız", re.IGNORECASE)

ELEMENTS = re.compile(r"buluşta\s+yer\s+alan\s+unsurlar\s+aşağıdaki\s+gibidir\s*:?", re.IGNORECASE)
LIST_END = re.compile(r"\s*(şekil\s*\d|türk\s+patent)|.*sınai\s+mülkiyet|.*mevcut\s+buluş", re.IGNORECASE)
HEADING = re.compile(r"[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ ]{3,}")
TITLE = re.compile(r"[“\"]([^”\"]{5,200})[”\"]\s+ile\s+ilgili\s+buluş")
THIS_VERDICT = re.compile(r"ilgili\s+unsurun\s+(yenilik[^.;\d]*)", re.IGNORECASE)  # below the title of an element
DOCUMENT = re.compile(r"\b(?:US|EP|WO|DE|FR|GB|CN|JP|KR|ES|RU|TR|CA|IT)\s?\d{5,}\s?[A-Z]?\d?\b")
SUBJECT = re.compile(
    r"\b((?:\d{1,2}\.\s+|\d{1,2}\.?\s*(?:,\s*|ve\s+))*\d{1,2}\.?)\s*"
    r"(?:numaralı\s+)?(?:teknik\s+)?unsur(?:ların|ları|lar|un)?\b", re.IGNORECASE)


def read_form(text: str) -> str | None:
    """What the inventor wrote under the two questions about the invention, or None if it is not the form."""
    known, new = KNOWN.search(text), NEW.search(text)
    if not (known and new):
        return None
    ends = [m.start() for m in (PICTURES.search(text, new.end()), SIGNATURE.search(text, new.end())) if m]
    parts = [text[known.end() : new.start()], text[new.end() : min(ends, default=len(text))]]
    return "\n\n".join(clean(part) for part in parts if clean(part))


def clean(part: str) -> str:
    """Without repeated label cells (' | ') and empty lines."""
    lines = [line.strip(" |:\t") for line in part.splitlines()]
    return "\n".join(line for line in lines if line)


def is_new(verdict: str) -> bool | None:
    return combined_decision(*decision_pair(verdict))


def decision_pair(verdict: str) -> tuple[bool | None, bool | None]:
    text = normalize(verdict)

    def value(verb: str) -> bool:
        return not bool(re.search(r"içermedi|içermem|içermiyor|içermez|içermey|taşımadı|taşımam|taşımıyor|taşımaz|bulunmad|bulunmam|bulunmuyor|yok", verb))

    verb = r"(içer\w*|taşı\w*|bulun\w*|yok\w*)"
    joint = re.search(r"yenilik\s+ve\s+buluş\s+basamağı\s+" + verb, text)
    novelty = inventive = value(joint[1]) if joint else None
    first = re.search(r"yenilik\s+" + verb, text)
    second = re.search(r"buluş\s+basamağı\s+" + verb, text)
    if first:
        novelty = value(first[1])
    if second:
        inventive = value(second[1])
    return novelty, inventive


def read_report(text: str) -> dict | None:
    """Summary, elements with the verdict of the expert, and the documents that were compared."""
    start = ELEMENTS.search(text)
    if not start:
        return None
    elements = []
    for line in text[start.end() :].splitlines():
        if not line.strip():
            continue
        if LIST_END.match(line) or HEADING.fullmatch(line.strip()):
            break
        elements.append(remove_reference_numbers(re.sub(r"^\s*(\d{1,2}[.)]|[-•])\s*", "", line)).strip())
    after = text[start.end() :]
    decisions: dict[int, dict] = {}
    titles = [normalize(remove_reference_numbers(element))[:40] for element in elements]
    current = 0
    current_documents: list[str] = []

    def record(number: int, verdict: str, combination: list[int]) -> None:
        novelty, inventive = decision_pair(verdict)
        if number < 1 or number > len(elements) or (novelty is None and inventive is None):
            return
        previous = decisions.get(number, {})
        conflicts = list(previous.get("conflicts", []))
        for key, incoming in (("novelty", novelty), ("inventive_step", inventive)):
            if previous.get(key) is not None and incoming is not None and previous[key] != incoming:
                conflicts = list(dict.fromkeys([*conflicts, previous["verdict"], verdict.strip()]))
        decisions[number] = {
            "novelty": novelty if novelty is not None else previous.get("novelty"),
            "inventive_step": inventive if inventive is not None else previous.get("inventive_step"),
            "verdict": verdict.strip(), "combination": combination or previous.get("combination", []),
            "conflicts": conflicts, "review_required": bool(conflicts),
            "documents": list(dict.fromkeys([*previous.get("documents", []), *current_documents])),
        }

    for line in after.splitlines()[len(elements) + 1 :]:
        begin = normalize(remove_reference_numbers(line))[:40]
        if begin in titles:
            current = titles.index(begin) + 1
            current_documents = []
        if current:
            current_documents = list(dict.fromkeys([*current_documents, *(re.sub(r"\s", "", d) for d in DOCUMENT.findall(line))]))
        mentions = list(SUBJECT.finditer(line))
        subjects = [m for m in mentions if not re.match(r"\s+ile(?:\s+birlikte)?\b", line[m.end():], re.IGNORECASE)]
        for i, match in enumerate(subjects):
            end = subjects[i + 1].start() if i + 1 < len(subjects) else len(line)
            verdict = line[match.end():end]
            combination = [int(n) for m in mentions if match.end() <= m.start() < end for n in re.findall(r"\d+", m[1])]
            for number in re.findall(r"\d+", match[1]):
                record(int(number), verdict, combination)
        if current:
            for match in THIS_VERDICT.finditer(line):
                record(current, match[1], [])
    summary = [line.strip() for line in text[: start.start()].splitlines()
               if line.strip() and not HEADING.fullmatch(line.strip())]
    title = TITLE.search(after)
    return {
        "title": title[1].strip() if title else "",
        "text": "\n".join([*(remove_reference_numbers(line) for line in summary), *elements]),
        "elements": [ResearchFeature(number=n, text=e, **decisions.get(n, {})).model_dump()
                     for n, e in enumerate(elements, start=1)],
        "documents": list(dict.fromkeys(re.sub(r"\s", "", d) for d in DOCUMENT.findall(after)))[:15],
        "review_note": "Nihai karar fikri haklar kurulunda alınacaktır." if re.search(r"nihai karar.*kurul", text, re.IGNORECASE) else "",
    }
