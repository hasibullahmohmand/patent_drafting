"""Prepare the list of parts, so that the expert only has to look at it and approve.

Reports use English names ("bearing") and list a region of a part as a part of its own. The model proposes
a Turkish name and says which rows are not needed. The code decides which proposals are allowed:
- a name that the earlier patents already use is never changed,
- nothing is deleted: a row that is not needed is only not ticked, with the reason,
- a small model may only choose names that the earlier patents use, and may not take rows out.
"""

import re
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import Field

from packages.agents.claims import element_spans
from packages.agents.duplicates import bracket_groups, join_duplicates
from packages.agents.invention_analysis import WHOLE, ask, mentions, split_sentences, words
from packages.agents.questions import says_nothing
from packages.domain.schemas import Schema, TechnicalElement
from packages.rag.corporate_search import normalize

MAX_WORDS = 4
SUGGESTED = 6  # corporate names shown to the model for one part

TIDY_PROMPT = """Sen bir patent uzmanına yardım eden bir asistansın. Bir buluşun parça listesini düzenliyorsun.
Her satır için şunları yaz:
- number: Satırın numarası.
- name: Parçanın patentte kullanılacak Türkçe adı. Ad zaten iyi bir Türkçe adsa aynen yaz.
- status: "part" (ayrı bir parça), "same" (listedeki başka bir satırla aynı parça) veya "region" (listedeki başka bir parçanın yalnızca bir bölgesi).
- function: Parçanın işi. Cümlede bu listeden değiştirdiğin bir ad geçiyorsa yeni adıyla yaz, başka hiçbir şeyi değiştirme.
- other: status "same" veya "region" ise öbür satırın numarası, değilse 0.

Kurallar:
1. İngilizce veya yarı İngilizce adları Türkçeye çevir. Örnek: "bearing" -> "rulman", "cover plate" -> "kapak plakası".
2. BELGEDEKİ DİĞER ADI verildiyse ve Türkçeyse onu kullan. Yoksa KURUMSAL ADLAR verildiyse ve biri bu parçayı doğru anlatıyorsa onu seç. Uymuyorsa hiçbirini seçme.
3. Ad kısa olsun: "geçmeli kapak kısmı" yerine "kapak". Ama iki ayrı parçayı aynı veya karışacak kadar yakın adla yazma: biri "hazne" ise öbürü "döner hazne" olmasın.
4. Birbirinin alternatifi olan parçalar aynı parça değildir, ikisi de "part".
5. Açıklık, kanal, delik gibi bir işi olan yerler "part" sayılır. Emin değilsen "part" yaz."""


class TidyRow(Schema):
    number: int
    name: str = Field(min_length=1)
    function: str = ""
    status: Literal["part", "same", "region"] = "part"
    other: int = 0


class TidyList(Schema):
    rows: list[TidyRow] = Field(min_length=1)


def request_text(title: str, parts: list[TechnicalElement], corporate: dict[str, list[str]], other_names: dict[str, str]) -> str:
    lines = [f"BULUŞ: {title}", "", "PARÇALAR"]
    for number, part in enumerate(parts, start=1):
        lines.append(f"{number}. {part.name}: {part.function} (Metinde: {part.evidence[:200]})")
        if other_names.get(part.name):
            lines.append(f"   BELGEDEKİ DİĞER ADI: {other_names[part.name]}")
        if corporate.get(part.name):
            lines.append(f"   KURUMSAL ADLAR: {', '.join(corporate[part.name])}")
    return "\n".join(lines)


def tidy_parts(llm: BaseChatModel, title: str, parts: list[TechnicalElement], search, exclude: set[str], *,
               large_model: bool, text: str = "", fixed: frozenset[str] = frozenset()) -> tuple[list[TechnicalElement], dict[str, str]]:
    """(parts with their proposed names, {name of a part that is not needed: reason}).

    The names in `fixed` are already approved by the expert, so nothing is proposed for them.
    """
    used = search.names_in_use([p.name for p in parts], 1)
    unusual = [p for p in parts if p.name not in used and p.name not in fixed]
    if not unusual and not large_model:
        return parts, {}
    other_names = {}  # 'bucket (kova)' in the document
    for name, explained in bracket_groups(text, [p.name for p in unusual]):
        other_names.setdefault(name, " ".join(sorted(explained - set(words(name)))))
    corporate = {}
    for part in unusual:
        others = [p.name for p in parts if p is not part]
        records = search.search(part.name, title, others, function=part.function, exclude_patents=exclude, limit=30)
        corporate[part.name] = list(dict.fromkeys(normalize(r.element_name) for r in records))[:SUGGESTED]
    try:
        rows = {row.number: row for row in ask(llm, TidyList, TIDY_PROMPT, request_text(title, parts, corporate, other_names)).rows}
    except ValueError:
        return parts, {}  # only a help; the expert can still do everything by hand

    wanted = {part.name: normalize(rows[number].name) for number, part in enumerate(parts, start=1) if number in rows}
    known = search.names_in_use(list(wanted.values()), 1)
    left_out: dict[int, tuple[int, str]] = {}
    if large_model:
        for number, part in enumerate(parts, start=1):
            row = rows.get(number)
            if not row or part.name in fixed or row.status == "part" or row.other == number or not 1 <= row.other <= len(parts) or row.other in left_out:
                continue
            if number in {other for other, _ in left_out.values()}:
                continue  # another row already points to this one
            if row.status == "region" and part.report_numbers:
                continue  # the report writes about it, so the expert decides
            left_out[number] = (row.other, row.status)

    taken = {part.name for part in parts}
    result = []
    for number, part in enumerate(parts, start=1):
        name = wanted.get(part.name, part.name)
        allowed = (part in unusual and number not in left_out and name not in taken and len(name.split()) <= MAX_WORDS
                   and re.fullmatch(r"[a-zçğıöşüâîû -]+", name) and (large_model or name in known))
        if allowed:
            taken.add(name)
            part = part.model_copy(update={"name": name, "text_name": part.name})
        result.append(part)
    renamed = [part.text_name for part in result if part.text_name]
    for number, part in enumerate(result, start=1):  # 'Yağı sump'a iletir.' -> 'Yağı hazneye iletir.'
        new = rows[number].function.strip() if number in rows else ""
        if part.name not in fixed and any(mentions(part.function, old) for old in renamed) and new and len(new) <= 1.5 * len(part.function) and not any(mentions(new, old) for old in renamed):
            result[number - 1] = part.model_copy(update={"function": new})
    for number, (other, status) in left_out.items():
        main = result[other - 1]
        if status == "same":  # what the report says about this row belongs to the other name of the part
            main = result[other - 1] = main.model_copy(update={
                "report_numbers": sorted({*main.report_numbers, *result[number - 1].report_numbers}),
                "role": main.role or result[number - 1].role})
    reasons = {result[n - 1].name: f"“{result[other - 1].name}” ile aynı parça" if status == "same" else f"“{result[other - 1].name}” parçasının bir bölgesi"
               for n, (other, status) in left_out.items()}
    return result, reasons


def tidy_new_parts(llm: BaseChatModel, title: str, known: list[TechnicalElement], new: list[TechnicalElement], search,
                   exclude: set[str], *, large_model: bool, text: str) -> tuple[list[TechnicalElement], dict[str, str]]:
    """(new parts from the answers, {name: reason not to tick it}). The answers name many things that are no parts."""
    kept = []
    for part in new:
        mine = set(words(part.name))
        if normalize(part.name) in WHOLE or any(mine <= {*words(old.name), *words(old.text_name)} for old in known if mentions(part.name, old.name)):
            continue  # 'sistem', or 'hazne sump' next to 'hazne (sump)'
        kept.append(part)
    joined = join_duplicates([*known, *kept], text)[0]
    kept = [part for part in kept if part.name in {p.name for p in joined}]
    if not kept:
        return [], {}
    fixed = frozenset(part.name for part in known)
    parts, left_out = tidy_parts(llm, title, [*known, *kept], search, exclude, large_model=large_model, text=text, fixed=fixed)
    parts = parts[len(known):]
    for part in parts:
        if says_nothing(part.function):
            left_out.setdefault(part.name, "Cevapta ne işe yaradığı yazmıyor")
    return parts, left_out


def capital(text: str) -> str:
    return {"i": "İ", "ı": "I"}.get(text[0], text[0].upper()) + text[1:]


def with_new_names(text: str, elements: list[dict]) -> str:
    """'Yağ sump'a akar.' -> 'Yağ hazne (sump)'a akar.', so that every later step finds the part under its new name."""
    renamed = {e["text_name"]: e["name"] for e in elements if e.get("text_name") and e["text_name"] != e["name"]}
    if not renamed:
        return text
    names = [*renamed, *(e["name"] for e in elements if e["name"] not in renamed)]  # 'cam kapağı' is not 'kapak'
    position = 0
    for sentence in split_sentences(text):
        changed = sentence
        for start, end, name in reversed(element_spans(sentence, names)):
            if name in renamed and not mentions(sentence, renamed[name]):
                new = renamed[name]
                if start == 0:  # a sentence is recognised by its capital letter
                    new = capital(new)
                changed = f"{changed[:start]}{new} ({changed[start:end]}){changed[end:]}"
        position = text.index(sentence, position)
        text = text[:position] + changed + text[position + len(sentence):]
        position += len(changed)
    return text


def renamed_again(text: str, before: list[dict], after: list[dict]) -> str:
    """The expert changed a proposed name later: 'kapak (cluster casing)' -> 'mahfaza (cluster casing)'."""
    new = {e["text_name"]: e["name"] for e in after if e.get("text_name")}
    for element in before:
        old = element.get("text_name")
        if old and new.get(old, element["name"]) != element["name"]:
            text = re.sub(rf"\b{re.escape(element['name'])} \((?={re.escape(old)})", lambda found: f"{capital(new[old]) if found[0][0].isupper() else new[old]} (", text, flags=re.IGNORECASE)
    return text


def without_old_names(text: str, elements: list[dict]) -> str:
    """The names of the document help to find a part, but they do not belong in a patent text."""
    for element in elements:
        if element.get("text_name"):
            old = r"\s+".join(re.escape(word) for word in element["text_name"].split())
            text = re.sub(rf"\s*\({old}\w*\)(?:['’]\w+)?", "", text, flags=re.IGNORECASE)
            text = re.sub(rf"\b\w+ \(({re.escape(element['name'])})\)(?:['’]\w+)?", r"\1", text, flags=re.IGNORECASE)  # 'kapak (mahfaza)'
    return text
