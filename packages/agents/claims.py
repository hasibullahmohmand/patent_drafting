"""Claim agent: turns approved definitions into a numbered claim set.

The model only proposes which parts belong in the independent claim; the expert can change it.
The claims themselves are put together by code from the approved definitions, so no feature
can be added, lost or reworded on the way:

    1. <known parts> içeren, <new parts> ile karakterize edilen bir <title> (1).
    2. <part> ile karakterize edilen İstem 1'deki gibi bir <title> (1).

or, if the expert prefers the two-part form:

    1. <known parts> içeren bir <title> (1) olup, özelliği; <new parts> içermesidir.
    2. İstem 1'e göre bir <title> (1) olup, özelliği; <part> içermesidir.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.invention_analysis import ORDINALS, find_name, same_name
from packages.domain.schemas import Claim, Schema
from packages.rag.corporate_search import normalize

MAX_ATTEMPTS = 2
Style = Literal["characterized", "two_part"]
TITLE_NUMERAL = "1"
LOCATIVE = {0: "daki", 1: "deki", 2: "deki", 3: "teki", 4: "teki", 5: "teki", 6: "daki", 7: "deki", 8: "deki", 9: "daki"}
LOCATIVE_TENS = {10: "daki", 20: "deki", 30: "daki", 40: "taki", 50: "deki", 60: "taki", 70: "teki", 80: "deki", 90: "daki"}
DATIVE = {0: "a", 1: "e", 2: "ye", 3: "e", 4: "e", 5: "e", 6: "ya", 7: "ye", 8: "e", 9: "a"}
DATIVE_TENS = {10: "a", 20: "ye", 30: "a", 40: "a", 50: "ye", 60: "a", 70: "e", 80: "e", 90: "a"}

PLAN_PROMPT = """Sen bir patent mühendisine istem planlamada yardım eden bir asistansın.
Parçaları ikiye ayır:
- independent: Buluşun amacına ulaşması için mutlaka gereken parçalar. Bunlar bağımsız istemde yer alır.
- new: Bağımsız istemdeki parçalardan, anlatılan sorunu asıl çözen yeni parçalar. En az bir tane yaz.

Kurallar:
1. Yalnızca PARÇALAR listesindeki adları, harfi harfine kullan.
2. Olmasa da buluşun çalışacağı parçaları (sensör, bağlayıcı, ek ayar gibi) independent listesine yazma.
3. Bağımsız istem ne kadar az parça içerirse koruma o kadar geniş olur."""


class ClaimPlan(Schema):
    """Which parts are essential, and which of those are new."""

    independent: list[str] = Field(min_length=1)
    new: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ApprovedDefinition:
    """A definition chosen by the expert. A part may have more than one."""

    name: str
    text: str
    source_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ClaimSet:
    claims: list[Claim]
    references: dict[str, str]  # numeral -> element name
    problems: list[str] = field(default_factory=list)  # for the expert, never hidden


def suggest_plan(llm: BaseChatModel, title: str, invention: str, names: list[str]) -> ClaimPlan:
    """Ask the model for a first proposal. Names that we do not know are ignored."""
    model = llm.with_structured_output(ClaimPlan, include_raw=True)
    request = f"BAŞLIK: {title}\n\nBULUŞ\n{invention}\n\nPARÇALAR\n" + "\n".join(f"- {name}" for name in names)
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke([SystemMessage(PLAN_PROMPT), HumanMessage(request)])["parsed"]
        if answer is None:
            continue

        def known(chosen: list[str]) -> list[str]:
            return [n for n in names if any(same_name(n, c) or same_name(c, n) for c in chosen)]

        new = known(answer.new)
        independent = known([*answer.independent, *new])
        if independent:
            return ClaimPlan(independent=independent, new=new or independent[-1:])
    raise ValueError("The model gave no usable claim plan.")


def number_elements(names: list[str]) -> dict[str, str]:
    """(1) is the invention itself, its parts start at (2)."""
    return {str(number): name for number, name in enumerate(dict.fromkeys(names), start=2)}


def element_spans(text: str, names: list[str]) -> list[tuple[int, int, str]]:
    """(start, end, name) of every part in the text; longer names win: 'kanat flanşı' before 'kanat'."""
    tokens = list(re.finditer(r"\w+", text))
    tokens_normal = [normalize(token.group()) for token in tokens]
    taken: set[int] = set()
    spans = []
    for name in sorted(names, key=lambda n: (-len(n.split()), -len(n))):
        size = len(re.findall(r"\w+", normalize(name)))
        for i in find_name(tokens_normal, name):
            position = set(range(i, i + size))
            if not taken & position:
                taken |= position
                spans.append((tokens[i].start(), tokens[i + size - 1].end(), name))
    return sorted(spans)


def add_numerals(text: str, references: dict[str, str]) -> str:
    """'gövdenin üzerindeki kanat' -> 'gövdenin (2) üzerindeki kanat (3)'."""
    numeral = {name: number for number, name in references.items()}
    for _, end, name in reversed(element_spans(text, list(numeral))):
        if not re.match(rf"\s*\({numeral[name]}\)", text[end:]):  # 'somun (locknut)' still needs a numeral
            text = f"{text[:end]} ({numeral[name]}){text[end:]}"
    return text


def mentioned(text: str, names: list[str]) -> list[str]:
    return list(dict.fromkeys(name for _, _, name in element_spans(text, names)))


def in_reading_order(items: list[ApprovedDefinition], known: set[str], names: list[str]) -> list[ApprovedDefinition]:
    """A part should be introduced before another definition uses it.

    Two parts that describe each other (body <-> pump on the body) cannot both come first.
    They keep the order of the expert's list.
    """
    uses = {d.name: set(mentioned(d.text, names)) - {d.name} - known for d in items}

    def needs(name: str) -> set[str]:
        """Everything that the definition uses, directly or through other parts."""
        found, open_names = set(), [name]
        while open_names:
            new = uses.get(open_names.pop(), set()) - found
            found |= new
            open_names += new
        return found

    all_needs = {name: needs(name) for name in uses}
    waiting, ordered, done = list(items), [], set()
    while waiting:
        ready = next(d for d in waiting if all(
            other in done or other not in uses or d.name in all_needs[other] for other in uses[d.name]))
        waiting.remove(ready)
        ordered.append(ready)
        done.add(ready.name)
    return ordered


def unclear_names(text: str, names: list[str]) -> list[str]:
    """'iki tutucu' if the parts are 'birinci tutucu' and 'ikinci tutucu': no numeral can be added."""
    endings = {name.split(" ", 1)[1] for name in names if name.startswith(ORDINALS) and " " in name} - set(names)
    return [name for name in mentioned(text, [*names, *endings]) if name in endings]


def add_used_parts(plan: ClaimPlan, definitions: list[ApprovedDefinition]) -> ClaimPlan:
    """Claim 1 must also introduce every part that its own definitions mention.

    In the public patents these are the parts that the model misses most often.
    """
    names = list(dict.fromkeys(d.name for d in definitions))
    text = {d.name: clean(d.text) for d in reversed(definitions)}  # the first definition of each part
    needed = [name for name in plan.independent if name in text]
    for name in needed:  # grows while we read it
        needed += [other for other in mentioned(text[name], names) if other not in needed]
    return ClaimPlan(independent=[n for n in names if n in needed] or plan.independent, new=plan.new)


def capital(text: str) -> str:
    return {"i": "İ", "ı": "I"}.get(text[0], text[0].upper()) + text[1:] if text else text


def small(text: str) -> str:
    """Lower the first letter unless the word is an abbreviation like FPGA."""
    if not text or text[:2].isupper():
        return text
    return {"İ": "i", "I": "ı"}.get(text[0], text[0].lower()) + text[1:]


def clean(text: str) -> str:
    """The definition without old numerals and the final full stop."""
    return small(re.sub(r"\s*\((?:\d+\w?|[A-Z]{1,2})\)", "", text).strip(" .,;"))


def claim_reference(number: int, ones: dict[int, str], tens: dict[int, str]) -> str:
    ending = tens[number % 100] if number % 10 == 0 and number % 100 else ones[number % 10]
    return f"İstem {number}'{ending}"


def like_claim(number: int) -> str:
    """İstem 1'deki, İstem 3'teki, İstem 10'daki."""
    return claim_reference(number, LOCATIVE, LOCATIVE_TENS)


def according_to_claim(number: int) -> str:
    """İstem 1'e, İstem 2'ye, İstem 6'ya."""
    return claim_reference(number, DATIVE, DATIVE_TENS)


def with_partner(items: list[ApprovedDefinition], names: list[str]) -> list[list[ApprovedDefinition]]:
    """Two parts that describe each other ('mandal' on a 'pim', 'pim' with the 'mandal') share one claim.

    In two claims the first one would use a part that is not introduced yet.
    """
    left, groups = list(items), []
    while left:
        item = left.pop(0)
        partner = next((other for other in left if other.name != item.name and other.name in mentioned(item.text, names)
                        and item.name in mentioned(other.text, names)), None)
        if partner:
            left.remove(partner)
        groups.append([item, partner] if partner else [item])
    return groups


def write_claims(
    title: str, definitions: list[ApprovedDefinition], plan: ClaimPlan, style: Style = "characterized",
    general: dict | None = None,
) -> ClaimSet:
    """Put the claim set together. Every approved definition is used exactly once.

    `general` is a common name in claim 1 for parts that replace each other; each of them gets its own claim:
    '… en az bir kanca (7) şeklinde olan tutma elemanı (6) ile karakterize edilen İstem 1'deki gibi …'.
    """
    if general:
        definitions = [ApprovedDefinition(general["name"], general["text"]), *definitions]
    if not definitions:
        raise ValueError("There is no approved definition.")
    names = list(dict.fromkeys(d.name for d in definitions))
    title = " ".join(small(word) for word in title.split())
    first: list[ApprovedDefinition] = []
    later: list[ApprovedDefinition] = []
    for item in definitions:  # only the first definition of an essential part goes to claim 1
        essential = item.name in plan.independent and all(d.name != item.name for d in first)
        text, seen = clean(item.text), any(d.name == item.name for d in later)
        if general and item.name in general["members"] and not essential and not seen:
            text = f"{text} şeklinde olan {general['name']}"
        (first if essential else later).append(ApprovedDefinition(item.name, text))
    if not first:
        raise ValueError("The independent claim has no part.")

    known_parts = in_reading_order([d for d in first if d.name not in plan.new], set(), names)
    new_parts = in_reading_order([d for d in first if d.name in plan.new], {d.name for d in known_parts}, names)
    order = [d.name for d in known_parts + new_parts]
    later = in_reading_order(later, set(order), names)
    groups = with_partner(later, names)  # one claim each
    later = [item for group in groups for item in group]
    references = {TITLE_NUMERAL: title, **number_elements(order + [d.name for d in later])}
    parts_only = {number: name for number, name in references.items() if number != TITLE_NUMERAL}

    def joined(items: list[ApprovedDefinition]) -> str:
        return ", ".join(add_numerals(d.text, parts_only) for d in items)

    problems = []
    for item in known_parts + new_parts:
        for name in mentioned(item.text, names):
            if name not in order:
                problems.append(f"1. istemde '{item.name}' tanımı '{name}' unsurunu kullanıyor ama '{name}' bu istemde yok.")

    known, new = joined(known_parts), joined(new_parts)
    if style == "two_part" and new:
        start = f"{known} içeren " if known else ""
        text = f"{start}bir {title} ({TITLE_NUMERAL}) olup, özelliği; {new} içermesidir."
    else:
        start = f"{known} içeren{',' if new else ''} " if known else ""
        middle = f"{new} ile karakterize edilen " if new else ""
        text = f"{start}{middle}bir {title} ({TITLE_NUMERAL})."
    claims = [Claim(number=1, text=capital(text))]

    for number, items in [(1, known_parts + new_parts), *enumerate(groups, start=2)]:
        for item in items:
            for name in unclear_names(item.text, names):
                problems.append(f"{number}. istemde '{item.name}' tanımındaki '{name}' numara alamadı. Hangileri olduğunu yazın, "
                                f"örneğin 'birinci {name} ile ikinci {name}'.")

    introduced = dict.fromkeys(order, 1)  # part -> claim that introduces it
    available = {1: set(order)}  # claim -> every part that is known there
    for number, group in enumerate(groups, start=2):
        item = group[0]
        needed = {name for part in group for name in mentioned(part.text, names)} - {part.name for part in group}
        if item.name in introduced:
            needed.add(item.name)  # a second definition continues the claim that introduced the part
        closest = max((introduced[name] for name in needed if name in introduced), default=1)
        parent = next((claim for claim, parts in available.items() if needed <= parts), closest)
        for name in sorted(needed - available[parent]):
            problems.append(f"{number}. istem '{name}' unsurunu kullanıyor ama bağlı olduğu {parent}. istemde bu unsur yok.")
        if style == "two_part":
            text = f"{according_to_claim(parent)} göre bir {title} ({TITLE_NUMERAL}) olup, özelliği; {joined(group)} içermesidir."
        else:
            text = f"{joined(group)} ile karakterize edilen {like_claim(parent)} gibi bir {title} ({TITLE_NUMERAL})."
        claims.append(Claim(number=number, depends_on=parent, text=capital(text)))
        for part in group:
            introduced.setdefault(part.name, number)
        available[number] = available[parent] | {part.name for part in group}
    return ClaimSet(claims, references, problems)
