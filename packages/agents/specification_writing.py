"""Write the specification the way the corporation files it (6.12).

The model reads the whole documents, the drawings and the approved claims. It writes the
introduction in one request and the description of the claims in others, claim by claim, so that
no claim can be left without support. Numbers, figure references, the claims themselves and the
list of reference numerals come from the program.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from pydantic import Field

from packages.agents.claim_planning import _ID_RE, _NUMBER_RE, ClaimMaterial
from packages.agents.extraction import FigureInput
from packages.documents.parsing import SourceSpan
from packages.domain.base import DomainModel
from packages.drafting.claims import ClaimDraft, ClaimItem, lower_first, upper_first
from packages.drafting.specification import (
    PatentSpecificationDraft,
)

CLAIMS_PER_REQUEST = 6
_ROUNDS = 2
_FORBIDDEN_RE = re.compile(r"karakterize|\bistem\s+\d|yukarıdaki istem|\bşekil\b", re.IGNORECASE)
_SPAN_ID_RE = re.compile(r"\[?\bP\d{1,3}\b\]?")

Ask = Callable[[str, str, type[DomainModel], tuple[FigureInput, ...]], Any]


class SourcedParagraphLLM(DomainModel):
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = ()


class SpecificationIntroLLMOutput(DomainModel):
    technical_field: str = ""
    background: tuple[SourcedParagraphLLM, ...] = ()
    objectives: tuple[SourcedParagraphLLM, ...] = ()
    figures: tuple[str, ...] = ()
    abstract: str = ""


class DescribedClaimLLM(DomainModel):
    claim_number: int = Field(ge=1)
    summary: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    figure_numbers: tuple[int, ...] = ()


class SpecificationBodyLLMOutput(DomainModel):
    claims: tuple[DescribedClaimLLM, ...] = ()
    operating_principle: tuple[SourcedParagraphLLM, ...] = ()


class SpecificationWriter:
    """One specification: asks, checks every paragraph, and fills the sections of the draft."""

    def __init__(
        self,
        material: ClaimMaterial,
        claims: ClaimDraft,
        *,
        prior_spans: Sequence[SourceSpan] = (),
        figures: Sequence[FigureInput] = (),
    ) -> None:
        self.material = material
        self.claims = claims
        self.figures = tuple(figures)
        prior = {s.span_id for s in prior_spans}
        self._prior_ids = [
            f"P{n}" for n, s in enumerate(material.spans, start=1) if s.span_id in prior
        ]
        claim_texts = "\n".join(c.assembled_text for c in claims.claims)
        self._numbers = set(_NUMBER_RE.findall(f"{material.sources}\n{claim_texts}"))
        self.notes: dict[str, list[str]] = {}

    # -------------------------------------------------------------- requests

    def _request(self, **more: Any) -> str:
        return self.material.request(
            istemler=[
                {
                    "no": c.claim_number,
                    "metin": c.assembled_text,
                    "unsurlar": [
                        f"{self.material.name(i)} [{self.material.alias[i]}]"
                        for i in _elements(c)
                        if i in self.material.alias
                    ],
                }
                for c in self.claims.claims
            ],
            çizim_sayısı=len(self.figures),
            **({"önceki_teknik_cümleleri": self._prior_ids} if self._prior_ids else {}),
            **more,
        )

    def write(self, ask: Ask, base: PatentSpecificationDraft) -> PatentSpecificationDraft:
        """Fill the draft; a part that could not be written keeps its fixed text and says so."""
        written: dict[str, tuple[str, tuple[str, ...]]] = {}
        intro = ask("intro", self._request(), SpecificationIntroLLMOutput, self.figures)
        if intro is not None:
            written |= self._intro_sections(intro)
        written |= self._body_sections(ask)
        sections = []
        for section in base.sections:
            text, quotes = written.get(section.section_key, ("", ()))
            notes = tuple(self.notes.get(section.section_key, ()))
            if text:
                section = section.model_copy(
                    update={
                        "content": text,
                        "generated_text": text,
                        "quotes": quotes,
                        "notes": notes,
                    }
                )
            elif section.section_key in WRITTEN_SECTIONS:
                section = section.model_copy(
                    update={"notes": (*notes, "Bu bölüm yazılamadı; sabit kalıp kullanıldı.")}
                )
            sections.append(section)
        return base.model_copy(update={"sections": tuple(sections)})

    # -------------------------------------------------------------- checks

    def _note(self, section: str, text: str) -> None:
        self.notes.setdefault(section, []).append(text)

    def _plain(self, text: str) -> str:
        """Running text without ids of any kind."""
        return _tidy(_SPAN_ID_RE.sub(self._drop_known, _ID_RE.sub("", text)))

    def _drop_known(self, match: re.Match[str]) -> str:
        # "P0257" or a part number is content; only ids of the listed sentences go.
        return "" if self.material.document.ids([match[0].strip("[]")]) else match[0]

    def _numbered(self, text: str) -> str:
        cleaned = _SPAN_ID_RE.sub(self._drop_known, text)
        return _tidy(self.material.render(cleaned))

    def _invented_numbers(self, text: str) -> list[str]:
        found = _NUMBER_RE.findall(_ID_RE.sub("", text))
        return [n for n in dict.fromkeys(found) if n not in self._numbers]

    def _sourced(
        self, section: str, items: Iterable[SourcedParagraphLLM], *, numbered: bool = False
    ) -> tuple[str, tuple[str, ...]]:
        paragraphs: list[str] = []
        quotes: list[str] = []
        for item in items:
            text = self._numbered(item.text) if numbered else self._plain(item.text)
            found = self.material.quotes(item.span_ids)
            invented = self._invented_numbers(self._plain(item.text))
            if self.material.spans and not found:
                self._note(section, f"Kaynağı gösterilemediği için alınmadı: {_short(text)}")
            elif invented:
                self._note(
                    section,
                    f"Belgede olmayan sayı ({', '.join(invented)}) nedeniyle alınmadı: "
                    f"{_short(text)}",
                )
            else:
                paragraphs.append(_sentence(text))
                quotes.extend(found)
        return "\n".join(paragraphs), tuple(dict.fromkeys(quotes))

    # -------------------------------------------------------------- introduction

    def _intro_sections(
        self, intro: SpecificationIntroLLMOutput
    ) -> dict[str, tuple[str, tuple[str, ...]]]:
        out: dict[str, tuple[str, tuple[str, ...]]] = {}
        field = self._plain(intro.technical_field)
        if field and not self._invented_numbers(field):
            out["technical_field"] = (_sentence(field), ())
        for key, items in (
            ("background", intro.background),
            ("technical_problem_and_objective", intro.objectives),
        ):
            text, quotes = self._sourced(key, items)
            if text:
                out[key] = (text, quotes)
        if self.figures:
            subject = self._subject()
            lines = []
            for n, _figure in enumerate(self.figures, start=1):
                said = self._plain(intro.figures[n - 1]) if n <= len(intro.figures) else ""
                said = re.sub(r"^\s*şekil\s*\d*\s*[-–:.]?\s*", "", said, flags=re.IGNORECASE)
                if not said or self._invented_numbers(said):
                    said = f"Bir {subject} görünümüdür"
                    self._note(
                        "brief_description_of_drawings",
                        f"Şekil {n} açıklanamadı; ne gösterdiğini yazın.",
                    )
                lines.append(f"Şekil {n} – {_sentence(said)}")
            out["brief_description_of_drawings"] = ("\n".join(lines), ())
        abstract = self._numbered(intro.abstract)
        invented = self._invented_numbers(self._plain(intro.abstract))
        if not abstract or invented or len(abstract.split()) > ABSTRACT_WORDS:
            abstract = self._abstract_from_first_claim()
            if abstract:
                self._note("abstract", "Özet 1. istemden kuruldu.")
        if abstract:
            out["abstract"] = (_sentence(abstract), ())
        return out

    def _subject(self) -> str:
        first = self.claims.claims[0]
        name = _no_article(first.subject or self.material.snapshot.title)
        return re.sub(r"\s*\([^()]*\)$", "", name)

    def _abstract_from_first_claim(self) -> str:
        first = self.claims.claims[0]
        body = lower_first(", ".join(m.text.strip().rstrip(".") for m in first.modules))
        subject = _no_article(first.subject or self.material.snapshot.title)
        joined = f"Bu buluş, {body.replace(' içeren,', ',')} içeren bir {subject} ile ilgilidir."
        return joined if len(joined.split()) <= ABSTRACT_WORDS else ""

    # -------------------------------------------------------------- claims

    def _problems(self, item: DescribedClaimLLM, claim: ClaimItem) -> list[str]:
        problems: list[str] = []
        known = self.material.element_id
        mentioned = [known.get(m[1]) for m in _ID_RE.finditer(item.detail)]
        if None in mentioned:
            problems.append("bilinmeyen unsur kimliği var")
        missing = [
            self.material.name(i)
            for i in _elements(claim)
            if i in self.material.alias and i not in mentioned
        ]
        if missing:
            problems.append(f"ayrıntılı açıklamada anılmayan unsur: {', '.join(missing)}")
        both = f"{item.summary} {item.detail}"
        if _FORBIDDEN_RE.search(both):
            problems.append("istem numarası, “karakterize” veya “Şekil” yazılmış")
        invented = self._invented_numbers(self._plain(both))
        if invented:
            problems.append(f"belgelerde olmayan sayı: {', '.join(invented)}")
        return problems

    def _body_sections(self, ask: Ask) -> dict[str, tuple[str, tuple[str, ...]]]:
        claims = {c.claim_number: c for c in self.claims.claims}
        good: dict[int, DescribedClaimLLM] = {}
        principle: tuple[SourcedParagraphLLM, ...] = ()
        numbers = list(claims)
        for start in range(0, len(numbers), CLAIMS_PER_REQUEST):
            waiting = {n: "" for n in numbers[start : start + CLAIMS_PER_REQUEST]}
            for _round in range(_ROUNDS):
                question = self._request(
                    yazılacaklar=list(waiting), çalışma_şekli_istendi=start == 0 and not principle
                )
                wrong = "\n".join(f"- İstem {n}: {why}" for n, why in waiting.items() if why)
                if wrong:
                    question += f"\n\nBunların önceki hâli kurala uymadı, yeniden yaz:\n{wrong}"
                answer = ask("body", question, SpecificationBodyLLMOutput, self.figures)
                if answer is None:
                    break
                principle = principle or answer.operating_principle
                given = {c.claim_number: c for c in answer.claims}
                for number in list(waiting):
                    item = given.get(number)
                    problems = self._problems(item, claims[number]) if item else ["yazılmamış"]
                    if item is not None and not problems:
                        good[number] = item
                        del waiting[number]
                    else:
                        waiting[number] = "; ".join(problems)
                if not waiting:
                    break
            for number, why in waiting.items():
                key = _detail_key(claims[number])
                self._note(
                    key,
                    f"İstem {number} açıklanamadı ({why or 'yanıt alınamadı'}); istemin sözleri "
                    "kullanıldı.",
                )
        if not good:
            self.notes.pop("detailed_description", None)
            self.notes.pop("embodiments_and_alternatives", None)
            return {}

        summary: list[str] = []
        parts: dict[str, list[str]] = {"detailed_description": [], ALTERNATIVES: []}
        for number, claim in claims.items():
            item = good.get(number)
            if item is None:
                plain, detail = self._from_claim(claim)
            else:
                plain = self._plain(item.summary)
                detail = self._numbered(item.detail)
                shown = [n for n in dict.fromkeys(item.figure_numbers) if self._has_figure(n)]
                if shown:
                    named = ", ".join(f"Şekil {n}" for n in sorted(shown))
                    detail = f"{detail.rstrip('.')} ({named})"
            summary.append(_sentence(plain))
            parts[_detail_key(claim)].append(_sentence(detail))
        out = {
            "summary_of_invention": ("\n".join(summary), ()),
            "detailed_description": ("\n".join(parts["detailed_description"]), ()),
        }
        if parts[ALTERNATIVES]:
            out[ALTERNATIVES] = ("\n".join(parts[ALTERNATIVES]), ())
        text, quotes = self._sourced("operating_principle", principle, numbered=True)
        if text:
            out["operating_principle"] = (text, quotes)
        return out

    def _has_figure(self, number: int) -> bool:
        return 1 <= number <= len(self.figures)

    def _from_claim(self, claim: ClaimItem) -> tuple[str, str]:
        """The words of the claim as a sentence of the description."""
        subject = _no_article(claim.subject or self.material.snapshot.title)
        body = lower_first(", ".join(m.text.strip().rstrip(".") for m in claim.modules))
        body = body.replace(" içeren,", ",")
        if claim.is_independent:
            detail = f"{upper_first(subject)}, {body} içermektedir"
        else:
            detail = f"Buluşun bir uygulamasında, {subject}, {body} içermektedir"
        numerals = {self.material.number(i) for i in self.material.alias} - {""}
        plain = re.sub(r"\s*\(([^()\s]{1,6})\)", lambda m: "" if m[1] in numerals else m[0], detail)
        return plain, detail


ABSTRACT_WORDS = 150
ALTERNATIVES = "embodiments_and_alternatives"
WRITTEN_SECTIONS = frozenset(
    {
        "technical_field",
        "background",
        "technical_problem_and_objective",
        "summary_of_invention",
        "brief_description_of_drawings",
        "detailed_description",
        "operating_principle",
        ALTERNATIVES,
        "abstract",
    }
)


def _detail_key(claim: ClaimItem) -> str:
    return "detailed_description" if claim.is_independent else ALTERNATIVES


def _elements(claim: ClaimItem) -> tuple[str, ...]:
    return tuple(dict.fromkeys(i for m in claim.modules for i in m.element_ids))


def _no_article(name: str) -> str:
    return re.sub(r"^[Bb]ir\s+", "", name.strip())


def _tidy(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", " ".join(text.split())).strip()


def _sentence(text: str) -> str:
    text = upper_first(text.strip())
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _short(text: str) -> str:
    return text if len(text) <= 120 else f"{text[:117].rsplit(' ', 1)[0]}…"


def source_text(spans: Iterable[SourceSpan]) -> str:
    """The documents as plain text, for checks that look words and numbers up."""
    return "\n".join(s.text for s in spans)
