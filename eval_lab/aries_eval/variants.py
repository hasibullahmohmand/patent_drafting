"""The application's own prompt files as variants, measured on the same cases as the lab's."""

import json
import re

from pydantic import BaseModel, Field

from . import config, prompts
from .cases import Case
from .corpus import Definition
from .llm import Model
from .text import strip_numerals

EXTRACTION = {"lab": "laboratuvar", "v1": "uygulama v1 (eski)", "v2": "uygulama v2 (yeni)"}
DEFINITIONS = {
    "lab": "laboratuvar: genel, sonra özgü",
    "karma": "tek istek: eski tanımlar ve buluş birlikte",
    "uygulama": "iki ayrı dal ve birleştirme",
}

MIXED = """Sen patent tarifnamesi yazan bir uzmansın. Sana bir buluşun metni, unsurların adları ve
kurumun eski tarifnamelerinden benzer tanımlar verilecek. Her unsur için bu buluştaki tanımını yaz.

Kurallar:
- Tek cümle, tarifname dilinde; unsurun adıyla bitir. Referans numarası yazma.
- Eski tanımların dilinden yararlan, ama buluşun metninde olmayan bilgi ekleme.
- Metin bir unsur için yeterli değilse definition boş kalsın.
- evidence: dayandığın paragrafların numaraları."""

_ID = re.compile(r"\s*\[E\d+\]")


class AppElement(BaseModel):
    canonical_name: str
    technical_function: str | None = None
    span_ids: list[str] = Field(default_factory=list)
    quotes: list[str] = Field(default_factory=list)
    figure_file: str | None = None


class AppExtraction(BaseModel):
    elements: list[AppElement]


class AppGeneral(BaseModel):
    sufficient: bool
    general_definition: str | None = None
    used_definition_ids: list[int] = Field(default_factory=list)


class AppCase(BaseModel):
    sufficient: bool
    case_definition: str | None = None
    quotes: list[str] = Field(default_factory=list)


class AppSynthesis(BaseModel):
    definition: str


def app_prompt(name: str, version: str) -> str:
    path = config.REPO / "packages" / "prompts" / f"{name}.{version}.md"
    if not path.exists():
        raise SystemExit(f"Uygulamanın prompt dosyası bulunamadı: {path}")
    return path.read_text(encoding="utf-8").strip()


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def quoted(element: AppElement, case: Case) -> bool:
    """The application's rule: an element without a quote found in the source is dropped."""
    source = _plain(case.text)
    return any(_plain(q) and _plain(q) in source for q in element.quotes)


def extract(model: Model, case: Case, version: str, repetition: int) -> list[AppElement]:
    user = f"Buluşun başlığı: {case.title}\n\n{case.numbered()}"
    if case.figures:
        user += "\n\nEkli çizimler: " + ", ".join(p.name for p in case.figure_paths)
    found = model.ask(
        app_prompt("technical_extraction", version),
        user,
        AppExtraction,
        repetition=repetition,
        images=case.figure_paths,
    ).elements
    if version == "v1":
        return found
    names = {p.name for p in case.figure_paths}
    return [e for e in found if quoted(e, case) or e.figure_file in names]


def general(
    model: Model, name: str, function: str, sources: list[Definition], repetition: int
) -> tuple[str, list[int]]:
    if not sources:
        return "", []
    records = [
        {"definition_id": i, "unsur": d.name, "tanım": strip_numerals(d.text)}
        for i, d in enumerate(sources, start=1)
    ]
    user = json.dumps(
        {"hedef_unsur": name, "görev_ipucu": function, "eski_tanımlar": records},
        ensure_ascii=False,
        indent=1,
    )
    out = model.ask(app_prompt("general_definition", "v1"), user, AppGeneral, repetition=repetition)
    used = [i for i in out.used_definition_ids if 1 <= i <= len(sources)]
    text = (out.general_definition or "").strip()
    return (text, used) if out.sufficient and used else ("", used)


def specific(
    model: Model, case: Case, names: list[str], general_text: dict[str, str], repetition: int
) -> dict[str, str]:
    """Case branch without corporate text, then the join; one element at a time."""
    ids = {name: f"E{n:02d}" for n, name in enumerate(names, start=1)}
    listing = "\n".join(f"[{i}] {name}" for name, i in ids.items())
    written: dict[str, str] = {}
    for name in names:
        target = f"Hedef unsur: {name} [{ids[name]}]\n\nUnsurlar:\n{listing}"
        own = model.ask(
            app_prompt("case_definition", "v1"),
            f"{target}\n\nKaynak:\n{case.numbered()}",
            AppCase,
            repetition=repetition,
        )
        text = (own.case_definition or "").strip()
        if text:
            user = f"{target}\n\nGenel tanım: {general_text.get(name) or '-'}\nÖzgü tanım: {text}"
            joined = model.ask(
                app_prompt("definition_synthesis", "v1"), user, AppSynthesis, repetition=repetition
            )
            text = _ID.sub("", joined.definition).strip()
        written[name] = text
    return written


def mixed_request(case: Case, candidates: dict[str, list[Definition]]) -> tuple[str, str]:
    lines = []
    for name, sources in candidates.items():
        lines.append(f"- {name}:")
        lines += [f"  eski tanım ({d.title}): {strip_numerals(d.text)}" for d in sources]
    return MIXED, f"{case.title}\n\n{case.numbered()}\n\nUnsurlar:\n" + "\n".join(lines)


def fingerprint(extraction: str, definitions: str) -> str:
    """What an experiment really used, for the comparison of two experiments."""
    return f"{prompts.fingerprint()}, çıkarım: {extraction}, tanım: {definitions}"
