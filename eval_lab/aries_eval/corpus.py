"""The corporate knowledge base: approved patents and their numbered elements."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl

from .text import name_key, strip_numerals

CASE_ID = re.compile(r"P\d{4}")


@dataclass(frozen=True)
class Definition:
    id: int
    patent: str
    case_id: str
    title: str
    numeral: str
    name: str
    text: str


@dataclass
class Patent:
    file: str
    case_id: str
    title: str
    definitions: list[Definition] = field(default_factory=list)

    @property
    def element_names(self) -> list[str]:
        return list(dict.fromkeys(d.name for d in self.definitions))

    @property
    def names(self) -> set[str]:
        return {name_key(d.name) for d in self.definitions}

    @property
    def texts(self) -> set[str]:
        return {" ".join(d.text.casefold().split()) for d in self.definitions}

    def document(self) -> str:
        """What the patent-level search reads: title, element names, first definitions."""
        lines = [f"{self.title}. Unsurlar: {', '.join(self.element_names)}."]
        lines += [strip_numerals(d.text) for d in self.definitions]
        return "\n".join(lines)[:2500]


class Corpus:
    def __init__(self, patents: list[Patent]) -> None:
        self.patents = patents

    @classmethod
    def load(cls, path: Path) -> "Corpus":
        sheet = openpyxl.load_workbook(path, read_only=True).active
        rows = sheet.iter_rows(values_only=True)
        col = {str(h).strip(): i for i, h in enumerate(next(rows))}
        grouped: dict[str, Patent] = {}
        for number, row in enumerate(rows, start=2):
            file, name, text = row[col["File Name"]], row[col["Unsur İsmi"]], row[col["Tanım"]]
            if not (file and name and text):
                continue
            match = CASE_ID.match(str(file))
            case_id = match.group(0) if match else str(file)
            title = str(row[col["Tarifname Başlığı"]] or "").strip()
            patent = grouped.setdefault(str(file), Patent(str(file), case_id, title))
            patent.definitions.append(
                Definition(
                    number,
                    str(file),
                    case_id,
                    title,
                    str(row[col["Unsur Referansı"]] or ""),
                    str(name).strip(),
                    str(text).strip(),
                )
            )
        return cls(list(grouped.values()))

    def without(self, case_id: str) -> "Corpus":
        """Hide the tested invention, otherwise the answer key would sit in the database."""
        own = [p for p in self.patents if p.case_id == case_id]
        hidden = {p.file for p in own}
        for patent in self.patents:
            # The same patent may be stored a second time under another file name.
            if any(
                len(patent.texts & o.texts) >= 0.5 * min(len(patent.texts), len(o.texts))
                for o in own
            ):
                hidden.add(patent.file)
        return Corpus([p for p in self.patents if p.file not in hidden])

    def gold(self, case_id: str) -> dict[str, list[Definition]]:
        """Element name -> its definitions in the patent that was really filed."""
        found: dict[str, list[Definition]] = defaultdict(list)
        for patent in self.patents:
            if patent.case_id == case_id:
                for d in patent.definitions:
                    found[d.name].append(d)
        return dict(found)
