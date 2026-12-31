"""Test cases: a real research report as input, the filed patent's elements as answer key."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import docx
from docx.oxml.ns import qn

from .config import CASES
from .corpus import CASE_ID, Corpus
from .text import low

SECTION_END = re.compile(r"^(amaç|anahtar kelimeler)\b")
SKIP_SECTION = re.compile(r"^(amaç|anahtar kelimeler|sınıflandırma|kaynak(ça|lar)|referanslar)\b")
FEATURES = re.compile(r"^buluşta yer alan unsurların")
PRIOR_ART = re.compile(
    r"\b(US|EP|WO|CN|DE|GB|JP|FR|CA|ES|KR|RU|TR|FI|IT|AU)\s?\d{4}[\d/ ]{2,}[A-Z]?\d?\b"
    r"|patent dok[uü]man|menşeili"
)

# The company logo on the cover page of every report.
LOGO_SHA256 = "d9e11a10fb91532ea7b2769c3002f7161b7529f33c85fee0a50302f88f31945b"
PICTURES = {"image/png": ".png", "image/jpeg": ".jpg"}


@dataclass
class Case:
    case_id: str
    title: str
    source: str
    paragraphs: list[str]
    # Picture files beside the case file; sent only when an experiment asks for them.
    figures: list[str] = field(default_factory=list)

    @property
    def figure_paths(self) -> list[Path]:
        return [CASES / self.case_id / name for name in self.figures]

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)

    def numbered(self) -> str:
        return "\n".join(f"[p{i}] {p}" for i, p in enumerate(self.paragraphs, start=1))


def read_paragraphs(path: Path) -> list[str]:
    """Document text in reading order, tables included."""
    lines: list[str] = []
    for block in docx.Document(str(path)).iter_inner_content():
        if hasattr(block, "rows"):
            for row in block.rows:
                cells = list(dict.fromkeys(c.text.strip() for c in row.cells if c.text.strip()))
                lines += [line for cell in cells for line in cell.splitlines()]
        else:
            lines += block.text.splitlines()
    return [re.sub(r"\s+", " ", line).strip() for line in lines if line.strip()]


def save_figures(report: Path, folder: Path, limit: int = 6) -> list[str]:
    """Pictures of our invention: those before the first section about other patents."""
    document = docx.Document(str(report))
    names: list[str] = []
    for paragraph in document.element.body.iter(qn("w:p")):
        text = re.sub(r"\s+", " ", "".join(t.text or "" for t in paragraph.iter(qn("w:t"))))
        if FEATURES.match(low(text.strip())) or PRIOR_ART.search(text):
            break
        for blip in paragraph.iter(qn("a:blip")):
            part = document.part.related_parts.get(blip.get(qn("r:embed")))
            suffix = PICTURES.get(getattr(part, "content_type", ""))
            if not suffix or hashlib.sha256(part.blob).hexdigest() == LOGO_SHA256:
                continue
            if len(names) < limit:
                folder.mkdir(parents=True, exist_ok=True)
                names.append(f"sekil-{len(names) + 1}{suffix}")
                (folder / names[-1]).write_bytes(part.blob)
    return names


def invention_part(paragraphs: list[str]) -> list[str]:
    """Drop search strings, classes and other people's patents; keep what describes ours."""
    kept: list[str] = []
    skipping = False
    for line in paragraphs:
        head = low(line)
        if SKIP_SECTION.match(head) and len(line) < 60:
            skipping = True
            continue
        if FEATURES.match(head):
            skipping = False
            continue
        if skipping or PRIOR_ART.search(line):
            continue
        if line not in kept:
            kept.append(line)
    return kept


def invention_title(paragraphs: list[str]) -> str:
    """The reports name the invention in 'Bu çalışmanın amacı, ... ile ilgili ...'."""
    for line in paragraphs:
        match = re.search(
            r"çalışmanın amacı[,:]?\s*(.{8,200}?)[”\"’]?\s+(ile ilgili|ilgili|konulu)", line
        )
        if match:
            return match.group(1).strip(" “”\"'’,")
    return ""


def build_case(case_id: str, report: Path) -> Case:
    paragraphs = read_paragraphs(report)
    title = invention_title(paragraphs) or "Buluş"
    return Case(case_id, title, report.name, invention_part(paragraphs))


def find_reports(folder: Path) -> dict[str, Path]:
    """Case number -> research report, from the unpacked Lift Up / DaVinci folders."""
    found: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() != ".docx" or path.name.startswith("~$"):
            continue
        name = low(path.name)
        is_report = path.parent.name.lower() == "report" or "rapor" in name
        ids = CASE_ID.findall(str(path.relative_to(folder)))
        if is_report and ids and ids[0] not in found:
            found[ids[0]] = path
    return found


def prepare(folder: Path, corpus: Corpus, out: Path) -> list[Case]:
    cases = []
    out.mkdir(parents=True, exist_ok=True)
    for case_id, report in find_reports(folder).items():
        if not corpus.gold(case_id):
            continue
        case = build_case(case_id, report)
        case.figures = save_figures(report, out / case_id)
        (out / f"{case_id}.json").write_text(
            json.dumps(asdict(case), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        cases.append(case)
    return cases


def load_cases(folder: Path, only: list[str] | None = None) -> list[Case]:
    cases = [
        Case(**json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("P*.json"))
    ]
    return [c for c in cases if not only or c.case_id in only]
