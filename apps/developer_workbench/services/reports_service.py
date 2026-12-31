"""Project Reports discovery strictly inside authorized repo directories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUTHORIZED_REPORT_ROOTS: tuple[str, ...] = ("docs", "evaluations")
_REPORT_EXTS = frozenset({".md", ".png", ".svg", ".pdf"})


@dataclass(frozen=True)
class DiscoveredReport:
    """Metadata for one real repository report or chart artifact."""

    category: str
    phase: str
    file_name: str
    repo_path: str
    extension: str
    size_bytes: int
    modified_utc: str
    is_chart: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _categorize_report(rel_path: str) -> tuple[str, str]:
    lp = rel_path.lower().replace("\\", "/")
    if lp.startswith("docs/phase_4/"):
        return "Phase 4 — Knowledge & Tanım Generation", "Phase 4"
    if lp.startswith("docs/phase_3/"):
        return "Phase 3 — Retrieval & Reranking", "Phase 3"
    if lp.startswith("docs/phase_2/"):
        return "Phase 2 — Unsur Extraction", "Phase 2"
    if lp.startswith("docs/architecture/") or lp == "docs/architecture.md" or lp.startswith("docs/data/"):
        return "Architecture & Data", "Core"
    if lp.startswith("docs/"):
        return "General Documentation", "Core"
    if lp.startswith("evaluations/retrieval/phase_3_5/"):
        return "Phase 3.5 — Contextual Benchmark", "Phase 3.5"
    if lp.startswith("evaluations/retrieval/phase_3_4/"):
        return "Phase 3.4 Artifacts & Charts", "Phase 3.4"
    if lp.startswith("evaluations/retrieval/phase_3_3/"):
        return "Phase 3.3 Artifacts", "Phase 3.3"
    if lp.startswith("evaluations/retrieval/phase_3_2/"):
        return "Phase 3.2 Artifacts", "Phase 3.2"
    if lp.startswith("evaluations/unsur_extraction/"):
        return "Phase 2 Experiment Reports", "Phase 2"
    return "Other Authorized Reports", "Other"


def discover_project_reports(repo_root: Path | str = ".") -> list[DiscoveredReport]:
    """Discover actual Markdown reports, PNG/SVG charts, and PDFs under authorized dirs."""
    root = Path(repo_root).resolve()
    discovered: list[DiscoveredReport] = []

    for base_rel in AUTHORIZED_REPORT_ROOTS:
        base_dir = root / base_rel
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file():
                continue
            if ".cache" in path.parts or "uploads" in path.parts or "developer_workbench" in path.parts:
                continue
            ext = path.suffix.lower()
            if ext not in _REPORT_EXTS:
                continue
            stat = path.stat()
            if stat.st_size == 0:
                continue
            rel = str(path.resolve().relative_to(root)).replace("\\", "/")
            category, phase = _categorize_report(rel)
            discovered.append(
                DiscoveredReport(
                    category=category,
                    phase=phase,
                    file_name=path.name,
                    repo_path=rel,
                    extension=ext,
                    size_bytes=int(stat.st_size),
                    modified_utc=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                    is_chart=ext in {".png", ".svg"},
                )
            )

    return discovered


def is_authorized_report_path(path: Path | str, repo_root: Path | str = ".") -> bool:
    """Prevent directory traversal outside ``docs/`` and ``evaluations/``."""
    root = Path(repo_root).resolve()
    candidate = (root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    for base_rel in AUTHORIZED_REPORT_ROOTS:
        allowed_root = (root / base_rel).resolve()
        try:
            candidate.relative_to(allowed_root)
            return True
        except ValueError:
            continue
    return False
