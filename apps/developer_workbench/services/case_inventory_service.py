"""Completed patent case inventory auditor (P0257, P0485, P0271, P0209, P0262, P0400)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping

from apps.developer_workbench.services.anti_leakage import classify_case_files, normalize_patent_code
from packages.rag.database.connection import get_connection
from packages.rag.ingestion.validators import normalize_turkish

KNOWN_COMPLETED_CASE_IDS: tuple[str, ...] = (
    "P0257",
    "P0485",
    "P0271",
    "P0209",
    "P0262",
    "P0400",
)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
_DRAWING_EXTS = frozenset({".cdr", ".dwg", ".dxf", ".svg", ".emf", ".wmf", ".pptx"})
_NOTE_DOC_EXTS = frozenset({".docx", ".pdf", ".txt", ".md"})
_INVENTOR_NOTE_MARKERS: tuple[str, ...] = (
    "soru",
    "cevap",
    "notlar",
    "toplant",
    "görüşme",
    "gorusme",
    "önemli",
    "onemli",
    "ilgili",
)


@dataclass
class CaseInventoryEntry:
    """Complete availability audit for one completed patent case."""

    patent_code: str
    folder_path: str | None = None
    folder_exists: bool = False
    bbf_available: bool = False
    bbf_files: list[str] = field(default_factory=list)
    verbatim_transcript_available: bool = False
    embedded_image_count: int = 0
    prepared_image_count: int = 0
    technical_drawing_files: list[str] = field(default_factory=list)
    search_report_available: bool = False
    search_report_files: list[str] = field(default_factory=list)
    inventor_notes_available: bool = False
    inventor_notes_files: list[str] = field(default_factory=list)
    final_application_available: bool = False
    final_application_files: list[str] = field(default_factory=list)
    expert_unsur_available: bool = False
    expert_unsur_count: int = 0
    expert_has_hierarchy: bool = False
    expert_title: str | None = None
    excel_ground_truth_available: bool = False
    excel_ground_truth_source: str | None = None
    db_mapped: bool = False
    db_patent_ids: list[int] = field(default_factory=list)
    db_title: str | None = None
    db_element_count: int = 0
    db_definition_count: int = 0
    tanim_mapping_status: str = "unavailable"
    previous_extraction_runs: list[str] = field(default_factory=list)
    previous_retrieval_experiments: list[str] = field(default_factory=list)
    missing_items: list[str] = field(default_factory=list)
    loadable_for_extraction: bool = False
    quarantined_eval_only_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TestFolderCase:
    """Metadata for one test patent folder discovered under ``data/evaluation/``."""

    patent_code: str
    folder_name: str
    folder_path: str
    expert_unsur_available: bool = False
    expert_unsur_count: int = 0
    expert_title: str | None = None
    quarantined_eval_only_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_test_folder_cases(
    *,
    eval_root: Path | str = Path("data/evaluation"),
) -> list[TestFolderCase]:
    """Discover test patent folders strictly from ``eval_root`` (no DB queries)."""
    e_root = Path(eval_root)
    if not e_root.is_dir():
        return []

    expert_map = _load_expert_references_map(e_root)
    entries: list[TestFolderCase] = []
    for child in sorted(e_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.lower() == "prepared" or child.name.startswith("."):
            continue
        m = re.search(r"(P\d{3,6})", child.name, re.IGNORECASE)
        code = m.group(1).upper() if m else child.name
        exp = expert_map.get(code)
        classified = classify_case_files(child)
        entries.append(
            TestFolderCase(
                patent_code=code,
                folder_name=child.name,
                folder_path=str(child).replace("\\", "/"),
                expert_unsur_available=bool(exp),
                expert_unsur_count=len(exp.get("elements") or []) if exp else 0,
                expert_title=exp.get("title") if exp else None,
                quarantined_eval_only_count=len(classified["evaluation_only_references"]),
            )
        )

    entries.sort(key=lambda item: item.patent_code)
    return entries


def _find_case_folders(eval_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not eval_root.is_dir():
        return found
    for child in sorted(eval_root.iterdir()):
        if not child.is_dir() or child.name.lower() == "prepared":
            continue
        m = re.search(r"(P\d{3,6})", child.name, re.IGNORECASE)
        if m:
            found[m.group(1).upper()] = child
    return found


def _load_expert_references_map(eval_root: Path) -> dict[str, Any]:
    path = eval_root / "prepared" / "expert_references.json"
    if not path.is_file():
        return {}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")).get("patents") or {})
    except Exception:
        return {}


def _discover_previous_extraction_runs(patent_code: str, evals_root: Path) -> list[str]:
    base = evals_root / "unsur_extraction"
    if not base.is_dir():
        return []
    hits: list[str] = []
    for p in sorted(base.rglob(patent_code)):
        if p.is_dir() and any((p / f).is_file() for f in ("ai_elements.json", "comparison.json", "semantic_summary.json")):
            hits.append(str(p).replace("\\", "/"))
    return hits


def _discover_previous_retrieval_refs(patent_code: str, evals_root: Path) -> list[str]:
    base = evals_root / "retrieval"
    if not base.is_dir():
        return []
    hits: list[str] = []
    for p in sorted(base.rglob("queries.json")):
        try:
            text = p.read_text(encoding="utf-8")
            if f'"{patent_code}"' in text:
                hits.append(str(p.parent).replace("\\", "/"))
        except Exception:
            continue
    return hits


def _fetch_db_case_map(
    *,
    dsn: str | None = None,
    env_file: Path | str = ".env",
) -> dict[str, dict[str, Any]] | None:
    try:
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        p.id,
                        p.patent_code,
                        p.title,
                        p.file_name,
                        (SELECT COUNT(*) FROM patent_elements pe WHERE pe.patent_id = p.id) AS elem_cnt,
                        (SELECT COUNT(*) FROM element_definitions ed JOIN patent_elements pe ON pe.id = ed.element_id WHERE pe.patent_id = p.id) AS def_cnt
                    FROM patents p
                    ORDER BY p.id ASC;
                    """
                )
                by_code: dict[str, dict[str, Any]] = {}
                for row in cur.fetchall():
                    code = normalize_patent_code(str(row[1])) or str(row[1]).upper()
                    bucket = by_code.setdefault(
                        code,
                        {
                            "patent_ids": [],
                            "title": str(row[2]) if row[2] is not None else None,
                            "file_names": [],
                            "element_count": 0,
                            "definition_count": 0,
                        },
                    )
                    bucket["patent_ids"].append(int(row[0]))
                    bucket["file_names"].append(str(row[3]))
                    bucket["element_count"] += int(row[4])
                    bucket["definition_count"] += int(row[5])
                return by_code
    except Exception:
        return None


def build_case_inventory(
    *,
    eval_root: Path | str = Path("data/evaluation"),
    evals_root: Path | str = Path("evaluations"),
    data_processed_root: Path | str = Path("data/processed"),
    db_case_map: Mapping[str, Mapping[str, Any]] | None = None,
    query_db: bool = True,
    dsn: str | None = None,
    env_file: Path | str = ".env",
) -> list[CaseInventoryEntry]:
    """Audit all 6 known completed case IDs plus any extra folders under ``data/evaluation``."""
    e_root = Path(eval_root)
    ev_root = Path(evals_root)
    folders = _find_case_folders(e_root)
    expert_map = _load_expert_references_map(e_root)

    if db_case_map is None and query_db:
        db_case_map = _fetch_db_case_map(dsn=dsn, env_file=env_file)

    consolidated_xlsx = Path(data_processed_root) / "TUSAŞ_Tarifname_Consolidated.xlsx"
    xlsx_exists = consolidated_xlsx.is_file()

    all_ids = list(KNOWN_COMPLETED_CASE_IDS)
    for extra in sorted(folders.keys()):
        if extra not in all_ids:
            all_ids.append(extra)

    entries: list[CaseInventoryEntry] = []
    for code in all_ids:
        folder = folders.get(code)
        entry = CaseInventoryEntry(patent_code=code)
        missing: list[str] = []

        if folder is not None and folder.is_dir():
            entry.folder_exists = True
            entry.folder_path = str(folder).replace("\\", "/")
            classified = classify_case_files(folder)
            entry.quarantined_eval_only_count = len(classified["evaluation_only_references"])

            for p in sorted(folder.rglob("*")):
                if not p.is_file():
                    continue
                n = normalize_turkish(p.name)
                ext = p.suffix.lower()
                if ("bbf" in n or "fm.str" in n or "bildirim" in n) and ext in {".docx", ".pdf"}:
                    entry.bbf_files.append(p.name)
                if ext in _IMAGE_EXTS:
                    entry.embedded_image_count += 1
                if ext in _DRAWING_EXTS:
                    entry.technical_drawing_files.append(p.name)
                if ("rapor" in n or "araştırma" in n) and ext == ".docx":
                    entry.search_report_files.append(p.name)
                if ext in _NOTE_DOC_EXTS and any(marker in n for marker in _INVENTOR_NOTE_MARKERS):
                    entry.inventor_notes_files.append(p.name)
                if ("application_as_filed" in n or "tarifname" in n) and ext in {".pdf", ".docx"}:
                    entry.final_application_files.append(p.name)

            entry.bbf_available = bool(entry.bbf_files)
            entry.search_report_available = bool(entry.search_report_files)
            entry.inventor_notes_available = bool(entry.inventor_notes_files)
            entry.final_application_available = bool(entry.final_application_files)
        else:
            missing.append("Local folder under data/evaluation/")

        # Verbatim transcripts for scanned PDFs
        prepared_dir = e_root / "prepared"
        if prepared_dir.is_dir():
            transcripts = sorted(prepared_dir.glob(f"{code}*verbatim*.txt"))
            entry.verbatim_transcript_available = bool(transcripts)

        prep_img_dir = e_root / "prepared" / "images" / code
        if prep_img_dir.is_dir():
            entry.prepared_image_count = sum(
                1 for p in prep_img_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            )

        if not entry.bbf_available and not entry.verbatim_transcript_available:
            missing.append("BBF source document")
        if not entry.search_report_available:
            missing.append("Araştırma Raporu")
        if not entry.inventor_notes_available:
            missing.append("Inventor Notes / Q&A (Notlar / Soru-Cevap)")
        if not entry.final_application_available:
            missing.append("Final application document (application_as_filed.pdf / Tarifname)")
        if entry.embedded_image_count == 0 and entry.prepared_image_count == 0:
            missing.append("Technical images / drawings")

        exp = expert_map.get(code)
        if exp:
            entry.expert_unsur_available = True
            entry.expert_unsur_count = len(exp.get("elements") or [])
            entry.expert_has_hierarchy = bool(exp.get("has_explicit_hierarchy", False))
            entry.expert_title = exp.get("title")
        else:
            missing.append("Expert Unsur reference (expert_references.json)")

        # DB mapping & Excel ground truth
        if db_case_map is not None and code in db_case_map:
            db_info = db_case_map[code]
            entry.db_mapped = True
            entry.db_patent_ids = list(db_info["patent_ids"])
            entry.db_title = db_info["title"]
            entry.db_element_count = int(db_info["element_count"])
            entry.db_definition_count = int(db_info["definition_count"])
            entry.tanim_mapping_status = (
                f"mapped ({entry.db_definition_count} DB definitions)"
                if entry.db_definition_count > 0
                else "mapped_no_definitions"
            )
            if xlsx_exists:
                entry.excel_ground_truth_available = True
                entry.excel_ground_truth_source = str(consolidated_xlsx).replace("\\", "/")
        elif db_case_map is None:
            entry.tanim_mapping_status = "db_offline_unchecked"
        else:
            entry.tanim_mapping_status = "not_in_db_corpus"
            missing.append("PostgreSQL corpus mapping & DB Tanım definitions")

        if not entry.excel_ground_truth_available and not entry.db_mapped:
            missing.append("Excel ground truth mapping")

        entry.previous_extraction_runs = _discover_previous_extraction_runs(code, ev_root)
        entry.previous_retrieval_experiments = _discover_previous_retrieval_refs(code, ev_root)
        entry.missing_items = missing
        entry.loadable_for_extraction = bool(
            entry.folder_exists
            and (
                entry.search_report_available
                or entry.inventor_notes_available
                or entry.bbf_available
                or entry.verbatim_transcript_available
            )
            and entry.expert_unsur_available
        )
        entries.append(entry)

    return entries
