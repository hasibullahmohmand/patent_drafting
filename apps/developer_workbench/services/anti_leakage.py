"""Mandatory anti-leakage protection and source-patent exclusion resolver."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from packages.evaluation.unsur_cases import assert_allowed_model_input_path
from packages.rag.database.connection import get_connection
from packages.rag.ingestion.validators import normalize_turkish

LeakageStatus = Literal["VERIFIED", "NOT_IN_CORPUS", "NEW_INVENTION", "BLOCKED"]

_PATENT_CODE_RE = re.compile(r"\b(P\d{3,6})\b", re.IGNORECASE)


def normalize_patent_code(raw: str | None) -> str | None:
    """Extract normalized uppercase patent code such as ``P0257``."""
    if not raw:
        return None
    cleaned = raw.strip().upper()
    m = _PATENT_CODE_RE.search(cleaned)
    return m.group(1).upper() if m else cleaned or None


@dataclass(frozen=True)
class SourceIdentityResolution:
    """Auditable exclusion state enforced across every retrieval stage."""

    source_patent_code: str | None
    source_title: str | None
    source_file_name: str | None
    is_completed_case: bool
    excluded_db_patent_ids: tuple[int, ...] = ()
    excluded_duplicate_identities: tuple[dict[str, Any], ...] = ()
    total_corpus_patents: int = 0
    eligible_patents_count: int = 0
    total_corpus_elements: int = 0
    eligible_elements_count: int = 0
    validation_status: LeakageStatus = "BLOCKED"
    blocker_reason: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_patent_code": self.source_patent_code,
            "source_title": self.source_title,
            "source_file_name": self.source_file_name,
            "is_completed_case": self.is_completed_case,
            "excluded_db_patent_ids": list(self.excluded_db_patent_ids),
            "excluded_duplicate_identities": list(self.excluded_duplicate_identities),
            "total_corpus_patents": self.total_corpus_patents,
            "eligible_patents_count": self.eligible_patents_count,
            "total_corpus_elements": self.total_corpus_elements,
            "eligible_elements_count": self.eligible_elements_count,
            "validation_status": self.validation_status,
            "blocker_reason": self.blocker_reason,
            "notes": list(self.notes),
        }


def resolve_exclusions_from_rows(
    corpus_patents: Sequence[Mapping[str, Any]],
    *,
    patent_code: str | None = None,
    title: str | None = None,
    file_name: str | None = None,
    is_completed_case: bool = False,
    manual_exclude_codes: Sequence[str] = (),
    element_counts_by_patent: Mapping[int, int] | None = None,
    total_elements: int | None = None,
) -> SourceIdentityResolution:
    """Resolve ALL matching DB patent IDs (including duplicates/aliases) from corpus rows."""
    norm_code = normalize_patent_code(patent_code)
    norm_title = normalize_turkish(title) if title and title.strip() else None
    norm_file = normalize_turkish(file_name) if file_name and file_name.strip() else None
    extra_codes = {
        c for raw in manual_exclude_codes if (c := normalize_patent_code(raw))
    }

    total_pat = len(corpus_patents)
    if total_elements is None:
        if element_counts_by_patent is not None:
            total_elem = sum(element_counts_by_patent.values())
        else:
            total_elem = 0
    else:
        total_elem = int(total_elements)

    if is_completed_case and not norm_code and not norm_file:
        return SourceIdentityResolution(
            source_patent_code=None,
            source_title=title,
            source_file_name=file_name,
            is_completed_case=True,
            total_corpus_patents=total_pat,
            eligible_patents_count=0,
            total_corpus_elements=total_elem,
            eligible_elements_count=0,
            validation_status="BLOCKED",
            blocker_reason=(
                "Completed case source identity could not be resolved: missing patent_code and file_name."
            ),
        )

    matched_rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    target_codes = set(extra_codes)
    if norm_code:
        target_codes.add(norm_code)

    for row in corpus_patents:
        pid = int(row["id"])
        r_code = normalize_patent_code(str(row.get("patent_code") or ""))
        r_file = str(row.get("file_name") or "")
        r_file_norm = normalize_turkish(r_file)
        r_title = str(row.get("title") or "")
        r_title_norm = normalize_turkish(r_title)

        reasons: list[str] = []
        if r_code and r_code in target_codes:
            reasons.append(f"patent_code={r_code}")
        if norm_code and norm_code.lower() in r_file.lower() and "patent_code" not in " ".join(reasons):
            reasons.append(f"file_name_contains={norm_code}")
        if norm_file and r_file_norm == norm_file:
            reasons.append("exact_file_name")
        if is_completed_case and norm_title and r_title_norm and r_title_norm == norm_title:
            reasons.append("exact_normalized_title")

        if reasons and pid not in seen_ids:
            seen_ids.add(pid)
            matched_rows.append(
                {
                    "patent_id": pid,
                    "patent_code": r_code,
                    "file_name": r_file,
                    "title": r_title or None,
                    "match_reasons": reasons,
                }
            )

    excluded_ids = tuple(sorted(seen_ids))
    excluded_elem_count = (
        sum(int(element_counts_by_patent.get(pid, 0)) for pid in excluded_ids)
        if element_counts_by_patent is not None
        else 0
    )
    eligible_pat = max(0, total_pat - len(excluded_ids))
    eligible_elem = max(0, total_elem - excluded_elem_count)

    notes: list[str] = []
    if len(excluded_ids) > 1:
        notes.append(
            f"Multiple matching/duplicate DB identities excluded ({len(excluded_ids)} rows): {list(excluded_ids)}."
        )

    if is_completed_case:
        if excluded_ids:
            return SourceIdentityResolution(
                source_patent_code=norm_code,
                source_title=title,
                source_file_name=file_name,
                is_completed_case=True,
                excluded_db_patent_ids=excluded_ids,
                excluded_duplicate_identities=tuple(matched_rows),
                total_corpus_patents=total_pat,
                eligible_patents_count=eligible_pat,
                total_corpus_elements=total_elem,
                eligible_elements_count=eligible_elem,
                validation_status="VERIFIED",
                notes=tuple(notes),
            )
        notes.append(
            f"Source patent {norm_code or file_name} is verified NOT present in the PostgreSQL corpus; "
            f"all {total_pat} historical patents remain eligible."
        )
        return SourceIdentityResolution(
            source_patent_code=norm_code,
            source_title=title,
            source_file_name=file_name,
            is_completed_case=True,
            excluded_db_patent_ids=(),
            excluded_duplicate_identities=(),
            total_corpus_patents=total_pat,
            eligible_patents_count=total_pat,
            total_corpus_elements=total_elem,
            eligible_elements_count=total_elem,
            validation_status="NOT_IN_CORPUS",
            notes=tuple(notes),
        )

    notes.append(
        "New invention session (Mode A): no historical self-match expected unless manual exclusions were provided."
    )
    return SourceIdentityResolution(
        source_patent_code=norm_code,
        source_title=title,
        source_file_name=file_name,
        is_completed_case=False,
        excluded_db_patent_ids=excluded_ids,
        excluded_duplicate_identities=tuple(matched_rows),
        total_corpus_patents=total_pat,
        eligible_patents_count=eligible_pat,
        total_corpus_elements=total_elem,
        eligible_elements_count=eligible_elem,
        validation_status="NEW_INVENTION",
        notes=tuple(notes),
    )


def resolve_source_patent_exclusions(
    *,
    patent_code: str | None = None,
    title: str | None = None,
    file_name: str | None = None,
    is_completed_case: bool = False,
    manual_exclude_codes: Sequence[str] = (),
    dsn: str | None = None,
    env_file: Path | str | None = ".env",
) -> SourceIdentityResolution:
    """Query PostgreSQL (read-only) to resolve mandatory source-patent exclusions."""
    try:
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, patent_code, file_name, title FROM patents ORDER BY id ASC;")
                rows = [
                    {
                        "id": int(r[0]),
                        "patent_code": str(r[1]),
                        "file_name": str(r[2]),
                        "title": str(r[3]) if r[3] is not None else None,
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(
                    "SELECT patent_id, COUNT(*) FROM patent_elements GROUP BY patent_id;"
                )
                elem_counts = {int(r[0]): int(r[1]) for r in cur.fetchall()}
                total_elements = sum(elem_counts.values())
    except Exception as exc:
        if is_completed_case:
            return SourceIdentityResolution(
                source_patent_code=normalize_patent_code(patent_code),
                source_title=title,
                source_file_name=file_name,
                is_completed_case=True,
                validation_status="BLOCKED",
                blocker_reason=(
                    f"Cannot verify source-patent exclusion against PostgreSQL: {type(exc).__name__}: {exc}"
                ),
            )
        return SourceIdentityResolution(
            source_patent_code=normalize_patent_code(patent_code),
            source_title=title,
            source_file_name=file_name,
            is_completed_case=False,
            validation_status="NEW_INVENTION",
            notes=(f"PostgreSQL offline during exclusion check ({type(exc).__name__}).",),
        )

    return resolve_exclusions_from_rows(
        rows,
        patent_code=patent_code,
        title=title,
        file_name=file_name,
        is_completed_case=is_completed_case,
        manual_exclude_codes=manual_exclude_codes,
        element_counts_by_patent=elem_counts,
        total_elements=total_elements,
    )


def assert_retrieval_allowed(resolution: SourceIdentityResolution) -> None:
    """Block retrieval if a completed case's source identity could not be verified."""
    if resolution.validation_status == "BLOCKED":
        raise ValueError(
            f"Data leakage protection blocked retrieval: {resolution.blocker_reason or 'unresolved source identity'}"
        )


def assert_no_leaked_patents(
    candidate_patent_ids: Sequence[int],
    resolution: SourceIdentityResolution,
    *,
    stage_label: str = "retrieval",
) -> None:
    """Raise ValueError if ANY excluded patent ID appears in candidate results."""
    excluded = set(int(pid) for pid in resolution.excluded_db_patent_ids)
    if not excluded:
        return
    leaked = sorted(excluded & {int(pid) for pid in candidate_patent_ids})
    if leaked:
        raise ValueError(
            f"Data leakage detected in {stage_label}: excluded source patent ID(s) "
            f"{leaked} appeared in candidate results for {resolution.source_patent_code}."
        )


def classify_case_files(folder: Path | str) -> dict[str, list[dict[str, Any]]]:
    """Quarantine evaluation-only files from model-visible source documents."""
    root = Path(folder)
    model_visible: list[dict[str, Any]] = []
    search_reports: list[dict[str, Any]] = []
    evaluation_only: list[dict[str, Any]] = []

    if not root.is_dir():
        return {
            "model_visible_inputs": model_visible,
            "search_reports": search_reports,
            "evaluation_only_references": evaluation_only,
        }

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        info = {
            "name": path.name,
            "relative_path": rel,
            "full_path": str(path).replace("\\", "/"),
            "suffix": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
        }
        try:
            assert_allowed_model_input_path(path, allow_search_reports=False)
            model_visible.append({**info, "reason": "Allowed pre-drafting source document"})
            continue
        except ValueError as strict_err:
            try:
                assert_allowed_model_input_path(path, allow_search_reports=True)
                search_reports.append({**info, "reason": "Pre-drafting Araştırma Raporu (toggleable)"})
                continue
            except ValueError as always_err:
                evaluation_only.append({**info, "reason": str(always_err or strict_err)})

    return {
        "model_visible_inputs": model_visible,
        "search_reports": search_reports,
        "evaluation_only_references": evaluation_only,
    }
