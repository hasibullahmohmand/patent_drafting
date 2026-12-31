"""Evidence-aware two-stage semantic Unsur evaluator with global 1-to-1 Hungarian alignment.

Strictly evaluation-only: NEVER mutates extraction outputs, prompts, or retrieval state,
and NEVER passes expert ground truth back into drafting/generation pipelines.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field

from packages.agents.knowledge_aggregation import (
    StructuredOutputIncompatibleError,
    _aggregate_call_telemetry,
    _collect_call_records_owner,
    check_structured_output_compatibility,
)
from packages.domain.unsur import (
    ExtractedElement,
    SourceDocument,
    UnsurExtractionResult,
)
from packages.evaluation.unsur_cases import ExpertReference, load_expert_reference
from packages.evaluation.unsur_comparison import (
    compare_elements,
    normalize_for_match,
    validate_source_evidence,
)
from packages.models.llms.base import StructuredChatModel
from packages.prompts.unsur_semantic_evaluation import (
    DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    build_unsur_semantic_evaluation_messages,
    compute_unsur_semantic_eval_prompt_sha256,
)
from packages.rag.ingestion.excel_loader import read_xlsx_sheet
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

SEMANTIC_EVAL_SCHEMA_VERSION = "unsur_semantic_eval_v1"
ALIGNMENT_ALGORITHM_VERSION = "global_hungarian_1to1_v1"
TAXONOMY_VERSION = "semantic_taxonomy_10class_v1"
METRIC_PROTOCOL_VERSION = "strict_1to1_prf_v1"

SemanticMatchCategory = Literal[
    "EXACT_MATCH",
    "SEMANTIC_EQUIVALENT",
    "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
    "PARTIAL_MATCH",
    "GRANULARITY_DIFFERENCE",
    "MISSING",
    "ADDITIONAL_SUPPORTED",
    "ADDITIONAL_REDUNDANT",
    "UNSUPPORTED",
    "UNCERTAIN",
]

ExpertMatchCategory = Literal[
    "EXACT_MATCH",
    "SEMANTIC_EQUIVALENT",
    "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
    "PARTIAL_MATCH",
    "GRANULARITY_DIFFERENCE",
    "MISSING",
    "UNCERTAIN",
]

AdditionalMatchCategory = Literal[
    "ADDITIONAL_SUPPORTED",
    "ADDITIONAL_REDUNDANT",
    "UNSUPPORTED",
    "UNCERTAIN",
]

SourceAvailabilityCategory = Literal[
    "explicitly_in_source_text",
    "explicitly_in_source_images",
    "inferable_from_source_evidence",
    "final_expert_doc_only",
    "uncertain",
]

EvaluationMode = Literal["deterministic_local", "llm_assisted"]
GroundTruthVersion = Literal["GT-A", "GT-B"]
HumanReviewState = Literal["pending", "in_progress", "approved", "rejected"]
ConfidenceLevel = Literal["LOW", "MEDIUM", "HIGH"]

STRICT_SEMANTIC_TP_CATEGORIES: frozenset[str] = frozenset(
    {
        "EXACT_MATCH",
        "SEMANTIC_EQUIVALENT",
        "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
    }
)
ADDITIONAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "ADDITIONAL_SUPPORTED",
        "ADDITIONAL_REDUNDANT",
        "UNSUPPORTED",
        "UNCERTAIN",
    }
)
SOURCE_AVAILABLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "explicitly_in_source_text",
        "explicitly_in_source_images",
        "inferable_from_source_evidence",
    }
)

LEGACY_TAXONOMY_MAP: dict[str, SemanticMatchCategory] = {
    "EXACT_MATCH": "EXACT_MATCH",
    "SEMANTIC_EQUIVALENT": "SEMANTIC_EQUIVALENT",
    "CONFIRMED_SEMANTIC_MATCH": "SEMANTIC_EQUIVALENT",
    "ABSTRACTION_DIFFERENCE": "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
    "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE": "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
    "PARTIAL_MATCH": "PARTIAL_MATCH",
    "GRANULARITY_DIFFERENCE": "GRANULARITY_DIFFERENCE",
    "MISSING": "MISSING",
    "MISSING_FROM_AI": "MISSING",
    "EXCLUDED_BY_AI": "MISSING",
    "ADDITIONAL_SUPPORTED": "ADDITIONAL_SUPPORTED",
    "ADDITIONAL_SUPPORTED_ELEMENT": "ADDITIONAL_SUPPORTED",
    "ADDITIONAL_REDUNDANT": "ADDITIONAL_REDUNDANT",
    "ADDITIONAL_REDUNDANT_ELEMENT": "ADDITIONAL_REDUNDANT",
    "UNSUPPORTED": "UNSUPPORTED",
    "UNSUPPORTED_ELEMENT": "UNSUPPORTED",
    "UNCERTAIN": "UNCERTAIN",
    "SEMANTIC_MATCH_CANDIDATE": "UNCERTAIN",
}

LEGACY_SOURCE_AVAILABILITY_MAP: dict[str, SourceAvailabilityCategory] = {
    "explicitly_in_source_text": "explicitly_in_source_text",
    "explicitly_in_source_images": "explicitly_in_source_images",
    "image_only": "explicitly_in_source_images",
    "combined_text_and_visual": "explicitly_in_source_text",
    "inferable_from_text": "inferable_from_source_evidence",
    "inferable_from_source_evidence": "inferable_from_source_evidence",
    "final_spec_only": "final_expert_doc_only",
    "final_expert_doc_only": "final_expert_doc_only",
    "uncertain": "uncertain",
}

DEFAULT_CONSOLIDATED_XLSX = Path("data/processed/TUSAŞ_Tarifname_Consolidated.xlsx")
DEFAULT_EVAL_ROOT = Path("data/evaluation")

_TURKISH_STOPWORDS = frozenset({"bir", "ve", "veya", "ile", "icin", "olan", "gibi", "en", "az", "bu", "su"})
# Generic Turkish suffix-stripping for candidate signal generation ONLY (never used for exact match!).
_TR_POSSESSIVE_PLURAL_SUFFIXES: tuple[str, ...] = (
    "ları", "leri", "lar", "ler",
    "sini", "sını", "sunu", "sünü",
    "si", "sı", "su", "sü",
    "i", "ı", "u", "ü",
)
_TR_SOFT_CONSONANTS = {"ğ": "k", "b": "p", "c": "ç", "d": "t"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_canonical(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def map_legacy_category(label: str) -> SemanticMatchCategory:
    """Explicitly map legacy Phase 2 taxonomy labels into the 10-class schema."""
    cleaned = str(label or "").strip().upper()
    if cleaned not in LEGACY_TAXONOMY_MAP:
        raise ValueError(f"Unknown legacy semantic category {label!r}.")
    return LEGACY_TAXONOMY_MAP[cleaned]


def map_legacy_source_availability(label: str) -> SourceAvailabilityCategory:
    """Explicitly map legacy source availability labels."""
    cleaned = str(label or "").strip().lower()
    return LEGACY_SOURCE_AVAILABILITY_MAP.get(cleaned, "uncertain")


# ---------------------------------------------------------------------------
# GT-A (Excel) vs GT-B (Filed Application / Tarifname) Ground Truth Models
# ---------------------------------------------------------------------------

class GroundTruthElement(BaseModel):
    """Single expert reference Unsur with full ground-truth provenance."""

    model_config = ConfigDict(extra="forbid")

    reference_number: str
    name: str
    parent_reference_number: str | None = None
    source: str | None = None
    definition_excerpts: list[str] = Field(default_factory=list)
    excel_rows: list[int] = Field(default_factory=list)
    source_positions: list[str] = Field(default_factory=list)


class GroundTruthReference(BaseModel):
    """Versioned expert reference list (strictly never mixes GT-A and GT-B)."""

    model_config = ConfigDict(extra="forbid")

    gt_version: GroundTruthVersion
    gt_label: str
    gt_hash: str
    patent_id: str
    title: str | None = None
    has_explicit_hierarchy: bool = False
    source_documents: list[str] = Field(default_factory=list)
    elements: list[GroundTruthElement] = Field(default_factory=list)
    element_count: int = 0

    def to_expert_reference(self) -> ExpertReference:
        from packages.evaluation.unsur_cases import ExpertElement

        return ExpertReference(
            patent_id=self.patent_id,
            title=self.title,
            has_explicit_hierarchy=self.has_explicit_hierarchy,
            source_documents=list(self.source_documents),
            elements=[
                ExpertElement(
                    name=e.name,
                    reference_number=e.reference_number,
                    parent_reference_number=e.parent_reference_number,
                    source=e.source,
                )
                for e in self.elements
            ],
        )


def _compute_gt_hash(patent_id: str, gt_version: str, elements: Sequence[GroundTruthElement]) -> str:
    return _sha256_canonical(
        {
            "patent_id": patent_id,
            "gt_version": gt_version,
            "elements": [
                (e.reference_number, e.name, e.parent_reference_number, e.definition_excerpts)
                for e in elements
            ],
        }
    )


def load_ground_truth_reference(
    patent_code: str,
    *,
    gt_version: GroundTruthVersion = "GT-B",
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    consolidated_xlsx: Path | str = DEFAULT_CONSOLIDATED_XLSX,
) -> GroundTruthReference:
    """Load GT-A (consolidated Excel) or GT-B (filed application/Tarifname) without mixing them."""
    code = patent_code.strip().upper()
    if gt_version == "GT-B":
        ref = load_expert_reference(code, eval_root=eval_root)
        elems = [
            GroundTruthElement(
                reference_number=str(e.reference_number or idx),
                name=e.name,
                parent_reference_number=e.parent_reference_number,
                source=e.source,
            )
            for idx, e in enumerate(ref.elements, start=1)
        ]
        return GroundTruthReference(
            gt_version="GT-B",
            gt_label="GT-B — Final Application / Tarifname Reference (expert_references.json)",
            gt_hash=_compute_gt_hash(code, "GT-B", elems),
            patent_id=code,
            title=ref.title,
            has_explicit_hierarchy=ref.has_explicit_hierarchy,
            source_documents=list(ref.source_documents),
            elements=elems,
            element_count=len(elems),
        )

    if gt_version == "GT-A":
        xlsx_path = Path(consolidated_xlsx)
        if not xlsx_path.is_file():
            raise FileNotFoundError(f"GT-A consolidated workbook not found: {xlsx_path}")
        sheet = read_xlsx_sheet(xlsx_path, sheet_index=0)
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        title_found: str | None = None
        src_files: set[str] = set()
        for row_num, row in enumerate(sheet.rows, start=2):
            fname = str(row.get("File Name") or "").strip()
            if code.lower() not in fname.lower():
                continue
            src_files.add(fname)
            if not title_found and row.get("Tarifname Başlığı"):
                title_found = str(row.get("Tarifname Başlığı")).strip()
            ref_no = str(row.get("Unsur Referansı") or "").strip()
            ename = str(row.get("Unsur İsmi") or "").strip()
            if not ename:
                continue
            key = (ref_no, normalize_for_match(ename))
            entry = grouped.setdefault(
                key,
                {
                    "reference_number": ref_no or f"ROW-{row_num}",
                    "name": ename,
                    "defs": [],
                    "rows": [],
                    "positions": [],
                },
            )
            tanim = str(row.get("Tanım") or "").strip()
            if tanim and tanim not in entry["defs"]:
                entry["defs"].append(tanim)
            entry["rows"].append(row_num)
            pos = str(row.get("Konum") or "").strip()
            if pos and pos not in entry["positions"]:
                entry["positions"].append(pos)
        if not grouped:
            raise KeyError(f"No GT-A Excel rows found for patent_code {code!r} in {xlsx_path}.")

        elems = [
            GroundTruthElement(
                reference_number=v["reference_number"],
                name=v["name"],
                source=f"{xlsx_path.name} ({sheet.sheet_name}, rows {v['rows']})",
                definition_excerpts=v["defs"],
                excel_rows=v["rows"],
                source_positions=v["positions"],
            )
            for v in sorted(grouped.values(), key=lambda x: (x["reference_number"], x["name"]))
        ]
        return GroundTruthReference(
            gt_version="GT-A",
            gt_label=f"GT-A — Consolidated Excel Unsur List ({xlsx_path.name})",
            gt_hash=_compute_gt_hash(code, "GT-A", elems),
            patent_id=code,
            title=title_found,
            has_explicit_hierarchy=False,
            source_documents=[xlsx_path.name, *sorted(src_files)],
            elements=elems,
            element_count=len(elems),
        )

    raise ValueError(f"Unsupported gt_version {gt_version!r}. Expected 'GT-A' or 'GT-B'.")


def list_available_ground_truths(
    patent_code: str,
    *,
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    consolidated_xlsx: Path | str = DEFAULT_CONSOLIDATED_XLSX,
) -> list[dict[str, Any]]:
    """Discover available GT-A and GT-B references without mixing them."""
    available: list[dict[str, Any]] = []
    for ver in ("GT-B", "GT-A"):
        try:
            gt = load_ground_truth_reference(
                patent_code,
                gt_version=ver,  # type: ignore[arg-type]
                eval_root=eval_root,
                consolidated_xlsx=consolidated_xlsx,
            )
            available.append(
                {
                    "gt_version": gt.gt_version,
                    "gt_label": gt.gt_label,
                    "element_count": gt.element_count,
                    "gt_hash": gt.gt_hash[:16],
                    "source_documents": gt.source_documents,
                }
            )
        except Exception:
            continue
    return available


# ---------------------------------------------------------------------------
# Stage 1 — General Turkish Morphological Signals & Candidate Pair Generation
# ---------------------------------------------------------------------------

def _turkish_content_tokens(text: str) -> list[str]:
    norm = normalize_for_match(text)
    return [tok for tok in norm.split() if tok and tok not in _TURKISH_STOPWORDS]


def _turkish_head_stem(token: str) -> str:
    """Conservative Turkish possessive/plural & consonant-softening stem for candidate signals ONLY."""
    t = token.strip().lower()
    if len(t) <= 3:
        return t
    # Try stripping one plural/possessive suffix conservatively while preserving >=3 char root.
    for suf in _TR_POSSESSIVE_PLURAL_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            cand = t[: -len(suf)]
            # Undo common Turkish intervocalic voicing (e.g. kanatçığ- -> kanatçık, düzeneğ- -> düzenek)
            if cand and cand[-1] in _TR_SOFT_CONSONANTS:
                # For ğ -> k unconditionally (Turkish words rarely end in ğ).
                if cand[-1] == "ğ":
                    cand = cand[:-1] + "k"
            # Handle doubled vowel buffer or bare -i after -k->-ğ already handled.
            return cand
    return t


def _orthographic_key(token: str) -> str:
    """Minimal orthographic fold (e.g. vowel-assimilation spelling variants like muhafaza/mahfaza) for signals."""
    # Map 'a'/'u' in known Arabic-loanword vowel variation strictly for candidate scoring.
    s = _turkish_head_stem(token)
    return s.replace("ı", "i").replace("ü", "u").replace("ö", "o")


def _same_turkish_word_stem(a: str, b: str) -> bool:
    """True if two Turkish tokens share a strong morphological stem (general rule, no hardcoded pairs)."""
    if not a or not b:
        return False
    na = normalize_for_match(a)
    nb = normalize_for_match(b)
    if na == nb:
        return True
    sa = _turkish_head_stem(na)
    sb = _turkish_head_stem(nb)
    if sa == sb and len(sa) >= 3:
        return True
    # Check consonant-skeleton similarity for high-confidence orthographic variants (e.g. muhafaza vs mahfaza)
    if len(na) >= 6 and len(nb) >= 6:
        sim = SequenceMatcher(None, sa, sb).ratio()
        cons_a = re.sub(r"[aeıioöuü]", "", sa)
        cons_b = re.sub(r"[aeıioöuü]", "", sb)
        if cons_a and cons_a == cons_b and sim >= 0.80:
            return True
    return False


class CandidatePairSignal(BaseModel):
    """Stage 1 multi-signal candidate correspondence between one expert & one AI element."""

    model_config = ConfigDict(extra="forbid")

    expert_ref: str
    expert_name: str
    ai_element_id: str
    ai_name: str
    is_exact_match: bool = False
    head_noun_match: bool = False
    expert_head_in_ai_non_head: bool = False
    ai_head_in_expert_non_head: bool = False
    merged_or_alt_match: bool = False
    token_stem_jaccard: float = 0.0
    char_similarity: float = 0.0
    evidence_context_overlap: float = 0.0
    embedding_similarity: float | None = None
    candidate_score: float = 0.0
    signals_summary: str = ""


def _compute_pair_signal(
    exp_elem: GroundTruthElement,
    ai_elem: ExtractedElement,
    *,
    optional_embedding_sim: float | None = None,
) -> CandidatePairSignal:
    en = normalize_for_match(exp_elem.name)
    an = normalize_for_match(ai_elem.canonical_name)
    is_exact = bool(en and en == an)

    e_toks = _turkish_content_tokens(exp_elem.name)
    a_toks = _turkish_content_tokens(ai_elem.canonical_name)
    e_head = e_toks[-1] if e_toks else ""
    a_head = a_toks[-1] if a_toks else ""

    head_match = bool(e_head and a_head and _same_turkish_word_stem(e_head, a_head))
    exp_head_in_ai_non_head = bool(
        not head_match
        and e_head
        and len(a_toks) > 1
        and any(_same_turkish_word_stem(e_head, t) for t in a_toks[:-1])
    )
    ai_head_in_exp_non_head = bool(
        not head_match
        and a_head
        and len(e_toks) > 1
        and any(_same_turkish_word_stem(a_head, t) for t in e_toks[:-1])
    )

    merged_or_alt = False
    for term in (*ai_elem.merged_terms, *ai_elem.alternatives):
        tn = normalize_for_match(term)
        if tn and tn == en:
            merged_or_alt = True
            break
    if not merged_or_alt and e_toks and a_toks:
        for term in (*ai_elem.merged_terms, *ai_elem.alternatives):
            tt = _turkish_content_tokens(term)
            if tt and _same_turkish_word_stem(e_head, tt[-1]) and len(set(tt) & set(e_toks)) >= min(len(tt), len(e_toks)):
                merged_or_alt = True
                break

    e_stems = {_turkish_head_stem(t) for t in e_toks}
    a_stems = {_turkish_head_stem(t) for t in a_toks}
    # Use soft stem matching for Jaccard
    if e_toks and a_toks:
        matched_e = sum(1 for et in e_toks if any(_same_turkish_word_stem(et, at) for at in a_toks))
        union_est = max(1, len(e_stems | a_stems) if not matched_e else len(e_toks) + len(a_toks) - matched_e)
        stem_jaccard = round(matched_e / union_est, 4)
    else:
        stem_jaccard = 0.0

    char_sim = round(SequenceMatcher(None, en, an).ratio(), 4) if (en and an) else 0.0

    # Evidence context overlap (GT-A definition excerpts vs AI quotes/role)
    ev_text = " ".join(
        [
            ai_elem.technical_role or "",
            *[ev.quote or "" for ev in ai_elem.evidence],
            *[ev.visual_observation or "" for ev in ai_elem.evidence],
        ]
    )
    gt_text = " ".join(exp_elem.definition_excerpts)
    if ev_text.strip() and gt_text.strip():
        et_set = {_turkish_head_stem(t) for t in _turkish_content_tokens(gt_text) if len(t) >= 4}
        at_set = {_turkish_head_stem(t) for t in _turkish_content_tokens(ev_text) if len(t) >= 4}
        ev_overlap = round(len(et_set & at_set) / len(et_set | at_set), 4) if (et_set and at_set) else 0.0
    else:
        ev_overlap = 0.0

    # Combined candidate signal score (strictly for candidate generation & ranking, NOT proof!)
    if is_exact:
        score = 1.0
    else:
        score = 0.0
        if head_match:
            score += 0.52
        elif exp_head_in_ai_non_head or ai_head_in_exp_non_head:
            # Modifier-only overlap scores clearly LOWER than head-noun match!
            score += 0.18
        if merged_or_alt:
            score += 0.45
        score += 0.25 * stem_jaccard
        score += 0.18 * char_sim
        score += 0.12 * ev_overlap
        if optional_embedding_sim is not None:
            score += 0.15 * max(0.0, min(1.0, float(optional_embedding_sim)))
        score = round(min(0.99, score), 4)

    flags: list[str] = []
    if is_exact:
        flags.append("exact")
    if head_match:
        flags.append("head_noun_match")
    elif exp_head_in_ai_non_head:
        flags.append("modifier_overlap_only(exp_head_in_ai_mod)")
    elif ai_head_in_exp_non_head:
        flags.append("modifier_overlap_only(ai_head_in_exp_mod)")
    if merged_or_alt:
        flags.append("merged_or_alt_match")
    if stem_jaccard > 0:
        flags.append(f"stem_j={stem_jaccard:.2f}")
    flags.append(f"char={char_sim:.2f}")
    if ev_overlap > 0:
        flags.append(f"ev_ctx={ev_overlap:.2f}")
    if optional_embedding_sim is not None:
        flags.append(f"emb={optional_embedding_sim:.2f}")

    return CandidatePairSignal(
        expert_ref=exp_elem.reference_number,
        expert_name=exp_elem.name,
        ai_element_id=ai_elem.element_id,
        ai_name=ai_elem.canonical_name,
        is_exact_match=is_exact,
        head_noun_match=head_match,
        expert_head_in_ai_non_head=exp_head_in_ai_non_head,
        ai_head_in_expert_non_head=ai_head_in_exp_non_head,
        merged_or_alt_match=merged_or_alt,
        token_stem_jaccard=stem_jaccard,
        char_similarity=char_sim,
        evidence_context_overlap=ev_overlap,
        embedding_similarity=optional_embedding_sim,
        candidate_score=score,
        signals_summary=", ".join(flags),
    )


def generate_candidate_pairs(
    gt_ref: GroundTruthReference,
    extraction: UnsurExtractionResult,
    *,
    embedding_similarities: Mapping[tuple[str, str], float] | None = None,
    min_signal_threshold: float = 0.0,
) -> list[CandidatePairSignal]:
    """Evaluate ALL (expert, AI) pairs without greedy pruning (feasible for 10–50 elements)."""
    signals: list[CandidatePairSignal] = []
    for exp_elem in gt_ref.elements:
        for ai_elem in extraction.elements:
            emb_sim = (
                embedding_similarities.get((exp_elem.reference_number, ai_elem.element_id))
                if embedding_similarities
                else None
            )
            sig = _compute_pair_signal(exp_elem, ai_elem, optional_embedding_sim=emb_sim)
            if sig.candidate_score >= min_signal_threshold or sig.is_exact_match:
                signals.append(sig)
    signals.sort(key=lambda s: (s.expert_ref, -s.candidate_score, s.ai_element_id))
    return signals


# ---------------------------------------------------------------------------
# Stage 2 — Exact Global One-to-One Assignment (Hungarian / Kuhn-Munkres)
# ---------------------------------------------------------------------------

def solve_global_one_to_one_assignment(
    score_matrix: Sequence[Sequence[float]],
    *,
    min_accept_score: float = 0.0,
) -> dict[int, int]:
    """Exact maximum-weight bipartite matching with unmatched slack (pure Python, deterministic).

    Returns ``{row_idx: col_idx}`` containing ONLY matches whose weight is strictly
    above ``min_accept_score`` (or ``>= min_accept_score`` when ``> 0``). Weak/zero
    edges are never forced.
    """
    n_rows = len(score_matrix)
    if n_rows == 0:
        return {}
    n_cols = len(score_matrix[0])
    if n_cols == 0:
        return {}

    # Pad to square (n_rows + n_cols) with 0.0 unmatched slack columns/rows so any subset can stay unmatched.
    size = max(n_rows, n_cols)
    # Build cost matrix for MIN-cost Hungarian: cost = -max(0.0, score - cutoff)
    # Use small strictly positive slack threshold so only qualifying pairs compete.
    pos_scores: list[list[float]] = []
    for r in range(n_rows):
        row_vals: list[float] = []
        for c in range(n_cols):
            val = float(score_matrix[r][c])
            qualifies = (val >= min_accept_score) if min_accept_score > 0 else (val > 0.0)
            row_vals.append(val if qualifies else 0.0)
        pos_scores.append(row_vals)

    # Classic O(N^3) potentials-based Hungarian algorithm on size x size matrix (min cost = -weight)
    n = n_rows
    m = max(n_cols, n_rows)
    cost = [[0.0] * m for _ in range(n)]
    max_w = max((max(r) for r in pos_scores), default=0.0)
    if max_w <= 0.0:
        return {}
    for r in range(n_rows):
        for c in range(n_cols):
            cost[r][c] = -pos_scores[r][c]

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: dict[int, int] = {}
    for j in range(1, n_cols + 1):
        i = p[j]
        if 1 <= i <= n_rows:
            if pos_scores[i - 1][j - 1] > 0.0:
                assignment[i - 1] = j - 1
    return dict(sorted(assignment.items()))


# ---------------------------------------------------------------------------
# Result, Metrics & Strict LLM-as-Judge Pydantic Models
# ---------------------------------------------------------------------------

class PRFMetrics(BaseModel):
    """Precision, Recall, F1 with explicit denominators and zero-denominator notes."""

    model_config = ConfigDict(extra="forbid")

    tp: int
    fp: int
    fn: int
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    precision_denominator: int
    recall_denominator: int
    precision_display: str
    recall_display: str
    f1_display: str
    zero_denominator_note: str | None = None


def compute_prf_metrics(tp: int, fp: int, fn: int) -> PRFMetrics:
    """Compute strict P/R/F1 handling empty denominators explicitly as N/A (None)."""
    p_den = tp + fp
    r_den = tp + fn
    notes: list[str] = []
    if p_den == 0:
        precision: float | None = None
        p_disp = "N/A (0/0)"
        notes.append("precision_denominator=0 (no AI elements)")
    else:
        precision = round(tp / p_den, 4)
        p_disp = f"{precision * 100:.1f}% ({tp}/{p_den})"

    if r_den == 0:
        recall: float | None = None
        r_disp = "N/A (0/0)"
        notes.append("recall_denominator=0 (no expert elements)")
    else:
        recall = round(tp / r_den, 4)
        r_disp = f"{recall * 100:.1f}% ({tp}/{r_den})"

    if precision is None or recall is None:
        f1: float | None = None
        f1_disp = "N/A"
    elif (precision + recall) == 0.0:
        f1 = 0.0
        f1_disp = "0.0%"
    else:
        f1 = round((2.0 * precision * recall) / (precision + recall), 4)
        f1_disp = f"{f1 * 100:.1f}%"

    return PRFMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        precision_denominator=p_den,
        recall_denominator=r_den,
        precision_display=p_disp,
        recall_display=r_disp,
        f1_display=f1_disp,
        zero_denominator_note="; ".join(notes) if notes else None,
    )


class CompetingCandidate(BaseModel):
    """Alternative AI candidate shown alongside the selected match for auditability."""

    model_config = ConfigDict(extra="forbid")

    ai_element_id: str
    ai_name: str
    candidate_score: float
    signals_summary: str


class EvaluatedExpertRow(BaseModel):
    """One expert ground-truth element row with automated decision, evidence & separate human override."""

    model_config = ConfigDict(extra="forbid")

    expert_ref: str
    expert_name: str
    expert_source: str | None = None
    expert_definition_excerpt: str | None = None

    automated_ai_element_id: str | None = None
    automated_ai_name: str | None = None
    automated_category: ExpertMatchCategory
    automated_strict_tp: bool
    automated_confidence: ConfidenceLevel = "MEDIUM"
    automated_explanation: str

    source_availability: SourceAvailabilityCategory = "uncertain"
    evidence_document_id: str | None = None
    evidence_source_location: str | None = None
    evidence_quote: str | None = None
    evidence_image_id: str | None = None
    evidence_status: str | None = None
    competing_candidates: list[CompetingCandidate] = Field(default_factory=list)
    related_ai_element_ids: list[str] = Field(default_factory=list)

    # Separate human review overlay (never overwrites automated_* fields!)
    human_review_status: Literal["pending", "approved", "corrected"] = "pending"
    human_ai_element_id: str | None = None
    human_ai_name: str | None = None
    human_category: ExpertMatchCategory | None = None
    human_strict_tp: bool | None = None
    human_notes: str = ""

    def effective_category(self) -> ExpertMatchCategory:
        return self.human_category if self.human_category is not None else self.automated_category

    def effective_ai_element_id(self) -> str | None:
        if self.human_review_status == "corrected":
            return self.human_ai_element_id
        return self.automated_ai_element_id

    def effective_strict_tp(self) -> bool:
        if self.human_strict_tp is not None:
            return bool(self.human_strict_tp)
        return self.automated_strict_tp


class EvaluatedAdditionalAIRow(BaseModel):
    """One unmatched AI element evaluated for source support & redundancy."""

    model_config = ConfigDict(extra="forbid")

    ai_element_id: str
    ai_name: str
    ai_element_type: str | None = None
    automated_category: AdditionalMatchCategory
    automated_confidence: ConfidenceLevel = "MEDIUM"
    automated_explanation: str
    evidence_document_id: str | None = None
    evidence_source_location: str | None = None
    evidence_quote: str | None = None
    evidence_image_id: str | None = None
    evidence_status: str | None = None
    possible_expert_refs: list[str] = Field(default_factory=list)

    human_review_status: Literal["pending", "approved", "corrected"] = "pending"
    human_category: AdditionalMatchCategory | None = None
    human_notes: str = ""

    def effective_category(self) -> AdditionalMatchCategory:
        return self.human_category if self.human_category is not None else self.automated_category


class LLMPairJudgment(BaseModel):
    """Strict LLM-as-Judge decision for one expert reference element."""

    model_config = ConfigDict(extra="forbid")

    expert_ref: str
    expert_name: str
    selected_ai_element_id: str | None = None
    match_category: ExpertMatchCategory
    source_availability: SourceAvailabilityCategory
    confidence: ConfidenceLevel
    explanation: str
    alternative_ai_ids: list[str] = Field(default_factory=list)
    related_ai_element_ids: list[str] = Field(default_factory=list)


class LLMAdditionalJudgment(BaseModel):
    """Strict LLM-as-Judge decision for one unmatched AI element."""

    model_config = ConfigDict(extra="forbid")

    ai_element_id: str
    match_category: AdditionalMatchCategory
    confidence: ConfidenceLevel
    explanation: str
    possible_expert_refs: list[str] = Field(default_factory=list)


class UnsurSemanticAdjudicationLLMOutput(BaseModel):
    """Strict structured output for optional LLM-as-Judge semantic Unsur evaluation."""

    model_config = ConfigDict(extra="forbid")

    patent_id: str
    expert_judgments: list[LLMPairJudgment] = Field(default_factory=list)
    additional_ai_judgments: list[LLMAdditionalJudgment] = Field(default_factory=list)
    overall_notes: list[str] = Field(default_factory=list)


class ReviewProgress(BaseModel):
    """Tracks partial vs complete human review progress explicitly."""

    model_config = ConfigDict(extra="forbid")

    approved_expert_rows: int = 0
    total_expert_rows: int = 0
    approved_additional_rows: int = 0
    total_additional_rows: int = 0
    is_fully_approved: bool = False
    reviewed_subset_tp: int = 0
    reviewed_subset_denominator: int = 0


class SemanticEvaluationResult(BaseModel):
    """Complete versioned semantic evaluation record for one extraction attempt + one GT version."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = SEMANTIC_EVAL_SCHEMA_VERSION
    alignment_algorithm_version: str = ALIGNMENT_ALGORITHM_VERSION
    taxonomy_version: str = TAXONOMY_VERSION
    metric_protocol_version: str = METRIC_PROTOCOL_VERSION

    eval_run_id: str
    attempt_id: str | None = None
    patent_id: str
    gt_version: GroundTruthVersion
    gt_label: str
    gt_hash: str
    gt_source_documents: list[str] = Field(default_factory=list)

    evaluation_mode: EvaluationMode
    evaluation_prompt_version: str | None = None
    evaluation_prompt_sha256: str | None = None
    evaluation_provider: str | None = None
    evaluation_model: str | None = None
    images_available_to_judge: bool = False
    human_review_status: HumanReviewState = "pending"

    ai_count: int
    expert_count: int
    exact_metrics: PRFMetrics
    provisional_semantic_metrics: PRFMetrics
    human_confirmed_semantic_metrics: PRFMetrics | None = None
    review_progress: ReviewProgress

    category_counts: dict[str, int] = Field(default_factory=dict)
    source_availability_breakdown: dict[str, int] = Field(default_factory=dict)
    source_available_recall: float | None = None
    source_available_recall_display: str = "N/A"
    source_groundedness_summary: dict[str, Any] = Field(default_factory=dict)

    expert_rows: list[EvaluatedExpertRow] = Field(default_factory=list)
    additional_ai_rows: list[EvaluatedAdditionalAIRow] = Field(default_factory=list)
    many_to_one_groups: list[dict[str, Any]] = Field(default_factory=list)
    one_to_many_groups: list[dict[str, Any]] = Field(default_factory=list)

    cache_hit: bool = False
    cache_key: str | None = None
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Internal Helpers to Build Metrics & Groups
# ---------------------------------------------------------------------------

def _first_ev_fields(ai_elem: ExtractedElement | None, ev_status: str | None) -> dict[str, str | None]:
    if ai_elem is None or not ai_elem.evidence:
        return {
            "evidence_document_id": None,
            "evidence_source_location": None,
            "evidence_quote": None,
            "evidence_image_id": None,
            "evidence_status": ev_status,
        }
    ev = ai_elem.evidence[0]
    return {
        "evidence_document_id": ev.document_id,
        "evidence_source_location": ev.source_location,
        "evidence_quote": ev.quote or ev.visual_observation,
        "evidence_image_id": ev.image_id,
        "evidence_status": ev_status,
    }


def _recompute_summary_fields(
    expert_rows: Sequence[EvaluatedExpertRow],
    additional_rows: Sequence[EvaluatedAdditionalAIRow],
    *,
    ai_count: int,
    expert_count: int,
    ev_summary_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    auto_tp = sum(1 for r in expert_rows if r.automated_strict_tp)
    prov_metrics = compute_prf_metrics(auto_tp, ai_count - auto_tp, expert_count - auto_tp)

    approved_exp = sum(1 for r in expert_rows if r.human_review_status in {"approved", "corrected"})
    approved_add = sum(1 for r in additional_rows if r.human_review_status in {"approved", "corrected"})
    is_full = (approved_exp == len(expert_rows)) and (len(expert_rows) == expert_count) and (expert_count > 0 or ai_count >= 0)
    if expert_count == 0:
        is_full = approved_add == len(additional_rows)

    subset_tp = sum(
        1
        for r in expert_rows
        if r.human_review_status in {"approved", "corrected"} and r.effective_strict_tp()
    )
    progress = ReviewProgress(
        approved_expert_rows=approved_exp,
        total_expert_rows=len(expert_rows),
        approved_additional_rows=approved_add,
        total_additional_rows=len(additional_rows),
        is_fully_approved=is_full,
        reviewed_subset_tp=subset_tp,
        reviewed_subset_denominator=approved_exp,
    )

    human_metrics: PRFMetrics | None = None
    review_state: HumanReviewState = "pending"
    if is_full and (len(expert_rows) > 0 or len(additional_rows) > 0):
        h_tp = sum(1 for r in expert_rows if r.effective_strict_tp())
        human_metrics = compute_prf_metrics(h_tp, ai_count - h_tp, expert_count - h_tp)
        review_state = "approved"
    elif approved_exp > 0 or approved_add > 0:
        review_state = "in_progress"

    cat_counts: Counter[str] = Counter()
    avail_counts: Counter[str] = Counter()
    src_avail_exp = 0
    src_avail_tp = 0
    for r in expert_rows:
        cat_counts[r.effective_category()] += 1
        avail_counts[r.source_availability] += 1
        if r.source_availability in SOURCE_AVAILABLE_CATEGORIES:
            src_avail_exp += 1
            if (r.effective_strict_tp() if is_full else r.automated_strict_tp):
                src_avail_tp += 1
    for a in additional_rows:
        cat_counts[a.effective_category()] += 1

    if src_avail_exp > 0:
        sa_recall: float | None = round(src_avail_tp / src_avail_exp, 4)
        sa_disp = f"{sa_recall * 100:.1f}% ({src_avail_tp}/{src_avail_exp})"
    else:
        sa_recall = None
        sa_disp = "N/A (0 source-available)"

    unsupported_cnt = cat_counts.get("UNSUPPORTED", 0)
    uncertain_add_cnt = sum(1 for a in additional_rows if a.effective_category() == "UNCERTAIN")
    add_supported = cat_counts.get("ADDITIONAL_SUPPORTED", 0)
    add_redundant = cat_counts.get("ADDITIONAL_REDUNDANT", 0)
    grounded_summary = {
        "total_ai_elements": ai_count,
        "additional_supported": add_supported,
        "additional_redundant": add_redundant,
        "unsupported": unsupported_cnt,
        "uncertain_additional": uncertain_add_cnt,
        "source_supported_ai_elements": max(0, ai_count - unsupported_cnt - uncertain_add_cnt),
        "quote_verification_rate": (ev_summary_dict or {}).get("quote_verification_rate"),
        "verified_quotes": (ev_summary_dict or {}).get("verified_quotes"),
        "total_evidence_items": (ev_summary_dict or {}).get("total_evidence_items"),
        "disclaimer": "Valid quote reference proves text presence only, NOT semantic correctness.",
    }

    return {
        "provisional_semantic_metrics": prov_metrics,
        "human_confirmed_semantic_metrics": human_metrics,
        "human_review_status": review_state,
        "review_progress": progress,
        "category_counts": dict(cat_counts),
        "source_availability_breakdown": dict(avail_counts),
        "source_available_recall": sa_recall,
        "source_available_recall_display": sa_disp,
        "source_groundedness_summary": grounded_summary,
    }


def _detect_many_to_one_and_one_to_many(
    signals: Sequence[CandidatePairSignal],
    assigned_exp_to_ai: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_exp: dict[str, list[CandidatePairSignal]] = {}
    by_ai: dict[str, list[CandidatePairSignal]] = {}
    for s in signals:
        if s.head_noun_match or s.merged_or_alt_match or s.candidate_score >= 0.45:
            by_exp.setdefault(s.expert_ref, []).append(s)
            by_ai.setdefault(s.ai_element_id, []).append(s)

    many_to_one: list[dict[str, Any]] = []
    for eref, cands in sorted(by_exp.items()):
        strong = [c for c in cands if c.head_noun_match or c.merged_or_alt_match or c.candidate_score >= 0.58]
        if len(strong) >= 2:
            many_to_one.append(
                {
                    "expert_ref": eref,
                    "expert_name": strong[0].expert_name,
                    "selected_ai_element_id": assigned_exp_to_ai.get(eref),
                    "candidate_ai_elements": [
                        {"ai_element_id": c.ai_element_id, "ai_name": c.ai_name, "score": c.candidate_score}
                        for c in sorted(strong, key=lambda x: -x.candidate_score)
                    ],
                }
            )

    one_to_many: list[dict[str, Any]] = []
    for aid, cands in sorted(by_ai.items()):
        strong = [c for c in cands if c.head_noun_match or c.merged_or_alt_match or c.candidate_score >= 0.58]
        if len(strong) >= 2:
            one_to_many.append(
                {
                    "ai_element_id": aid,
                    "ai_name": strong[0].ai_name,
                    "candidate_expert_elements": [
                        {"expert_ref": c.expert_ref, "expert_name": c.expert_name, "score": c.candidate_score}
                        for c in sorted(strong, key=lambda x: -x.candidate_score)
                    ],
                }
            )
    return many_to_one, one_to_many


# ---------------------------------------------------------------------------
# Deterministic Local Semantic Evaluator (Stage 1 + Global Hungarian 1-to-1)
# ---------------------------------------------------------------------------

def _classify_deterministic_signal(sig: CandidatePairSignal) -> tuple[ExpertMatchCategory, bool, ConfidenceLevel, str]:
    """Conservative deterministic provisional classification — never forces weak matches."""
    if sig.is_exact_match:
        return (
            "EXACT_MATCH",
            True,
            "HIGH",
            "Türkçe normalize edilmiş birebir ad eşleşmesi.",
        )
    if sig.merged_or_alt_match:
        return (
            "SEMANTIC_EQUIVALENT",
            True,
            "HIGH",
            f"AI `merged_terms`/`alternatives` alanı uzman terimini içeriyor ({sig.signals_summary}).",
        )
    if sig.head_noun_match:
        en_toks = _turkish_content_tokens(sig.expert_name)
        an_toks = _turkish_content_tokens(sig.ai_name)
        if len(en_toks) == len(an_toks) == 1 and sig.char_similarity >= 0.78:
            return (
                "SEMANTIC_EQUIVALENT",
                True,
                "HIGH",
                f"Aynı kök/baş-isim ve yüksek yazım benzerliği ({sig.signals_summary}).",
            )
        if len(en_toks) == len(an_toks) and sig.token_stem_jaccard >= 0.99:
            return (
                "SEMANTIC_EQUIVALENT",
                True,
                "HIGH",
                f"Tüm terimler aynı Türkçe köklere sahip ({sig.signals_summary}).",
            )
        # Multi-word names sharing ONLY the head noun with zero modifier overlap (e.g. two different systems/housings)
        # cannot be presumed identical deterministically -> mark UNCERTAIN (requires LLM/human verification).
        if len(en_toks) >= 2 and len(an_toks) >= 2:
            en_mods = en_toks[:-1]
            an_mods = an_toks[:-1]
            mod_overlap = any(_same_turkish_word_stem(em, am) for em in en_mods for am in an_mods)
            if not mod_overlap:
                return (
                    "UNCERTAIN",
                    False,
                    "LOW",
                    f"Yalnızca baş-isim ortak, niteleyici terimler farklı ({sig.signals_summary}); aynı fiziksel varlık doğrulanamadı.",
                )
        return (
            "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
            True,
            "MEDIUM",
            f"Ortak Türkçe baş-isim ({sig.signals_summary}); niteleyici/soyutlama farkı — insan doğrulaması önerilir.",
        )
    if sig.expert_head_in_ai_non_head or sig.ai_head_in_expert_non_head:
        return (
            "GRANULARITY_DIFFERENCE",
            False,
            "LOW",
            f"Yalnızca niteleyici/alt-parça örtüşmesi ({sig.signals_summary}); katı TP sayılmaz, insan incelemesi gerekir.",
        )
    if sig.char_similarity >= 0.80 or sig.token_stem_jaccard >= 0.50:
        return (
            "UNCERTAIN",
            False,
            "LOW",
            f"Kısmi benzerlik mevcut ({sig.signals_summary}); aynı fiziksel varlık doğrulanamadı.",
        )
    return ("MISSING", False, "LOW", "Yeterli aday sinyali bulunamadı.")


def run_deterministic_semantic_evaluation(
    gt_ref: GroundTruthReference,
    extraction: UnsurExtractionResult | Mapping[str, Any],
    documents: Sequence[SourceDocument | Mapping[str, Any]],
    *,
    attempt_id: str | None = None,
    embedding_similarities: Mapping[tuple[str, str], float] | None = None,
) -> SemanticEvaluationResult:
    """Run deterministic Layer A exact + Layer B global 1-to-1 candidate adjudication (0 LLM calls)."""
    parsed_ext = (
        extraction
        if isinstance(extraction, UnsurExtractionResult)
        else UnsurExtractionResult.model_validate(extraction)
    )
    parsed_docs = [
        d if isinstance(d, SourceDocument) else SourceDocument.model_validate(d)
        for d in documents
    ]
    ev_summary = validate_source_evidence(parsed_ext, parsed_docs)
    ev_by_id = {r.element_id: r for r in ev_summary.per_element}
    ai_by_id = {e.element_id: e for e in parsed_ext.elements}

    # Layer A — Exact Match (strict Turkish normalization, NO synonym substitution!)
    exact_comp = compare_elements(gt_ref.to_expert_reference(), parsed_ext, parsed_docs)
    exact_metrics = compute_prf_metrics(
        exact_comp.exact_metrics.tp,
        exact_comp.exact_metrics.fp,
        exact_comp.exact_metrics.fn,
    )

    # Stage 1 — ALL (expert, AI) candidate pair signals
    all_signals = generate_candidate_pairs(
        gt_ref,
        parsed_ext,
        embedding_similarities=embedding_similarities,
        min_signal_threshold=0.0,
    )
    sig_map: dict[tuple[int, int], CandidatePairSignal] = {}
    exp_idx_by_ref = {e.reference_number: i for i, e in enumerate(gt_ref.elements)}
    ai_idx_by_id = {a.element_id: i for i, a in enumerate(parsed_ext.elements)}
    cands_by_exp_ref: dict[str, list[CandidatePairSignal]] = {}
    for sig in all_signals:
        ei = exp_idx_by_ref[sig.expert_ref]
        ai = ai_idx_by_id[sig.ai_element_id]
        sig_map[(ei, ai)] = sig
        cands_by_exp_ref.setdefault(sig.expert_ref, []).append(sig)

    # Stage 2 — Global optimal 1-to-1 Hungarian assignment on STRICT-TP-eligible pairs first!
    n_exp = len(gt_ref.elements)
    n_ai = len(parsed_ext.elements)
    strict_matrix = [[0.0] * n_ai for _ in range(n_exp)]
    for ei in range(n_exp):
        for ai in range(n_ai):
            sig = sig_map[(ei, ai)]
            cat, is_tp, _, _ = _classify_deterministic_signal(sig)
            if is_tp:
                # Prefer exact > merged_or_alt > full head-noun match > higher score
                bonus = 0.20 if cat == "EXACT_MATCH" else (0.10 if sig.merged_or_alt_match else 0.0)
                strict_matrix[ei][ai] = sig.candidate_score + bonus

    assigned_idx = solve_global_one_to_one_assignment(strict_matrix, min_accept_score=0.45)
    matched_ai_ids = {parsed_ext.elements[ai].element_id for ai in assigned_idx.values()}

    # Secondary assignment for remaining unmatched expert rows -> GRANULARITY_DIFFERENCE / UNCERTAIN (NOT TP!)
    secondary_matrix = [[0.0] * n_ai for _ in range(n_exp)]
    for ei in range(n_exp):
        if ei in assigned_idx:
            continue
        for ai in range(n_ai):
            if parsed_ext.elements[ai].element_id in matched_ai_ids:
                continue
            sig = sig_map[(ei, ai)]
            if sig.expert_head_in_ai_non_head or sig.ai_head_in_expert_non_head or sig.char_similarity >= 0.80 or sig.token_stem_jaccard >= 0.50:
                secondary_matrix[ei][ai] = sig.candidate_score
    sec_assigned = solve_global_one_to_one_assignment(secondary_matrix, min_accept_score=0.25)

    assigned_exp_ref_to_ai_id: dict[str, str] = {
        gt_ref.elements[ei].reference_number: parsed_ext.elements[ai].element_id
        for ei, ai in assigned_idx.items()
    }
    many_to_one, one_to_many = _detect_many_to_one_and_one_to_many(all_signals, assigned_exp_ref_to_ai_id)

    expert_rows: list[EvaluatedExpertRow] = []
    used_ai_ids_strict: set[str] = set()
    used_ai_ids_non_tp: set[str] = set()

    for ei, exp_elem in enumerate(gt_ref.elements):
        competing = [
            CompetingCandidate(
                ai_element_id=s.ai_element_id,
                ai_name=s.ai_name,
                candidate_score=s.candidate_score,
                signals_summary=s.signals_summary,
            )
            for s in sorted(cands_by_exp_ref.get(exp_elem.reference_number, []), key=lambda x: -x.candidate_score)[:5]
            if s.candidate_score >= 0.15
        ]
        related_ids = [
            s.ai_element_id
            for s in cands_by_exp_ref.get(exp_elem.reference_number, [])
            if s.head_noun_match or s.merged_or_alt_match
        ]
        if ei in assigned_idx:
            ai = assigned_idx[ei]
            sig = sig_map[(ei, ai)]
            ai_elem = parsed_ext.elements[ai]
            cat, is_tp, conf, expl = _classify_deterministic_signal(sig)
            used_ai_ids_strict.add(ai_elem.element_id)
            ev_rep = ev_by_id.get(ai_elem.element_id)
            ev_fields = _first_ev_fields(ai_elem, ev_rep.evidence_status if ev_rep else None)
            # Determine source availability ONLY from verified source evidence (not just extraction!)
            if ev_rep and ev_rep.verified_quotes > 0:
                avail: SourceAvailabilityCategory = "explicitly_in_source_text"
            elif ev_rep and ev_rep.verified_visual_refs > 0:
                avail = "explicitly_in_source_images"
            else:
                avail = "uncertain"
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_ai_element_id=ai_elem.element_id,
                    automated_ai_name=ai_elem.canonical_name,
                    automated_category=cat,
                    automated_strict_tp=is_tp,
                    automated_confidence=conf,
                    automated_explanation=expl,
                    source_availability=avail,
                    competing_candidates=competing,
                    related_ai_element_ids=related_ids,
                    **ev_fields,
                )
            )
        elif ei in sec_assigned:
            ai = sec_assigned[ei]
            sig = sig_map[(ei, ai)]
            ai_elem = parsed_ext.elements[ai]
            cat, _, conf, expl = _classify_deterministic_signal(sig)
            if cat in STRICT_SEMANTIC_TP_CATEGORIES:
                cat = "UNCERTAIN"
            used_ai_ids_non_tp.add(ai_elem.element_id)
            ev_rep = ev_by_id.get(ai_elem.element_id)
            ev_fields = _first_ev_fields(ai_elem, ev_rep.evidence_status if ev_rep else None)
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_ai_element_id=ai_elem.element_id,
                    automated_ai_name=ai_elem.canonical_name,
                    automated_category=cat,
                    automated_strict_tp=False,
                    automated_confidence=conf,
                    automated_explanation=expl,
                    source_availability="uncertain",
                    competing_candidates=competing,
                    related_ai_element_ids=related_ids,
                    **ev_fields,
                )
            )
        else:
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_ai_element_id=None,
                    automated_ai_name=None,
                    automated_category="MISSING",
                    automated_strict_tp=False,
                    automated_confidence="LOW",
                    automated_explanation="Global 1-to-1 eşleştirmede yeterli destekli AI karşılığı bulunamadı.",
                    source_availability="uncertain",
                    competing_candidates=competing,
                    related_ai_element_ids=related_ids,
                )
            )

    # Unmatched AI elements (duplicate / unsupported / supported extra)
    dup_ai_ids = set(exact_comp.duplicate_ai_elements)
    matched_ai_names_norm = {
        normalize_for_match(ai_by_id[aid].canonical_name)
        for aid in used_ai_ids_strict
        if aid in ai_by_id
    }
    additional_rows: list[EvaluatedAdditionalAIRow] = []
    for ai_elem in parsed_ext.elements:
        if ai_elem.element_id in used_ai_ids_strict or ai_elem.element_id in used_ai_ids_non_tp:
            continue
        ev_rep = ev_by_id.get(ai_elem.element_id)
        ev_status = ev_rep.evidence_status if ev_rep else "MISSING_EVIDENCE"
        ev_fields = _first_ev_fields(ai_elem, ev_status)
        possible_refs = [
            s.expert_ref
            for s in all_signals
            if s.ai_element_id == ai_elem.element_id and s.candidate_score >= 0.45
        ]
        if ev_status in {"MISSING_EVIDENCE", "UNVERIFIED_QUOTE", "INVALID_DOCUMENT_REF", "INVALID_IMAGE_REF"}:
            acat: AdditionalMatchCategory = "UNSUPPORTED"
            expl = f"Kaynak kanıtı doğrulanamadı ({ev_status})."
            conf: ConfidenceLevel = "HIGH"
        elif ai_elem.element_id in dup_ai_ids or normalize_for_match(ai_elem.canonical_name) in matched_ai_names_norm:
            acat = "ADDITIONAL_REDUNDANT"
            expl = "Başka bir eşleşmiş AI öğesinin tekrarı veya aynı normalize ada sahip."
            conf = "HIGH"
        elif possible_refs:
            acat = "ADDITIONAL_REDUNDANT"
            expl = f"Uzman öğesiyle ({', '.join(possible_refs)}) örtüşen ek/bölünmüş aday; insan incelemesi önerilir."
            conf = "LOW"
        elif ev_rep and (ev_rep.verified_quotes > 0 or ev_rep.verified_visual_refs > 0):
            acat = "ADDITIONAL_SUPPORTED"
            expl = "Uzman listesinde yok ancak izin verilen kaynak belgelerde kanıt referansı doğrulandı."
            conf = "MEDIUM"
        else:
            acat = "UNCERTAIN"
            expl = "Kaynak desteği belirsiz; insan incelemesi gerekir."
            conf = "LOW"
        additional_rows.append(
            EvaluatedAdditionalAIRow(
                ai_element_id=ai_elem.element_id,
                ai_name=ai_elem.canonical_name,
                ai_element_type=ai_elem.element_type,
                automated_category=acat,
                automated_confidence=conf,
                automated_explanation=expl,
                possible_expert_refs=possible_refs,
                **ev_fields,
            )
        )

    ev_dict = ev_summary.to_dict()
    recomputed = _recompute_summary_fields(
        expert_rows,
        additional_rows,
        ai_count=n_ai,
        expert_count=n_exp,
        ev_summary_dict=ev_dict,
    )
    return SemanticEvaluationResult(
        eval_run_id=f"seval-{uuid.uuid4().hex[:10]}",
        attempt_id=attempt_id,
        patent_id=gt_ref.patent_id,
        gt_version=gt_ref.gt_version,
        gt_label=gt_ref.gt_label,
        gt_hash=gt_ref.gt_hash,
        gt_source_documents=list(gt_ref.source_documents),
        evaluation_mode="deterministic_local",
        images_available_to_judge=False,
        ai_count=n_ai,
        expert_count=n_exp,
        exact_metrics=exact_metrics,
        expert_rows=expert_rows,
        additional_ai_rows=additional_rows,
        many_to_one_groups=many_to_one,
        one_to_many_groups=one_to_many,
        execution_metadata={
            "call_count": 0,
            "latency_seconds": 0.0,
            "note": "Deterministic local candidate signals + Hungarian global 1-to-1 alignment (0 LLM calls). Provisional only.",
        },
        **recomputed,
    )


# ---------------------------------------------------------------------------
# Optional LLM-as-Judge Semantic Adjudication (strict schema + global 1-to-1)
# ---------------------------------------------------------------------------

def run_llm_semantic_adjudication(
    gt_ref: GroundTruthReference,
    extraction: UnsurExtractionResult | Mapping[str, Any],
    documents: Sequence[SourceDocument | Mapping[str, Any]],
    llm: StructuredChatModel,
    *,
    attempt_id: str | None = None,
    provider: str = "",
    model: str = "",
    prompt_version: str = DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    custom_prompt_text: str | None = None,
    max_structured_repair_retries: int = 1,
    images_available_to_judge: bool = False,
) -> SemanticEvaluationResult:
    """Run LLM-assisted evidence-aware adjudication, enforcing strict global 1-to-1 invariants."""
    parsed_ext = (
        extraction
        if isinstance(extraction, UnsurExtractionResult)
        else UnsurExtractionResult.model_validate(extraction)
    )
    parsed_docs = [
        d if isinstance(d, SourceDocument) else SourceDocument.model_validate(d)
        for d in documents
    ]
    ev_summary = validate_source_evidence(parsed_ext, parsed_docs)
    ev_by_id = {r.element_id: r for r in ev_summary.per_element}
    ai_by_id = {e.element_id: e for e in parsed_ext.elements}
    exact_comp = compare_elements(gt_ref.to_expert_reference(), parsed_ext, parsed_docs)
    exact_metrics = compute_prf_metrics(
        exact_comp.exact_metrics.tp,
        exact_comp.exact_metrics.fp,
        exact_comp.exact_metrics.fn,
    )

    custom_prompts: dict[str, str] | None = None
    if custom_prompt_text and custom_prompt_text.strip():
        if prompt_version.strip() == "v1":
            raise ValueError("Frozen semantic evaluation prompt 'v1' cannot be overwritten.")
        custom_prompts = {prompt_version.strip(): custom_prompt_text.strip()}
    prompt_sha = compute_unsur_semantic_eval_prompt_sha256(
        prompt_version,
        custom_prompts=custom_prompts,
    )

    check_structured_output_compatibility(
        llm,
        schema=UnsurSemanticAdjudicationLLMOutput,
        provider=provider,
        model=model,
    )

    all_signals = generate_candidate_pairs(gt_ref, parsed_ext, min_signal_threshold=0.0)
    cands_by_exp_ref: dict[str, list[CandidatePairSignal]] = {}
    for s in all_signals:
        cands_by_exp_ref.setdefault(s.expert_ref, []).append(s)

    exp_payload = [e.model_dump() for e in gt_ref.elements]
    ai_payload = [
        {
            "element_id": e.element_id,
            "canonical_name": e.canonical_name,
            "element_type": e.element_type,
            "parent_element_id": e.parent_element_id,
            "merged_terms": e.merged_terms,
            "alternatives": e.alternatives,
            "technical_role": e.technical_role,
            "evidence_status": ev_by_id[e.element_id].evidence_status if e.element_id in ev_by_id else None,
            "evidence": [ev.model_dump() for ev in e.evidence],
        }
        for e in parsed_ext.elements
    ]
    cand_payload = [
        s.model_dump()
        for s in all_signals
        if s.candidate_score >= 0.15 or s.is_exact_match
    ]
    src_excerpts = [
        {
            "document_id": d.document_id,
            "document_type": d.document_type,
            "title": d.title,
            "text_excerpt": d.text[:1800],
        }
        for d in parsed_docs
    ]

    records_owner = _collect_call_records_owner(llm)
    recs_before = len(records_owner) if records_owner is not None else 0
    structured = llm.with_structured_output(UnsurSemanticAdjudicationLLMOutput)

    attempts = 0
    max_attempts = 1 + max(0, max_structured_repair_retries)
    repair_fb: list[str] | None = None
    last_out: UnsurSemanticAdjudicationLLMOutput | None = None
    last_err: str | None = None

    while attempts < max_attempts:
        attempts += 1
        messages = build_unsur_semantic_evaluation_messages(
            patent_id=gt_ref.patent_id,
            gt_version=gt_ref.gt_version,
            expert_elements_payload=exp_payload,
            ai_elements_payload=ai_payload,
            candidate_pairs_payload=cand_payload,
            source_context_excerpts=src_excerpts,
            images_available_to_judge=images_available_to_judge,
            version=prompt_version,
            custom_prompts=custom_prompts,
            repair_feedback=repair_fb,
        )
        try:
            raw = structured.invoke(messages)
            parsed = (
                raw
                if isinstance(raw, UnsurSemanticAdjudicationLLMOutput)
                else UnsurSemanticAdjudicationLLMOutput.model_validate(raw)
            )
            last_out = parsed
            last_err = None
            break
        except StructuredOutputIncompatibleError:
            raise
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            repair_fb = [last_err]

    if last_out is None:
        raise RuntimeError(f"LLM semantic adjudication failed: {last_err or 'unknown error'}")

    # Enforce strict global 1-to-1 invariant even if LLM proposed conflicting duplicate AI assignments.
    judgment_by_ref = {j.expert_ref: j for j in last_out.expert_judgments}
    conf_weights = {"HIGH": 1.0, "MEDIUM": 0.85, "LOW": 0.65}
    n_exp = len(gt_ref.elements)
    n_ai = len(parsed_ext.elements)
    ai_idx_by_id = {e.element_id: idx for idx, e in enumerate(parsed_ext.elements)}

    tp_matrix = [[0.0] * n_ai for _ in range(n_exp)]
    for ei, exp_elem in enumerate(gt_ref.elements):
        j = judgment_by_ref.get(exp_elem.reference_number)
        if j is None or not j.selected_ai_element_id or j.selected_ai_element_id not in ai_idx_by_id:
            continue
        if j.match_category in STRICT_SEMANTIC_TP_CATEGORIES:
            ai_i = ai_idx_by_id[j.selected_ai_element_id]
            tp_matrix[ei][ai_i] = conf_weights.get(j.confidence, 0.7) + (
                0.2 if j.match_category == "EXACT_MATCH" else 0.0
            )
    accepted_tp = solve_global_one_to_one_assignment(tp_matrix, min_accept_score=0.5)
    assigned_map = {
        gt_ref.elements[ei].reference_number: parsed_ext.elements[ai].element_id
        for ei, ai in accepted_tp.items()
    }
    many_to_one, one_to_many = _detect_many_to_one_and_one_to_many(all_signals, assigned_map)

    expert_rows: list[EvaluatedExpertRow] = []
    used_ai_ids: set[str] = set()
    for ei, exp_elem in enumerate(gt_ref.elements):
        j = judgment_by_ref.get(exp_elem.reference_number)
        competing = [
            CompetingCandidate(
                ai_element_id=s.ai_element_id,
                ai_name=s.ai_name,
                candidate_score=s.candidate_score,
                signals_summary=s.signals_summary,
            )
            for s in sorted(cands_by_exp_ref.get(exp_elem.reference_number, []), key=lambda x: -x.candidate_score)[:5]
            if s.candidate_score >= 0.15
        ]
        if ei in accepted_tp and j is not None:
            ai_elem = parsed_ext.elements[accepted_tp[ei]]
            used_ai_ids.add(ai_elem.element_id)
            ev_rep = ev_by_id.get(ai_elem.element_id)
            ev_fields = _first_ev_fields(ai_elem, ev_rep.evidence_status if ev_rep else None)
            avail = j.source_availability
            if avail == "explicitly_in_source_images" and not images_available_to_judge:
                avail = "uncertain"
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_ai_element_id=ai_elem.element_id,
                    automated_ai_name=ai_elem.canonical_name,
                    automated_category=j.match_category,
                    automated_strict_tp=True,
                    automated_confidence=j.confidence,
                    automated_explanation=j.explanation,
                    source_availability=avail,
                    competing_candidates=competing,
                    related_ai_element_ids=list(j.related_ai_element_ids),
                    **ev_fields,
                )
            )
        elif j is not None:
            sel_id = j.selected_ai_element_id if (j.selected_ai_element_id in ai_by_id) else None
            cat = j.match_category
            expl = j.explanation
            if cat in STRICT_SEMANTIC_TP_CATEGORIES:
                cat = "UNCERTAIN"
                expl += " [1-to-1 çakışma koruması nedeniyle katı TP sayılmadı.]"
            if sel_id:
                used_ai_ids.add(sel_id)
            ai_elem = ai_by_id.get(sel_id) if sel_id else None
            ev_rep = ev_by_id.get(sel_id) if sel_id else None
            ev_fields = _first_ev_fields(ai_elem, ev_rep.evidence_status if ev_rep else None)
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_ai_element_id=sel_id,
                    automated_ai_name=ai_elem.canonical_name if ai_elem else None,
                    automated_category=cat,
                    automated_strict_tp=False,
                    automated_confidence=j.confidence,
                    automated_explanation=expl,
                    source_availability=(
                        "uncertain"
                        if (j.source_availability == "explicitly_in_source_images" and not images_available_to_judge)
                        else j.source_availability
                    ),
                    competing_candidates=competing,
                    related_ai_element_ids=list(j.related_ai_element_ids),
                    **ev_fields,
                )
            )
        else:
            expert_rows.append(
                EvaluatedExpertRow(
                    expert_ref=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    expert_source=exp_elem.source,
                    expert_definition_excerpt=exp_elem.definition_excerpts[0] if exp_elem.definition_excerpts else None,
                    automated_category="UNCERTAIN",
                    automated_strict_tp=False,
                    automated_confidence="LOW",
                    automated_explanation="Hakem bu uzman unsuru için karar döndürmedi.",
                    source_availability="uncertain",
                    competing_candidates=competing,
                )
            )

    add_judg_by_id = {aj.ai_element_id: aj for aj in last_out.additional_ai_judgments}
    additional_rows: list[EvaluatedAdditionalAIRow] = []
    for ai_elem in parsed_ext.elements:
        if ai_elem.element_id in used_ai_ids:
            continue
        aj = add_judg_by_id.get(ai_elem.element_id)
        ev_rep = ev_by_id.get(ai_elem.element_id)
        ev_fields = _first_ev_fields(ai_elem, ev_rep.evidence_status if ev_rep else None)
        additional_rows.append(
            EvaluatedAdditionalAIRow(
                ai_element_id=ai_elem.element_id,
                ai_name=ai_elem.canonical_name,
                ai_element_type=ai_elem.element_type,
                automated_category=aj.match_category if aj else "UNCERTAIN",
                automated_confidence=aj.confidence if aj else "LOW",
                automated_explanation=aj.explanation if aj else "Ek AI öğesi için hakem kararı döndürülmedi.",
                possible_expert_refs=list(aj.possible_expert_refs) if aj else [],
                **ev_fields,
            )
        )

    raw_recs = []
    if records_owner is not None:
        for r in records_owner[recs_before:]:
            raw_recs.append(r.to_dict() if hasattr(r, "to_dict") else dict(r))
    telemetry = _aggregate_call_telemetry(raw_recs)
    recomputed = _recompute_summary_fields(
        expert_rows,
        additional_rows,
        ai_count=n_ai,
        expert_count=n_exp,
        ev_summary_dict=ev_summary.to_dict(),
    )
    return SemanticEvaluationResult(
        eval_run_id=f"seval-llm-{uuid.uuid4().hex[:10]}",
        attempt_id=attempt_id,
        patent_id=gt_ref.patent_id,
        gt_version=gt_ref.gt_version,
        gt_label=gt_ref.gt_label,
        gt_hash=gt_ref.gt_hash,
        gt_source_documents=list(gt_ref.source_documents),
        evaluation_mode="llm_assisted",
        evaluation_prompt_version=prompt_version,
        evaluation_prompt_sha256=prompt_sha,
        evaluation_provider=provider,
        evaluation_model=model,
        images_available_to_judge=images_available_to_judge,
        ai_count=n_ai,
        expert_count=n_exp,
        exact_metrics=exact_metrics,
        expert_rows=expert_rows,
        additional_ai_rows=additional_rows,
        many_to_one_groups=many_to_one,
        one_to_many_groups=one_to_many,
        execution_metadata={
            "attempts": attempts,
            "overall_notes": list(last_out.overall_notes),
            **telemetry,
        },
        **recomputed,
    )


# ---------------------------------------------------------------------------
# Human Review Corrections, Conflict Prevention & Metric Recalculation
# ---------------------------------------------------------------------------

def apply_human_evaluation_correction(
    eval_result: SemanticEvaluationResult,
    *,
    row_kind: Literal["expert", "additional"] = "expert",
    row_key: str,
    new_category: SemanticMatchCategory | None = None,
    new_ai_element_id: str | None = None,
    new_ai_name: str | None = None,
    human_notes: str = "",
    approve_row: bool = True,
    approve_all: bool = False,
) -> SemanticEvaluationResult:
    """Apply human review correction while preserving original automated decisions & enforcing 1-to-1 TP."""
    exp_rows = [r.model_copy(deep=True) for r in eval_result.expert_rows]
    add_rows = [a.model_copy(deep=True) for a in eval_result.additional_ai_rows]

    if approve_all:
        for r in exp_rows:
            if r.human_review_status == "pending":
                r.human_review_status = "approved"
                r.human_category = r.automated_category
                r.human_strict_tp = r.automated_strict_tp
                r.human_ai_element_id = r.automated_ai_element_id
                r.human_ai_name = r.automated_ai_name
        for a in add_rows:
            if a.human_review_status == "pending":
                a.human_review_status = "approved"
                a.human_category = a.automated_category
    elif row_kind == "expert":
        target = next((r for r in exp_rows if r.expert_ref == row_key), None)
        if target is None:
            raise KeyError(f"Expert row {row_key!r} not found.")
        eff_cat = new_category or target.human_category or target.automated_category
        if eff_cat in ADDITIONAL_CATEGORIES:
            raise ValueError(f"Category {eff_cat!r} is only valid for additional AI rows.")
        eff_is_tp = eff_cat in STRICT_SEMANTIC_TP_CATEGORIES
        eff_ai_id = new_ai_element_id if new_ai_element_id is not None else (
            target.human_ai_element_id if target.human_review_status == "corrected" else target.automated_ai_element_id
        )
        if eff_is_tp and not eff_ai_id:
            raise ValueError(f"Strict TP category {eff_cat!r} requires a valid ai_element_id.")
        if eff_is_tp and eff_ai_id:
            for other in exp_rows:
                if other.expert_ref != target.expert_ref and other.effective_strict_tp() and other.effective_ai_element_id() == eff_ai_id:
                    raise ValueError(
                        f"Conflicting 1-to-1 assignment: AI element {eff_ai_id!r} is already assigned as strict TP to expert ref {other.expert_ref!r}."
                    )
        target.human_category = eff_cat  # type: ignore[assignment]
        target.human_strict_tp = eff_is_tp
        target.human_ai_element_id = eff_ai_id
        if new_ai_name is not None:
            target.human_ai_name = new_ai_name
        elif eff_ai_id == target.automated_ai_element_id:
            target.human_ai_name = target.automated_ai_name
        target.human_notes = human_notes.strip()
        target.human_review_status = (
            "corrected"
            if (eff_cat != target.automated_category or eff_ai_id != target.automated_ai_element_id)
            else ("approved" if approve_row else "pending")
        )
    else:
        target_a = next((a for a in add_rows if a.ai_element_id == row_key), None)
        if target_a is None:
            raise KeyError(f"Additional AI row {row_key!r} not found.")
        eff_cat_a = new_category or target_a.human_category or target_a.automated_category
        if eff_cat_a not in ADDITIONAL_CATEGORIES:
            raise ValueError(f"Category {eff_cat_a!r} is not valid for additional AI rows.")
        target_a.human_category = eff_cat_a  # type: ignore[assignment]
        target_a.human_notes = human_notes.strip()
        target_a.human_review_status = (
            "corrected"
            if eff_cat_a != target_a.automated_category
            else ("approved" if approve_row else "pending")
        )

    recomputed = _recompute_summary_fields(
        exp_rows,
        add_rows,
        ai_count=eval_result.ai_count,
        expert_count=eval_result.expert_count,
        ev_summary_dict=eval_result.source_groundedness_summary,
    )
    return eval_result.model_copy(
        update={
            "expert_rows": exp_rows,
            "additional_ai_rows": add_rows,
            **recomputed,
        }
    )


# ---------------------------------------------------------------------------
# Multi-Case Aggregation & Export Helpers
# ---------------------------------------------------------------------------

def aggregate_semantic_evaluations(
    results: Sequence[SemanticEvaluationResult],
    *,
    split_labels_by_patent: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate evaluations keeping Provisional vs Human-Confirmed and Dev vs Held-out strictly separate."""
    if not results:
        return {"count": 0, "groups": {}}

    def _summarize_group(items: Sequence[SemanticEvaluationResult]) -> dict[str, Any]:
        n = len(items)
        ex_micro = compute_prf_metrics(
            sum(r.exact_metrics.tp for r in items),
            sum(r.exact_metrics.fp for r in items),
            sum(r.exact_metrics.fn for r in items),
        )
        sem_micro = compute_prf_metrics(
            sum(r.provisional_semantic_metrics.tp for r in items),
            sum(r.provisional_semantic_metrics.fp for r in items),
            sum(r.provisional_semantic_metrics.fn for r in items),
        )

        def _macro(vals: list[float | None]) -> float | None:
            clean = [v for v in vals if v is not None]
            return round(sum(clean) / len(clean), 4) if clean else None

        all_human = all(r.human_confirmed_semantic_metrics is not None for r in items)
        human_micro = (
            compute_prf_metrics(
                sum(r.human_confirmed_semantic_metrics.tp for r in items if r.human_confirmed_semantic_metrics),
                sum(r.human_confirmed_semantic_metrics.fp for r in items if r.human_confirmed_semantic_metrics),
                sum(r.human_confirmed_semantic_metrics.fn for r in items if r.human_confirmed_semantic_metrics),
            ).model_dump()
            if all_human
            else None
        )
        cats: Counter[str] = Counter()
        avails: Counter[str] = Counter()
        for r in items:
            cats.update(r.category_counts)
            avails.update(r.source_availability_breakdown)

        return {
            "patent_count": n,
            "patent_ids": [r.patent_id for r in items],
            "exact_micro": ex_micro.model_dump(),
            "exact_macro": {
                "precision": _macro([r.exact_metrics.precision for r in items]),
                "recall": _macro([r.exact_metrics.recall for r in items]),
                "f1": _macro([r.exact_metrics.f1 for r in items]),
            },
            "provisional_semantic_micro": sem_micro.model_dump(),
            "provisional_semantic_macro": {
                "precision": _macro([r.provisional_semantic_metrics.precision for r in items]),
                "recall": _macro([r.provisional_semantic_metrics.recall for r in items]),
                "f1": _macro([r.provisional_semantic_metrics.f1 for r in items]),
            },
            "human_confirmed_semantic_micro": human_micro,
            "category_counts": dict(cats),
            "source_availability_breakdown": dict(avails),
        }

    groups: dict[str, list[SemanticEvaluationResult]] = {}
    for r in results:
        split = (split_labels_by_patent or {}).get(r.patent_id, "all")
        review_bucket = "human_confirmed" if r.human_confirmed_semantic_metrics is not None else "provisional"
        key = f"{split}|{review_bucket}|{r.gt_version}"
        groups.setdefault(key, []).append(r)

    return {
        "count": len(results),
        "groups": {k: _summarize_group(v) for k, v in sorted(groups.items())},
    }


def export_semantic_evaluation_json(eval_result: SemanticEvaluationResult) -> str:
    return json.dumps(eval_result.model_dump(), ensure_ascii=False, indent=2)


def export_semantic_evaluation_csv(eval_result: SemanticEvaluationResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "patent_id",
            "gt_version",
            "attempt_id",
            "row_kind",
            "expert_ref",
            "expert_name",
            "ai_element_id",
            "ai_name",
            "automated_category",
            "automated_strict_tp",
            "human_review_status",
            "human_category",
            "human_notes",
            "source_availability",
            "evidence_document_id",
            "evidence_source_location",
            "evidence_quote",
            "evidence_image_id",
            "evidence_status",
            "competing_candidates",
            "explanation",
        ]
    )
    for r in eval_result.expert_rows:
        writer.writerow(
            [
                eval_result.patent_id,
                eval_result.gt_version,
                eval_result.attempt_id or "",
                "expert",
                r.expert_ref,
                r.expert_name,
                r.effective_ai_element_id() or "",
                r.human_ai_name if r.human_review_status == "corrected" else (r.automated_ai_name or ""),
                r.automated_category,
                str(r.automated_strict_tp).lower(),
                r.human_review_status,
                r.human_category or "",
                r.human_notes,
                r.source_availability,
                r.evidence_document_id or "",
                r.evidence_source_location or "",
                r.evidence_quote or "",
                r.evidence_image_id or "",
                r.evidence_status or "",
                "; ".join(f"{c.ai_element_id}:{c.ai_name}({c.candidate_score:.2f})" for c in r.competing_candidates),
                r.automated_explanation,
            ]
        )
    for a in eval_result.additional_ai_rows:
        writer.writerow(
            [
                eval_result.patent_id,
                eval_result.gt_version,
                eval_result.attempt_id or "",
                "additional_ai",
                "",
                "",
                a.ai_element_id,
                a.ai_name,
                a.automated_category,
                "false",
                a.human_review_status,
                a.human_category or "",
                a.human_notes,
                "",
                a.evidence_document_id or "",
                a.evidence_source_location or "",
                a.evidence_quote or "",
                a.evidence_image_id or "",
                a.evidence_status or "",
                "",
                a.automated_explanation,
            ]
        )
    return "\ufeff" + buf.getvalue()
