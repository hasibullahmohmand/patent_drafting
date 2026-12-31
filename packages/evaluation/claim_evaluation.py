"""Phase 5 evaluation, semantic claim alignment, anti-leakage audit, and Track A/B benchmark runner.

Strictly evaluation-only: ground truth claims are NEVER loaded until after ClaimGenerationResult
is finalized. Supports deterministic metrics separated cleanly from optional LLM-as-a-Judge.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from apps.developer_workbench.services.anti_leakage import (
    SourceIdentityResolution,
    resolve_exclusions_from_rows,
)
from packages.domain.claims import (
    ClaimGenerationInput,
    ClaimGenerationResult,
    DraftedClaim,
    parse_turkish_claim_dependencies,
    render_istemler_text,
)
from packages.domain.knowledge import FORBIDDEN_EVAL_DOC_MARKERS
from packages.domain.retrieval import FORBIDDEN_KA_DOCUMENT_TYPES
from packages.evaluation.claim_ground_truth import (
    DEV_GROUND_TRUTH_SPECS,
    GroundTruthClaim,
    PatentGroundTruthClaims,
    extract_patent_ground_truth_claims,
    normalize_claim_text_for_eval,
)
from packages.evaluation.semantic_evaluator import (
    _turkish_content_tokens,
    _turkish_head_stem,
    solve_global_one_to_one_assignment,
)
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Leakage Prevention Audit
# ---------------------------------------------------------------------------

class ClaimLeakageAuditResult(BaseModel):
    """Auditable leakage-prevention check run before and after generation."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    target_patent_id: str
    checks: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    excluded_db_patent_ids: list[int] = Field(default_factory=list)


def audit_claim_generation_leakage(
    claim_input: ClaimGenerationInput,
    *,
    target_patent_id: str,
    ground_truth_loaded_before_generation: bool = False,
    exclusion_resolution: SourceIdentityResolution | None = None,
) -> ClaimLeakageAuditResult:
    """Verify zero target ground truth claims, final PDFs, or duplicate DB IDs entered generation."""
    violations: list[str] = []
    checks: list[str] = []

    if ground_truth_loaded_before_generation:
        violations.append("Ground truth claims were loaded before generation completed.")
    else:
        checks.append("ground_truth_isolated_post_generation")

    # Check source documents summary & evidence items
    for ds in claim_input.source_documents_summary:
        dtype = str(ds.get("document_type") or "").strip().lower()
        did = str(ds.get("document_id") or "").lower()
        title = str(ds.get("title") or "").lower()
        if dtype in FORBIDDEN_KA_DOCUMENT_TYPES:
            violations.append(f"Forbidden document_type {dtype!r} in input ({did}).")
        for m in FORBIDDEN_EVAL_DOC_MARKERS:
            if m.lower() in did or m.lower() in title:
                violations.append(f"Forbidden marker {m!r} in source doc ({did} / {title}).")
    checks.append("source_documents_checked_no_forbidden_markers")

    for ev in claim_input.source_evidence:
        if ev.document_type.strip().lower() in FORBIDDEN_KA_DOCUMENT_TYPES:
            violations.append(f"Forbidden evidence document_type {ev.document_type!r} ({ev.evidence_id}).")
        did = ev.document_id.lower()
        for m in FORBIDDEN_EVAL_DOC_MARKERS:
            if m.lower() in did:
                violations.append(f"Forbidden marker {m!r} in evidence document_id ({did}).")
    checks.append("evidence_items_checked_no_forbidden_markers")

    # Check retrieved reference patents do not include target patent code or excluded DB IDs
    excl_ids = set(claim_input.prior_art_context.excluded_patent_ids)
    if exclusion_resolution is not None:
        excl_ids |= set(exclusion_resolution.excluded_db_patent_ids)
    target_upper = target_patent_id.strip().upper()
    for rp in claim_input.prior_art_context.retrieved_reference_patents:
        rp_code = str(rp.get("patent_code") or "").strip().upper()
        rp_id = rp.get("patent_id")
        if rp_code == target_upper:
            violations.append(f"Target patent {target_upper} appeared in prior_art_context.retrieved_reference_patents.")
        if rp_id is not None and int(rp_id) in excl_ids:
            violations.append(f"Excluded DB patent_id={rp_id} appeared in prior_art_context.retrieved_reference_patents.")
    checks.append("retrieved_prior_art_checked_for_target_exclusion")

    return ClaimLeakageAuditResult(
        passed=(len(violations) == 0),
        target_patent_id=target_upper,
        checks=checks,
        violations=violations,
        excluded_db_patent_ids=sorted(excl_ids),
    )


# ---------------------------------------------------------------------------
# Token / ROUGE-L / Cosine Similarity Helpers
# ---------------------------------------------------------------------------

def _stemmed_tokens(text: str) -> list[str]:
    norm = normalize_claim_text_for_eval(text)
    toks = _turkish_content_tokens(norm)
    out: list[str] = []
    for t in toks:
        if len(t) < 2:
            continue
        st = _turkish_head_stem(t)
        # Generic Turkish agglutinative prefix fallback (first 5 chars) when stem stays long
        if len(st) >= 7:
            st = st[:5]
        out.append(st)
    return out


def _jaccard_tokens(a_toks: Sequence[str], b_toks: Sequence[str]) -> float:
    sa, sb = set(a_toks), set(b_toks)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def compute_rouge_l(candidate: str, reference: str) -> tuple[float, float, float]:
    """Compute token-level ROUGE-L (precision, recall, f1) over normalized Turkish tokens."""
    c_toks = normalize_claim_text_for_eval(candidate).split()
    r_toks = normalize_claim_text_for_eval(reference).split()
    if not c_toks or not r_toks:
        return 0.0, 0.0, 0.0
    # Dynamic programming LCS length
    m, n = len(c_toks), len(r_toks)
    if m * n > 250_000:
        # Cap degenerate cases cleanly using SequenceMatcher blocks
        lcs = sum(b.size for b in SequenceMatcher(None, c_toks, r_toks, autojunk=False).get_matching_blocks())
    else:
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            ci = c_toks[i - 1]
            for j in range(1, n + 1):
                if ci == r_toks[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
            prev = curr
        lcs = prev[n]
    prec = lcs / m
    rec = lcs / n
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _strip_dep_boilerplate(text: str) -> str:
    """Focus similarity on technical claim body rather than dependency/title boilerplate."""
    s = normalize_claim_text_for_eval(text)
    s = re.sub(r"\bile karakterize edilen\b.*$", "", s)
    s = re.sub(r"\b(?:yukaridaki|yukardaki|onceki)\s+istem(?:lerden)?\s+herhangi\s+birindeki\s+gibi\b.*$", "", s)
    s = re.sub(r"\bistem\s+\d+.*$", "", s)
    return collapse_whitespace(s)


def _split_technical_clauses(text: str) -> list[str]:
    """Split a claim into approximate atomic technical feature clauses for P/R/F1."""
    cleaned = collapse_whitespace(re.sub(r"\s*\([^)]*\)", "", text or ""))
    # Remove trailing dependency tail after 'ile karakterize edilen' for dependent claims
    if re.search(r"ile karakterize edilen", cleaned, re.IGNORECASE):
        parts = re.split(r"ile karakterize edilen", cleaned, maxsplit=1, flags=re.IGNORECASE)
        body = parts[0]
    elif re.search(r"olup özelliği", cleaned, re.IGNORECASE):
        body = re.sub(r"olup özelliği\s*;?", ", ", cleaned, flags=re.IGNORECASE)
    else:
        body = cleaned
    raw_clauses = re.split(r"[;,\n•\-]{1,2}", body)
    clauses: list[str] = []
    for rc in raw_clauses:
        toks = _stemmed_tokens(rc)
        if len(toks) >= 2:
            clauses.append(rc.strip())
    return clauses


# ---------------------------------------------------------------------------
# Semantic Claim Alignment (1-to-1 primary + 1-to-many / many-to-1 analysis)
# ---------------------------------------------------------------------------

class ClaimAlignmentPair(BaseModel):
    """Single 1-to-1 aligned pair between a generated claim and a ground truth claim."""

    model_config = ConfigDict(extra="forbid")

    generated_claim_number: int
    ground_truth_claim_number: int
    claim_type_match: bool
    combined_similarity: float
    token_stem_jaccard: float
    rouge_l_f1: float
    normalized_seq_sim: float
    exact_match: bool
    dependency_agrees_after_alignment: bool | None = None
    embedding_similarity: float | None = None


class ClaimAlignmentResult(BaseModel):
    """Complete alignment output preventing duplicate counting in primary metrics."""

    model_config = ConfigDict(extra="forbid")

    matched_pairs: list[ClaimAlignmentPair] = Field(default_factory=list)
    unmatched_generated: list[int] = Field(default_factory=list)
    unmatched_ground_truth: list[int] = Field(default_factory=list)
    one_to_many_candidates: list[dict[str, Any]] = Field(default_factory=list)
    many_to_one_candidates: list[dict[str, Any]] = Field(default_factory=list)


def _pair_similarity(
    gen_claim: DraftedClaim,
    gt_claim: GroundTruthClaim,
    *,
    emb_sim: float | None = None,
) -> tuple[float, float, float, float, bool]:
    g_body = _strip_dep_boilerplate(gen_claim.claim_text)
    t_body = _strip_dep_boilerplate(gt_claim.raw_text)
    g_toks = _stemmed_tokens(g_body or gen_claim.claim_text)
    t_toks = _stemmed_tokens(t_body or gt_claim.raw_text)
    jacc = _jaccard_tokens(g_toks, t_toks)
    _, _, rl_f1 = compute_rouge_l(g_body or gen_claim.claim_text, t_body or gt_claim.raw_text)
    seq_sim = SequenceMatcher(None, g_body or gen_claim.claim_text, t_body or gt_claim.raw_text).ratio()
    exact = normalize_claim_text_for_eval(gen_claim.claim_text) == gt_claim.normalized_text

    if emb_sim is not None:
        combined = 0.45 * emb_sim + 0.25 * jacc + 0.20 * rl_f1 + 0.10 * seq_sim
    else:
        combined = 0.45 * jacc + 0.35 * rl_f1 + 0.20 * seq_sim
    if gen_claim.claim_type == gt_claim.claim_type:
        combined = min(1.0, combined + 0.05)
    return combined, jacc, rl_f1, seq_sim, exact


def align_generated_and_ground_truth_claims(
    gen_claims: Sequence[DraftedClaim],
    gt_claims: Sequence[GroundTruthClaim],
    *,
    min_match_score: float = 0.18,
    embedding_similarity_matrix: Mapping[tuple[int, int], float] | None = None,
) -> ClaimAlignmentResult:
    """Align independent-with-independent and dependent-with-dependent claims using 1-to-1 assignment."""
    matched: list[ClaimAlignmentPair] = []
    used_gen: set[int] = set()
    used_gt: set[int] = set()

    def _align_subset(
        g_sub: Sequence[DraftedClaim],
        t_sub: Sequence[GroundTruthClaim],
        *,
        subset_min_score: float,
    ) -> None:
        if not g_sub or not t_sub:
            return
        score_matrix: list[list[float]] = []
        details: dict[tuple[int, int], tuple[float, float, float, float, bool, float | None]] = {}
        for g in g_sub:
            row_vals: list[float] = []
            for t in t_sub:
                emb_s = (
                    float(embedding_similarity_matrix[(g.claim_number, t.claim_number)])
                    if embedding_similarity_matrix and (g.claim_number, t.claim_number) in embedding_similarity_matrix
                    else None
                )
                comb, jacc, rl_f1, seq_s, exact = _pair_similarity(g, t, emb_sim=emb_s)
                row_vals.append(comb)
                details[(g.claim_number, t.claim_number)] = (comb, jacc, rl_f1, seq_s, exact, emb_s)
            score_matrix.append(row_vals)

        assignment = solve_global_one_to_one_assignment(
            score_matrix,
            min_accept_score=subset_min_score,
        )
        for r_idx, c_idx in assignment.items():
            g_obj = g_sub[r_idx]
            t_obj = t_sub[c_idx]
            g_num, t_num = g_obj.claim_number, t_obj.claim_number
            comb, jacc, rl_f1, seq_s, exact, emb_s = details[(g_num, t_num)]
            used_gen.add(g_num)
            used_gt.add(t_num)
            matched.append(
                ClaimAlignmentPair(
                    generated_claim_number=g_num,
                    ground_truth_claim_number=t_num,
                    claim_type_match=(g_obj.claim_type == t_obj.claim_type),
                    combined_similarity=round(comb, 4),
                    token_stem_jaccard=round(jacc, 4),
                    rouge_l_f1=round(rl_f1, 4),
                    normalized_seq_sim=round(seq_s, 4),
                    exact_match=exact,
                    embedding_similarity=round(emb_s, 4) if emb_s is not None else None,
                )
            )

    _align_subset(
        [g for g in gen_claims if g.claim_type == "independent"],
        [t for t in gt_claims if t.claim_type == "independent"],
        subset_min_score=min(0.05, min_match_score),
    )
    _align_subset(
        [g for g in gen_claims if g.claim_type == "dependent"],
        [t for t in gt_claims if t.claim_type == "dependent"],
        subset_min_score=min_match_score,
    )

    # Check aligned dependency graph agreement
    gen_to_gt = {p.generated_claim_number: p.ground_truth_claim_number for p in matched}
    gen_by_num = {g.claim_number: g for g in gen_claims}
    gt_by_num = {t.claim_number: t for t in gt_claims}

    for p in matched:
        g_obj = gen_by_num[p.generated_claim_number]
        t_obj = gt_by_num[p.ground_truth_claim_number]
        if g_obj.claim_type == "independent" and t_obj.claim_type == "independent":
            p.dependency_agrees_after_alignment = True
            continue
        mapped_gen_parents = {gen_to_gt[d] for d in g_obj.depends_on if d in gen_to_gt}
        gt_parents = set(t_obj.depends_on_numbers)
        if not mapped_gen_parents and not gt_parents:
            p.dependency_agrees_after_alignment = True
        elif mapped_gen_parents and gt_parents:
            # Agree if exact match or non-empty overlap of aligned parent claims
            p.dependency_agrees_after_alignment = bool(mapped_gen_parents & gt_parents)
        else:
            p.dependency_agrees_after_alignment = False

    # Secondary diagnostics: 1-to-many (1 gen covers multiple GT) & many-to-1 (multiple gen split 1 GT)
    one_to_many: list[dict[str, Any]] = []
    many_to_one: list[dict[str, Any]] = []
    for g in gen_claims:
        g_toks = set(_stemmed_tokens(_strip_dep_boilerplate(g.claim_text)))
        if len(g_toks) < 4:
            continue
        covered_gts: list[int] = []
        for t in gt_claims:
            t_toks = set(_stemmed_tokens(_strip_dep_boilerplate(t.raw_text)))
            if len(t_toks) >= 3 and (len(g_toks & t_toks) / len(t_toks)) >= 0.55:
                covered_gts.append(t.claim_number)
        if len(covered_gts) >= 2:
            one_to_many.append({"generated_claim": g.claim_number, "covered_gt_claims": covered_gts})

    for t in gt_claims:
        t_toks = set(_stemmed_tokens(_strip_dep_boilerplate(t.raw_text)))
        if len(t_toks) < 4:
            continue
        covering_gens: list[int] = []
        for g in gen_claims:
            g_toks = set(_stemmed_tokens(_strip_dep_boilerplate(g.claim_text)))
            if len(g_toks) >= 3 and (len(g_toks & t_toks) / len(g_toks)) >= 0.55:
                covering_gens.append(g.claim_number)
        if len(covering_gens) >= 2:
            many_to_one.append({"gt_claim": t.claim_number, "splitting_generated_claims": covering_gens})

    unmatched_g = sorted(g.claim_number for g in gen_claims if g.claim_number not in used_gen)
    unmatched_t = sorted(t.claim_number for t in gt_claims if t.claim_number not in used_gt)
    matched.sort(key=lambda x: x.generated_claim_number)

    return ClaimAlignmentResult(
        matched_pairs=matched,
        unmatched_generated=unmatched_g,
        unmatched_ground_truth=unmatched_t,
        one_to_many_candidates=one_to_many,
        many_to_one_candidates=many_to_one,
    )


# ---------------------------------------------------------------------------
# Metrics A–E
# ---------------------------------------------------------------------------

class StructureMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_claim_count: int
    ground_truth_claim_count: int
    generated_independent_count: int
    ground_truth_independent_count: int
    generated_dependent_count: int
    ground_truth_dependent_count: int
    valid_dependency_pct: float
    dag_error_count: int
    aligned_pair_count: int
    dependency_agreement_after_alignment_pct: float | None = None


class TechnicalContentMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    essential_element_coverage: float | None = None
    technical_feature_precision: float
    technical_feature_recall: float
    technical_feature_f1: float
    independent_claim_feature_coverage: float | None = None
    optional_or_alternative_feature_coverage: float | None = None
    unsupported_feature_rate: float | None = None
    contradiction_rate: float | None = None
    denominator_notes: dict[str, str] = Field(default_factory=dict)


class TextSimilarityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exact_match_count: int
    exact_match_rate: float
    mean_normalized_seq_sim: float
    mean_rouge_l_f1: float
    mean_embedding_similarity: float | None = None


class DraftingQualityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_compliance_rate: float
    dependency_wording_consistency_rate: float
    reference_consistency_rate: float
    narrative_free_conciseness_rate: float
    judge_scores: dict[str, Any] | None = None
    disclaimer: str = "Deterministic drafting heuristics; NOT expert-confirmed legal validity."


class OperationalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    total_latency_seconds: float | None = None
    llm_call_count: int = 0
    retry_count: int = 0
    error_count: int = 0
    validation_failure_count: int = 0
    regeneration_count: int = 0


class ClaimEvaluationResult(BaseModel):
    """Complete per-patent Phase 5 evaluation report (Metrics A–E)."""

    model_config = ConfigDict(extra="forbid")

    patent_id: str
    track: Literal["track_a_isolated", "track_b_e2e", "oracle", "holdout"] = "track_a_isolated"
    is_holdout: bool = False
    evaluated_at: str = Field(default_factory=_utc_now_iso)
    leakage_audit: ClaimLeakageAuditResult | None = None
    alignment: ClaimAlignmentResult
    structure: StructureMetrics
    technical_content: TechnicalContentMetrics
    text_similarity: TextSimilarityMetrics
    drafting_quality: DraftingQualityMetrics
    operational: OperationalMetrics
    ground_truth_anomalies_count: int = 0
    notes: list[str] = Field(default_factory=list)


def _clause_matches(cand_clause: str, ref_clauses: Sequence[str], threshold: float = 0.35) -> bool:
    c_toks = _stemmed_tokens(cand_clause)
    if not c_toks:
        return False
    for rc in ref_clauses:
        r_toks = _stemmed_tokens(rc)
        if _jaccard_tokens(c_toks, r_toks) >= threshold:
            return True
    return False


def evaluate_claim_set(
    gen_result: ClaimGenerationResult,
    gt_claims_doc: PatentGroundTruthClaims,
    *,
    track: Literal["track_a_isolated", "track_b_e2e", "oracle", "holdout"] = "track_a_isolated",
    leakage_audit: ClaimLeakageAuditResult | None = None,
    embedding_similarity_matrix: Mapping[tuple[int, int], float] | None = None,
    operational_override: OperationalMetrics | None = None,
) -> ClaimEvaluationResult:
    """Compute Metrics A–E comparing a generated ClaimGenerationResult against Ground Truth."""
    gen_claims = sorted(gen_result.claims, key=lambda c: c.claim_number)
    gt_claims = sorted(gt_claims_doc.claims, key=lambda c: c.claim_number)

    alignment = align_generated_and_ground_truth_claims(
        gen_claims,
        gt_claims,
        embedding_similarity_matrix=embedding_similarity_matrix,
    )

    # --- A. Structure Metrics ---
    dep_gen = [c for c in gen_claims if c.claim_type == "dependent"]
    valid_deps = 0
    gen_nums = {c.claim_number for c in gen_claims}
    for c in dep_gen:
        if c.depends_on and all(d < c.claim_number and d in gen_nums for d in c.depends_on):
            valid_deps += 1
    valid_dep_pct = (100.0 * valid_deps / len(dep_gen)) if dep_gen else 100.0

    dep_checks = [p.dependency_agrees_after_alignment for p in alignment.matched_pairs if p.dependency_agrees_after_alignment is not None]
    dep_agree_pct = (100.0 * sum(1 for x in dep_checks if x) / len(dep_checks)) if dep_checks else None

    structure = StructureMetrics(
        generated_claim_count=len(gen_claims),
        ground_truth_claim_count=len(gt_claims),
        generated_independent_count=sum(1 for c in gen_claims if c.claim_type == "independent"),
        ground_truth_independent_count=gt_claims_doc.independent_count,
        generated_dependent_count=len(dep_gen),
        ground_truth_dependent_count=gt_claims_doc.dependent_count,
        valid_dependency_pct=round(valid_dep_pct, 2),
        dag_error_count=len(gen_result.dependency_graph.errors),
        aligned_pair_count=len(alignment.matched_pairs),
        dependency_agreement_after_alignment_pct=round(dep_agree_pct, 2) if dep_agree_pct is not None else None,
    )

    # --- B. Technical Content Metrics ---
    gen_ind = next((c for c in gen_claims if c.claim_type == "independent"), None)
    gt_ind = next((c for c in gt_claims if t_is_ind(c)), None)

    essential_cov: float | None = None
    ind_feat_cov: float | None = None
    if gen_ind and gt_ind:
        gt_ind_terms = {
            _turkish_head_stem(pair[0].split()[-1])
            for pair in gt_ind.term_ref_pairs
            if pair[0].strip()
        }
        gen_ind_toks = set(_stemmed_tokens(gen_ind.claim_text))
        if gt_ind_terms:
            hit_terms = sum(1 for t in gt_ind_terms if t in gen_ind_toks)
            essential_cov = round(hit_terms / len(gt_ind_terms), 4)
        gt_ind_clauses = _split_technical_clauses(gt_ind.raw_text)
        gen_ind_clauses = _split_technical_clauses(gen_ind.claim_text)
        if gt_ind_clauses:
            ind_hits = sum(1 for rc in gt_ind_clauses if _clause_matches(rc, gen_ind_clauses, threshold=0.30))
            ind_feat_cov = round(ind_hits / len(gt_ind_clauses), 4)

    all_gen_clauses = [cl for c in gen_claims for cl in _split_technical_clauses(c.claim_text)]
    all_gt_clauses = [cl for c in gt_claims for cl in _split_technical_clauses(c.raw_text)]
    matched_gen_cl = sum(1 for cl in all_gen_clauses if _clause_matches(cl, all_gt_clauses, threshold=0.22))
    matched_gt_cl = sum(1 for cl in all_gt_clauses if _clause_matches(cl, all_gen_clauses, threshold=0.22))
    feat_p = (matched_gen_cl / len(all_gen_clauses)) if all_gen_clauses else 0.0
    feat_r = (matched_gt_cl / len(all_gt_clauses)) if all_gt_clauses else 0.0
    feat_f1 = (2 * feat_p * feat_r / (feat_p + feat_r)) if (feat_p + feat_r) > 0 else 0.0

    # Optional / alternative feature coverage across dependent claims
    gen_dep_clauses = [cl for c in dep_gen for cl in _split_technical_clauses(c.claim_text)]
    gt_dep_clauses = [cl for c in gt_claims if c.claim_type == "dependent" for cl in _split_technical_clauses(c.raw_text)]
    opt_cov = (
        round(sum(1 for rc in gt_dep_clauses if _clause_matches(rc, gen_dep_clauses, threshold=0.22)) / len(gt_dep_clauses), 4)
        if gt_dep_clauses
        else None
    )

    val_res = gen_result.validation_result
    unsupported_cnt = (
        sum(1 for i in (val_res.errors + val_res.warnings) if "unsupported" in i.check_name.lower() or "grounding" in i.check_name.lower())
        if val_res
        else 0
    )
    contra_cnt = (
        sum(1 for i in (val_res.errors + val_res.warnings) if "contradict" in i.check_name.lower() or "incompat" in i.check_name.lower())
        if val_res
        else 0
    )
    denom_claims = max(1, len(gen_claims))

    technical_content = TechnicalContentMetrics(
        essential_element_coverage=essential_cov,
        technical_feature_precision=round(feat_p, 4),
        technical_feature_recall=round(feat_r, 4),
        technical_feature_f1=round(feat_f1, 4),
        independent_claim_feature_coverage=ind_feat_cov,
        optional_or_alternative_feature_coverage=opt_cov,
        unsupported_feature_rate=round(unsupported_cnt / denom_claims, 4) if val_res else None,
        contradiction_rate=round(contra_cnt / denom_claims, 4) if val_res else None,
        denominator_notes={
            "technical_feature_precision": f"{matched_gen_cl}/{len(all_gen_clauses)} generated clauses matched GT clauses (Turkish prefix-stem Jaccard >= 0.22)",
            "technical_feature_recall": f"{matched_gt_cl}/{len(all_gt_clauses)} GT clauses matched generated clauses (Turkish prefix-stem Jaccard >= 0.22)",
            "essential_element_coverage": "GT independent claim element prefix-stems present in generated independent claim",
        },
    )

    # --- C. Text Similarity Metrics (supplementary) ---
    pairs = alignment.matched_pairs
    exact_cnt = sum(1 for p in pairs if p.exact_match)
    denom_gt = max(1, len(gt_claims))
    mean_seq = (sum(p.normalized_seq_sim for p in pairs) / len(pairs)) if pairs else 0.0
    mean_rl = (sum(p.rouge_l_f1 for p in pairs) / len(pairs)) if pairs else 0.0
    emb_vals = [p.embedding_similarity for p in pairs if p.embedding_similarity is not None]
    text_sim = TextSimilarityMetrics(
        exact_match_count=exact_cnt,
        exact_match_rate=round(exact_cnt / denom_gt, 4),
        mean_normalized_seq_sim=round(mean_seq, 4),
        mean_rouge_l_f1=round(mean_rl, 4),
        mean_embedding_similarity=round(sum(emb_vals) / len(emb_vals), 4) if emb_vals else None,
    )

    # --- D. Drafting Quality (deterministic heuristics only) ---
    tpl_ok = sum(
        1
        for c in gen_claims
        if ("ile karakterize edilen" in normalize_turkish(c.claim_text) if gen_result.claim_style == "ile_karakterize_edilen" else "olup ozelligi" in normalize_turkish(c.claim_text))
    )
    dep_word_ok = 0
    for c in dep_gen:
        p_deps, p_mode, _ = parse_turkish_claim_dependencies(c.claim_text, c.claim_number)
        if p_mode == "any_preceding" and set(c.depends_on) == set(range(1, c.claim_number)):
            dep_word_ok += 1
        elif sorted(set(p_deps)) == sorted(set(c.depends_on)):
            dep_word_ok += 1

    ref_err_claims = {
        i.claim_number
        for i in (val_res.errors if val_res else [])
        if "reference" in i.check_name.lower() and i.claim_number is not None
    }
    narrative_markers = ("bu sayede", "avantaj", "daha iyi", "amaclanmaktadir", "amaçlanmaktadır")
    concise_ok = sum(
        1 for c in gen_claims if not any(nm in c.claim_text.lower() for nm in narrative_markers)
    )
    n_gen = max(1, len(gen_claims))
    drafting_q = DraftingQualityMetrics(
        template_compliance_rate=round(tpl_ok / n_gen, 4),
        dependency_wording_consistency_rate=round((dep_word_ok / len(dep_gen)) if dep_gen else 1.0, 4),
        reference_consistency_rate=round((len(gen_claims) - len(ref_err_claims)) / n_gen, 4),
        narrative_free_conciseness_rate=round(concise_ok / n_gen, 4),
    )

    # --- E. Operational Metrics ---
    op = operational_override or OperationalMetrics(
        provider=str(gen_result.execution_metadata.get("provider") or "") or None,
        model=str(gen_result.execution_metadata.get("model") or "") or None,
        total_input_tokens=gen_result.execution_metadata.get("total_input_tokens"),
        total_output_tokens=gen_result.execution_metadata.get("total_output_tokens"),
        total_latency_seconds=gen_result.execution_metadata.get("latency_seconds"),
        llm_call_count=int(gen_result.execution_metadata.get("llm_call_count") or 0),
        retry_count=int(gen_result.execution_metadata.get("retry_count") or 0),
        error_count=len(val_res.errors) if val_res else 0,
        validation_failure_count=0 if (val_res and val_res.is_valid) else 1,
        regeneration_count=int(gen_result.execution_metadata.get("draft_revision_count") or 0),
    )

    return ClaimEvaluationResult(
        patent_id=gt_claims_doc.patent_id,
        track=track,
        is_holdout=gt_claims_doc.is_holdout,
        leakage_audit=leakage_audit,
        alignment=alignment,
        structure=structure,
        technical_content=technical_content,
        text_similarity=text_sim,
        drafting_quality=drafting_q,
        operational=op,
        ground_truth_anomalies_count=len(gt_claims_doc.anomalies),
    )


def t_is_ind(c: GroundTruthClaim) -> bool:
    return c.claim_type == "independent"


def save_patent_evaluation_artifacts(
    output_dir: Path | str,
    *,
    gt_claims_doc: PatentGroundTruthClaims,
    claim_input: ClaimGenerationInput,
    feature_analysis: Mapping[str, Any],
    claim_plan: Mapping[str, Any],
    dependency_graph: Mapping[str, Any],
    gen_result: ClaimGenerationResult,
    eval_result: ClaimEvaluationResult,
) -> Path:
    """Persist all per-patent Phase 5 evaluation artifacts in a structured directory."""
    out = Path(output_dir) / gt_claims_doc.patent_id
    out.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out / "ground_truth_claims.json", gt_claims_doc.model_dump())
    _write_json_atomic(out / "phase5_input_snapshot.json", claim_input.model_dump())
    _write_json_atomic(out / "input_tanims.json", [t.model_dump() for t in claim_input.tanims])
    _write_json_atomic(out / "feature_analysis.json", dict(feature_analysis))
    _write_json_atomic(out / "claim_plan.json", dict(claim_plan))
    _write_json_atomic(out / "dependency_graph.json", dict(dependency_graph))
    mermaid_str = str(dependency_graph.get("mermaid_diagram") or "")
    if mermaid_str:
        (out / "dependency_graph.mmd").write_text(mermaid_str + "\n", encoding="utf-8")
    dot_str = str(dependency_graph.get("graphviz_dot") or "")
    if dot_str:
        (out / "dependency_graph.dot").write_text(dot_str + "\n", encoding="utf-8")
    _write_json_atomic(out / "generated_claims.json", gen_result.model_dump())
    (out / "istemler.txt").write_text(render_istemler_text(gen_result.claims), encoding="utf-8")
    _write_json_atomic(
        out / "validation_report.json",
        gen_result.validation_result.model_dump() if gen_result.validation_result else {},
    )
    _write_json_atomic(out / "claim_alignment.json", eval_result.alignment.model_dump())
    _write_json_atomic(out / "evaluation_metrics.json", eval_result.model_dump())

    # Per-claim comparison markdown
    comp_lines = [
        f"# Claim Comparison — {gt_claims_doc.patent_id} ({eval_result.track})",
        "",
        f"- Generated: `{eval_result.structure.generated_claim_count}` claims · GT: `{eval_result.structure.ground_truth_claim_count}` claims",
        f"- Aligned 1-to-1: `{eval_result.structure.aligned_pair_count}` · Feature F1: `{eval_result.technical_content.technical_feature_f1:.3f}` · ROUGE-L: `{eval_result.text_similarity.mean_rouge_l_f1:.3f}`",
        "",
        "| Gen # | GT # | Combined Sim | Stem Jaccard | ROUGE-L | Dep Agree |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for p in eval_result.alignment.matched_pairs:
        comp_lines.append(
            f"| {p.generated_claim_number} | {p.ground_truth_claim_number} | {p.combined_similarity:.3f} | {p.token_stem_jaccard:.3f} | {p.rouge_l_f1:.3f} | {p.dependency_agrees_after_alignment} |"
        )
    (out / "per_claim_comparison.md").write_text("\n".join(comp_lines) + "\n", encoding="utf-8")
    return out


def render_consolidated_benchmark_report(
    eval_results: Sequence[ClaimEvaluationResult],
    *,
    title: str = "Phase 5 Benchmark Report — Turkish Patent Claim Generation",
    model_info: Mapping[str, Any] | None = None,
    methodology_notes: Sequence[str] = (),
    blockers: Sequence[str] = (),
) -> str:
    """Render consolidated human-readable Markdown report across evaluated patents."""
    lines = [
        f"# {title}",
        "",
        f"Generated: `{_utc_now_iso()}`",
        "",
    ]
    if model_info:
        lines.extend(
            [
                "## Test Configuration & Model",
                f"- Provider: `{model_info.get('provider', 'N/A')}`",
                f"- Model: `{model_info.get('model', 'N/A')}`",
                f"- Prompt Version: `{model_info.get('prompt_version', 'v1')}`",
                f"- Claim Style: `{model_info.get('claim_style', 'ile_karakterize_edilen')}`",
                "",
            ]
        )
    if methodology_notes:
        lines.append("## Methodology & Leakage Prevention")
        for n in methodology_notes:
            lines.append(f"- {n}")
        lines.append("")

    if eval_results:
        lines.extend(
            [
                "## Per-Patent Results",
                "",
                "| Patent | Track | Gen/GT | Valid Dep % | Dep Agree % | Ess. Cov | Feat P / R / F1 | ROUGE-L | Template % | Leak Pass |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---|",
            ]
        )
        for r in eval_results:
            dep_ag = f"{r.structure.dependency_agreement_after_alignment_pct:.1f}%" if r.structure.dependency_agreement_after_alignment_pct is not None else "N/A"
            ess = f"{r.technical_content.essential_element_coverage:.2f}" if r.technical_content.essential_element_coverage is not None else "N/A"
            leak = "PASS" if (r.leakage_audit and r.leakage_audit.passed) else "CHECK"
            lines.append(
                f"| {r.patent_id} | {r.track} | {r.structure.generated_claim_count}/{r.structure.ground_truth_claim_count} "
                f"| {r.structure.valid_dependency_pct:.1f}% | {dep_ag} | {ess} "
                f"| {r.technical_content.technical_feature_precision:.2f}/{r.technical_content.technical_feature_recall:.2f}/{r.technical_content.technical_feature_f1:.2f} "
                f"| {r.text_similarity.mean_rouge_l_f1:.3f} | {r.drafting_quality.template_compliance_rate*100:.0f}% | {leak} |"
            )
        lines.append("")

        n = len(eval_results)
        avg_f1 = sum(r.technical_content.technical_feature_f1 for r in eval_results) / n
        avg_rl = sum(r.text_similarity.mean_rouge_l_f1 for r in eval_results) / n
        avg_dep = sum(r.structure.valid_dependency_pct for r in eval_results) / n
        avg_tpl = sum(r.drafting_quality.template_compliance_rate for r in eval_results) / n
        lines.extend(
            [
                "## Aggregated Summary",
                f"- Patents evaluated: `{n}`",
                f"- Mean Technical Feature F1: `{avg_f1:.4f}`",
                f"- Mean ROUGE-L F1: `{avg_rl:.4f}`",
                f"- Mean Valid Dependency %: `{avg_dep:.2f}%`",
                f"- Mean Template Compliance: `{avg_tpl*100:.1f}%`",
                "",
                "> Note: Automated evaluation scores measure structural consistency and semantic/lexical overlap; they are **NOT** expert-confirmed legal validity.",
                "",
            ]
        )

    if blockers:
        lines.append("## Blockers & Limitations")
        for b in blockers:
            lines.append(f"- {b}")
        lines.append("")

    return "\n".join(lines)
