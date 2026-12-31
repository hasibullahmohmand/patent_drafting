"""Reusable inline Expert Comparison panel (side-by-side & aligned diff) with HITL selection."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text

ELEMENT_TYPE_OPTIONS: list[str] = [
    "system",
    "component",
    "component_group",
    "structural_feature",
    "other",
]

STATUS_BADGE_MAP: dict[str, str] = {
    "EXACT_MATCH": "✅ Exact",
    "CONFIRMED_SEMANTIC_MATCH": "🟢 Semantic",
    "SEMANTIC_MATCH_CANDIDATE": "🟡 Semantic Cand.",
    "GRANULARITY_DIFFERENCE": "🟠 Granularity",
    "MISSING_FROM_AI": "❌ Missing",
    "ADDITIONAL_AI_ELEMENT": "➕ Additional",
}

_STATUS_PRIORITY: dict[str, int] = {
    "EXACT_MATCH": 0,
    "CONFIRMED_SEMANTIC_MATCH": 1,
    "SEMANTIC_MATCH_CANDIDATE": 2,
    "GRANULARITY_DIFFERENCE": 3,
    "MISSING_FROM_AI": 4,
    "ADDITIONAL_AI_ELEMENT": 5,
}


def _status_rank(status: str | None) -> int:
    return _STATUS_PRIORITY.get(str(status or ""), 99)


def _format_status(status: str | None) -> str:
    raw = str(status or "")
    return STATUS_BADGE_MAP.get(raw, raw or "—")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    text = str(val).strip()
    return "" if text == "—" else text


def _manual_evidence(quote: str, source_location: str = "Stage 3 Review") -> list[dict[str, Any]]:
    return [
        {
            "document_id": "HITL-MANUAL",
            "document_type": "human_review",
            "source_location": source_location,
            "evidence_modality": "text",
            "quote": quote,
        }
    ]


def _order_key(row: Mapping[str, Any], fallback_idx: int) -> float:
    raw = row.get("Order")
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return float(fallback_idx)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(fallback_idx)


def _clean_parents(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_ids = {str(e.get("element_id") or "").strip() for e in elements}
    cleaned: list[dict[str, Any]] = []
    for elem in elements:
        parent = elem.get("parent_element_id")
        if parent and str(parent).strip() not in valid_ids:
            elem = {**elem, "parent_element_id": None}
        cleaned.append(elem)
    return cleaned


def collect_approved_elements_from_rows(
    *,
    mode: str,
    edited_rows: Sequence[Mapping[str, Any]],
    original_elements: Sequence[Mapping[str, Any]],
    previously_approved: Sequence[Mapping[str, Any]] = (),
    status_filter: str = "All",
) -> list[dict[str, Any]]:
    """Build validated HITL element dicts from any Stage 3 editable table."""
    orig_by_id = {
        str(e.get("element_id") or "").strip(): dict(e)
        for e in original_elements
        if str(e.get("element_id") or "").strip()
    }
    prev_by_id = {
        str(e.get("element_id") or "").strip(): dict(e)
        for e in previously_approved
        if str(e.get("element_id") or "").strip()
    }

    def _from_existing_or_manual(
        *,
        eid: str,
        canonical_name: str,
        element_type: str | None = None,
        parent_element_id: str | None = None,
        technical_role: str | None = None,
        manual_idx: int = 1,
        source_location: str = "Stage 3 Review",
    ) -> dict[str, Any]:
        resolved_id = eid or f"E-MAN-{manual_idx:02d}"
        base = orig_by_id.get(resolved_id) or prev_by_id.get(resolved_id)
        ev = (base or {}).get("evidence") or _manual_evidence(canonical_name, source_location)
        e_type = element_type or str((base or {}).get("element_type") or "component")
        if e_type not in ELEMENT_TYPE_OPTIONS:
            e_type = "component"
        return {
            "element_id": resolved_id,
            "canonical_name": canonical_name,
            "element_type": e_type,
            "parent_element_id": parent_element_id if parent_element_id is not None else (base or {}).get("parent_element_id"),
            "technical_role": technical_role if technical_role is not None else (base or {}).get("technical_role"),
            "evidence": ev,
        }

    if mode == "standard":
        kept = [
            (i, row)
            for i, row in enumerate(edited_rows, start=1)
            if bool(row.get("Approve"))
        ]
        kept.sort(key=lambda pair: (_order_key(pair[1], pair[0]), pair[0]))
        result: list[dict[str, Any]] = []
        for idx, row in kept:
            cname = _clean_str(row.get("canonical_name"))
            if not cname:
                continue
            eid = _clean_str(row.get("element_id"))
            e_type = _clean_str(row.get("element_type")) or None
            parent = _clean_str(row.get("parent_element_id")) or None
            role = _clean_str(row.get("technical_role")) or None
            result.append(
                _from_existing_or_manual(
                    eid=eid,
                    canonical_name=cname,
                    element_type=e_type,
                    parent_element_id=parent,
                    technical_role=role,
                    manual_idx=idx,
                )
            )
        return _clean_parents(result)

    if mode == "side_by_side":
        result = []
        for idx, row in enumerate(edited_rows, start=1):
            if not bool(row.get("Approve")):
                continue
            cname = _clean_str(row.get("AI Extracted Unsur"))
            if not cname:
                continue
            eid = _clean_str(row.get("ID"))
            e_type = _clean_str(row.get("Type")) or None
            result.append(
                _from_existing_or_manual(
                    eid=eid,
                    canonical_name=cname,
                    element_type=e_type,
                    manual_idx=idx,
                )
            )
        return _clean_parents(result)

    if mode == "aligned_diff":
        if status_filter == "All":
            result = []
            seen_ids: set[str] = set()
            manual_counter = 0
            for row in edited_rows:
                if not bool(row.get("Approve")):
                    continue
                ai_id = _clean_str(row.get("AI ID"))
                ai_name = _clean_str(row.get("AI Extracted Unsur"))
                exp_name = _clean_str(row.get("Expert Ground Truth"))
                exp_ref = _clean_str(row.get("Exp Ref"))
                if ai_id and ai_name:
                    if ai_id in seen_ids:
                        continue
                    seen_ids.add(ai_id)
                    result.append(
                        _from_existing_or_manual(
                            eid=ai_id,
                            canonical_name=ai_name,
                            manual_idx=len(result) + 1,
                        )
                    )
                elif exp_name:
                    manual_counter += 1
                    m_id = f"EXP-{exp_ref}" if exp_ref else f"E-MAN-{manual_counter:02d}"
                    while m_id in seen_ids:
                        manual_counter += 1
                        m_id = f"E-MAN-{manual_counter:02d}"
                    seen_ids.add(m_id)
                    result.append(
                        _from_existing_or_manual(
                            eid=m_id,
                            canonical_name=exp_name,
                            element_type="component",
                            manual_idx=manual_counter,
                            source_location="Stage 3 Expert Comparison",
                        )
                    )
            return _clean_parents(result)

        # Filtered view: preserve selections for hidden elements and toggle only visible rows.
        base_selection = list(previously_approved) if previously_approved else list(original_elements)
        selected_map: dict[str, dict[str, Any]] = {}
        order_ids: list[str] = []
        for elem in base_selection:
            eid = str(elem.get("element_id") or "").strip()
            if not eid or eid in selected_map:
                continue
            selected_map[eid] = dict(elem)
            order_ids.append(eid)

        for idx, row in enumerate(edited_rows, start=1):
            is_checked = bool(row.get("Approve"))
            ai_id = _clean_str(row.get("AI ID"))
            ai_name = _clean_str(row.get("AI Extracted Unsur"))
            exp_name = _clean_str(row.get("Expert Ground Truth"))
            exp_ref = _clean_str(row.get("Exp Ref"))

            if ai_id and ai_name:
                if is_checked:
                    if ai_id not in selected_map:
                        selected_map[ai_id] = _from_existing_or_manual(
                            eid=ai_id,
                            canonical_name=ai_name,
                            manual_idx=idx,
                        )
                        order_ids.append(ai_id)
                else:
                    selected_map.pop(ai_id, None)
            elif exp_name:
                m_id = f"EXP-{exp_ref}" if exp_ref else f"E-MAN-{idx:02d}"
                if is_checked:
                    if m_id not in selected_map:
                        selected_map[m_id] = _from_existing_or_manual(
                            eid=m_id,
                            canonical_name=exp_name,
                            element_type="component",
                            manual_idx=idx,
                            source_location="Stage 3 Expert Comparison",
                        )
                        order_ids.append(m_id)
                else:
                    selected_map.pop(m_id, None)

        return _clean_parents([selected_map[eid] for eid in order_ids if eid in selected_map])

    raise ValueError(f"Unsupported review table mode: {mode!r}")


def build_side_by_side_comparison_data(
    ai_elements: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    expert_reference: Mapping[str, Any] | None = None,
    *,
    selected_element_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build side-by-side and aligned comparison rows without Streamlit dependencies."""
    comp_rows = list(comparison.get("rows") or [])

    ai_match_by_id: dict[str, Mapping[str, Any]] = {}
    exp_match_by_key: dict[tuple[str | None, str], Mapping[str, Any]] = {}
    exp_match_by_name: dict[str, Mapping[str, Any]] = {}

    for row in comp_rows:
        ai_id = row.get("ai_element_id")
        exp_ref = row.get("expert_ref_number")
        exp_name = row.get("expert_name")
        row_rank = _status_rank(row.get("match_status"))

        if ai_id:
            prev = ai_match_by_id.get(str(ai_id))
            if prev is None or row_rank < _status_rank(prev.get("match_status")):
                ai_match_by_id[str(ai_id)] = row

        if exp_name:
            ref_str = str(exp_ref) if exp_ref is not None else None
            name_str = str(exp_name)
            key = (ref_str, name_str)
            prev_k = exp_match_by_key.get(key)
            if prev_k is None or row_rank < _status_rank(prev_k.get("match_status")):
                exp_match_by_key[key] = row
            prev_n = exp_match_by_name.get(name_str)
            if prev_n is None or row_rank < _status_rank(prev_n.get("match_status")):
                exp_match_by_name[name_str] = row

    ai_rows: list[dict[str, Any]] = []
    for elem in ai_elements:
        eid = str(elem.get("element_id") or "")
        match = ai_match_by_id.get(eid)
        raw_status = match.get("match_status") if match else "ADDITIONAL_AI_ELEMENT"
        matched_exp = (match.get("expert_name") if match else None) or "—"
        approve = True if selected_element_ids is None else (eid in selected_element_ids)
        ai_rows.append(
            {
                "Approve": approve,
                "ID": eid or "—",
                "AI Extracted Unsur": str(elem.get("canonical_name") or ""),
                "Type": str(elem.get("element_type") or "component"),
                "Status": _format_status(raw_status),
                "Matched Expert": matched_exp,
            }
        )

    expert_rows: list[dict[str, Any]] = []
    if expert_reference and expert_reference.get("elements"):
        raw_expert_elems = list(expert_reference.get("elements") or [])
        for elem in raw_expert_elems:
            ref_val = elem.get("reference_number")
            ref_str = str(ref_val) if ref_val is not None else None
            name_str = str(elem.get("name") or "")
            match = exp_match_by_key.get((ref_str, name_str)) or exp_match_by_name.get(name_str)
            raw_status = match.get("match_status") if match else "MISSING_FROM_AI"
            matched_ai = (
                f"{match.get('ai_element_id')}: {match.get('ai_name')}"
                if match and match.get("ai_element_id") and match.get("ai_name")
                else (match.get("ai_name") if match and match.get("ai_name") else "—")
            )
            expert_rows.append(
                {
                    "Ref": ref_str or "—",
                    "Expert Ground Truth": name_str,
                    "Status": _format_status(raw_status),
                    "Matched AI": matched_ai,
                }
            )
    else:
        seen_expert: set[tuple[str | None, str]] = set()
        for row in comp_rows:
            exp_name = row.get("expert_name")
            if not exp_name:
                continue
            ref_val = row.get("expert_ref_number")
            ref_str = str(ref_val) if ref_val is not None else None
            name_str = str(exp_name)
            key = (ref_str, name_str)
            if key in seen_expert:
                continue
            seen_expert.add(key)
            match = exp_match_by_key.get(key) or row
            raw_status = match.get("match_status")
            matched_ai = (
                f"{match.get('ai_element_id')}: {match.get('ai_name')}"
                if match and match.get("ai_element_id") and match.get("ai_name")
                else (match.get("ai_name") or "—")
            )
            expert_rows.append(
                {
                    "Ref": ref_str or "—",
                    "Expert Ground Truth": name_str,
                    "Status": _format_status(raw_status),
                    "Matched AI": matched_ai,
                }
            )

    aligned_rows: list[dict[str, Any]] = []
    exact_cnt = 0
    sem_or_gran_cnt = 0
    missing_cnt = 0
    additional_cnt = 0

    for row in sorted(comp_rows, key=lambda r: _status_rank(r.get("match_status"))):
        raw_status = str(row.get("match_status") or "")
        if raw_status == "EXACT_MATCH":
            exact_cnt += 1
        elif raw_status in {
            "CONFIRMED_SEMANTIC_MATCH",
            "SEMANTIC_MATCH_CANDIDATE",
            "GRANULARITY_DIFFERENCE",
        }:
            sem_or_gran_cnt += 1
        elif raw_status == "MISSING_FROM_AI":
            missing_cnt += 1
        elif raw_status == "ADDITIONAL_AI_ELEMENT":
            additional_cnt += 1

        ai_id_val = row.get("ai_element_id")
        if ai_id_val:
            ai_id_str = str(ai_id_val)
            approve = True if selected_element_ids is None else (ai_id_str in selected_element_ids)
        else:
            exp_ref_str = _clean_str(row.get("expert_ref_number"))
            manual_id = f"EXP-{exp_ref_str}" if exp_ref_str else ""
            approve = bool(
                selected_element_ids is not None
                and manual_id
                and manual_id in selected_element_ids
            )

        aligned_rows.append(
            {
                "Approve": approve,
                "Status": _format_status(raw_status),
                "RawStatus": raw_status,
                "AI ID": ai_id_val or "—",
                "AI Extracted Unsur": row.get("ai_name") or "—",
                "Exp Ref": row.get("expert_ref_number") or "—",
                "Expert Ground Truth": row.get("expert_name") or "—",
                "Evidence": row.get("evidence_status") or "—",
                "Notes": row.get("notes") or "",
            }
        )

    return {
        "ai_rows": ai_rows,
        "expert_rows": expert_rows,
        "aligned_rows": aligned_rows,
        "counts": {
            "exact": exact_cnt,
            "semantic_or_granularity": sem_or_gran_cnt,
            "missing": missing_cnt,
            "additional": additional_cnt,
        },
    }


def render_inline_expert_comparison(
    ai_elements: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    expert_reference: Mapping[str, Any] | None = None,
    *,
    selected_element_ids: set[str] | None = None,
    key_prefix: str = "ext_cmp",
) -> dict[str, Any]:
    """Render inline Expert Comparison with per-row Approve checkboxes for Tüm Unsurlar."""
    data = build_side_by_side_comparison_data(
        ai_elements,
        comparison,
        expert_reference=expert_reference,
        selected_element_ids=selected_element_ids,
    )
    em = comparison.get("exact_metrics") or {}
    counts = data["counts"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Expert Count", comparison.get("expert_count", len(data["expert_rows"])))
    m2.metric("AI Count", comparison.get("ai_count", len(data["ai_rows"])))
    m3.metric("Exact F1", f"{em.get('f1', 0.0):.4f}", help=metric_tooltip_text("f1"))
    m4.metric("Exact P / R", f"{em.get('precision', 0.0):.3f} / {em.get('recall', 0.0):.3f}")
    m5.metric(
        "Exact / Miss / Extra",
        f"{counts['exact']} / {counts['missing']} / {counts['additional']}",
    )

    sem = comparison.get("semantic_adjudication_summary")
    if sem:
        is_conf = bool(sem.get("is_human_confirmed"))
        badge = "🟢 Human-Confirmed" if is_conf else "🟡 Provisional (AI-Assisted, NOT Human-Confirmed)"
        with st.expander(f"Semantic Adjudication Summary — {badge}", expanded=False):
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Semantic F1", f"{sem['provisional_f1']:.4f}", help=metric_tooltip_text("f1"))
            s2.metric("Semantic P / R", f"{sem['provisional_precision']:.3f} / {sem['provisional_recall']:.3f}")
            s3.metric("Partial Matches", sem["partial_matches"])
            s4.metric("Granularity Diff", sem["granularity_differences"])
            s5.metric("Redundant / Add. Supp.", f"{sem['additional_redundant']} / {sem['additional_supported']}")
            st.caption(f"Manifest: `{sem.get('manifest_path')}`")

    view_mode = st.segmented_control(
        "Comparison View",
        options=["Side-by-Side (AI vs Expert)", "Aligned Diff Table"],
        default="Side-by-Side (AI vs Expert)",
        key=f"{key_prefix}_view_mode",
        label_visibility="collapsed",
    )
    if view_mode is None:
        view_mode = "Side-by-Side (AI vs Expert)"

    if view_mode == "Side-by-Side (AI vs Expert)":
        table_height = min(
            680,
            max(380, 36 * (max(len(data["ai_rows"]), len(data["expert_rows"])) + 1) + 12),
        )
        col_ai, col_exp = st.columns([1.35, 1.0], gap="small")
        with col_ai:
            st.markdown(f"**AI Extracted Unsurlar ({len(data['ai_rows'])}) — check rows for `Tüm Unsurlar`**")
            ai_df = (
                pd.DataFrame(data["ai_rows"])
                if data["ai_rows"]
                else pd.DataFrame(
                    columns=["Approve", "ID", "AI Extracted Unsur", "Type", "Status", "Matched Expert"]
                )
            )
            edited_ai_df = st.data_editor(
                ai_df,
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                height=table_height,
                key=f"{key_prefix}_ai_editor_df",
                column_config={
                    "Approve": st.column_config.CheckboxColumn("Approve", width="small"),
                    "ID": st.column_config.TextColumn("ID", width="small"),
                    "AI Extracted Unsur": st.column_config.TextColumn("AI Extracted Unsur", width="medium"),
                    "Type": st.column_config.SelectboxColumn("Type", options=ELEMENT_TYPE_OPTIONS, width="small"),
                    "Status": st.column_config.TextColumn("Status", disabled=True, width="small"),
                    "Matched Expert": st.column_config.TextColumn("Matched Expert", disabled=True, width="medium"),
                },
            )
        with col_exp:
            st.markdown(f"**Expert Ground Truth ({len(data['expert_rows'])})**")
            st.dataframe(
                pd.DataFrame(data["expert_rows"]),
                hide_index=True,
                width="stretch",
                height=table_height,
                column_config={
                    "Ref": st.column_config.TextColumn("Ref", width="small"),
                    "Expert Ground Truth": st.column_config.TextColumn("Expert Ground Truth", width="medium"),
                    "Status": st.column_config.TextColumn("Status", width="small"),
                    "Matched AI": st.column_config.TextColumn("Matched AI", width="medium"),
                },
            )

        return {
            "mode": "side_by_side",
            "edited_rows": edited_ai_df.to_dict(orient="records"),
            "status_filter": "All",
        }

    status_filter = st.segmented_control(
        "Filter Status",
        options=[
            "All",
            "Exact Match",
            "Semantic / Granularity",
            "Missing from AI",
            "Additional AI",
        ],
        default="All",
        key=f"{key_prefix}_status_filter",
    )
    if status_filter is None:
        status_filter = "All"

    aligned = data["aligned_rows"]
    if status_filter == "Exact Match":
        aligned = [r for r in aligned if r["RawStatus"] == "EXACT_MATCH"]
    elif status_filter == "Semantic / Granularity":
        aligned = [
            r
            for r in aligned
            if r["RawStatus"]
            in {"CONFIRMED_SEMANTIC_MATCH", "SEMANTIC_MATCH_CANDIDATE", "GRANULARITY_DIFFERENCE"}
        ]
    elif status_filter == "Missing from AI":
        aligned = [r for r in aligned if r["RawStatus"] == "MISSING_FROM_AI"]
    elif status_filter == "Additional AI":
        aligned = [r for r in aligned if r["RawStatus"] == "ADDITIONAL_AI_ELEMENT"]

    display_rows = [
        {k: v for k, v in r.items() if k != "RawStatus"}
        for r in aligned
    ]
    aligned_cols = [
        "Approve",
        "Status",
        "AI ID",
        "AI Extracted Unsur",
        "Exp Ref",
        "Expert Ground Truth",
        "Evidence",
        "Notes",
    ]
    edited_aligned_df = st.data_editor(
        pd.DataFrame(display_rows, columns=aligned_cols),
        hide_index=True,
        disabled=[c for c in aligned_cols if c != "Approve"],
        width="stretch",
        key=f"{key_prefix}_aligned_editor_df",
        column_config={
            "Approve": st.column_config.CheckboxColumn("Approve"),
        },
    )
    return {
        "mode": "aligned_diff",
        "edited_rows": edited_aligned_df.to_dict(orient="records"),
        "status_filter": status_filter,
    }


def render_semantic_evaluation_dashboard(
    session: Any,
    *,
    attempt_id: str | None,
    raw_extraction: Mapping[str, Any],
    source_documents: Sequence[Any],
    extraction_model: str | None = None,
    extraction_prompt_version: str | None = None,
    key_prefix: str = "sem_eval",
) -> None:
    """Render GT-A / GT-B semantic Unsur evaluation, human review & exports."""
    if getattr(session, "entry_mode", None) == "new_invention" or not getattr(session, "source_patent_code", None):
        st.info(
            "Mode A (**New Invention**) has no expert ground-truth reference attached. "
            "Load a completed test case in Stage 1 to run GT-A / GT-B semantic evaluation."
        )
        return

    from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
    from apps.developer_workbench.services.evaluation_store import (
        list_evaluations_for_attempt,
        load_semantic_evaluation,
        run_and_cache_semantic_evaluation,
        save_semantic_evaluation,
    )
    from packages.evaluation.semantic_evaluator import (
        SemanticEvaluationResult,
        apply_human_evaluation_correction,
        export_semantic_evaluation_csv,
        export_semantic_evaluation_json,
        load_ground_truth_reference,
    )
    from packages.models.llms.base import load_llm_config

    patent_code = str(session.source_patent_code)
    env_llm = load_llm_config()
    cache = WorkbenchCacheStore()

    st.markdown("#### Semantic Unsur Evaluation (GT-A / GT-B · Evaluation-Only)")
    st.caption(
        "GT-A (consolidated Excel) and GT-B (prepared Tarifname) are strictly separated and NEVER mixed. "
        "Automated semantic metrics are always **provisional** until reviewed and approved by a human."
    )

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        gt_ver = c1.selectbox("Ground Truth", ["GT-B", "GT-A"], index=0, key=f"{key_prefix}_gt")
        eval_mode = c2.selectbox(
            "Evaluation Mode",
            ["deterministic_local", "llm_assisted"],
            index=0,
            key=f"{key_prefix}_mode",
        )
        eval_prov = c3.text_input(
            "Eval Provider",
            value=env_llm.provider or "openai",
            disabled=(eval_mode != "llm_assisted"),
            key=f"{key_prefix}_prov",
        )
        eval_model = c4.text_input(
            "Eval Model",
            value=env_llm.model or "gpt-6.1-terra",
            disabled=(eval_mode != "llm_assisted"),
            key=f"{key_prefix}_model",
        )
        eval_pver = c5.text_input(
            "Eval Prompt Version",
            value="v1",
            disabled=(eval_mode != "llm_assisted"),
            key=f"{key_prefix}_pver",
        )

        auth_eval = False
        if eval_mode == "llm_assisted":
            auth_eval = st.checkbox(
                "Authorize transmitting evaluation inputs (GT + AI extraction + source excerpts) to the configured LLM API",
                value=False,
                key=f"{key_prefix}_auth",
            )
        force_eval = st.checkbox("Force Recompute (bypass cache)", value=False, key=f"{key_prefix}_force")

        b1, b2 = st.columns([2, 2])
        run_btn = b1.button("▶ Evaluate Semantic Matches", type="primary", width="stretch", key=f"{key_prefix}_run_btn")
        saved_evals = list_evaluations_for_attempt(attempt_id) if attempt_id else []
        load_pick: str | None = None
        if saved_evals:
            eval_labels = {
                f"{e['eval_run_id']} · {e['gt_version']} · {e['evaluation_mode']} · {e['human_review_status']}": e["eval_run_id"]
                for e in saved_evals
            }
            chosen_lbl = b2.selectbox("Load Saved Evaluation", list(eval_labels.keys()), key=f"{key_prefix}_saved_sel")
            load_pick = eval_labels[chosen_lbl]
            load_btn = b2.button("Load Selected Evaluation", width="stretch", key=f"{key_prefix}_load_btn")
        else:
            load_btn = False

    if run_btn:
        if eval_mode == "llm_assisted" and not auth_eval:
            st.error("Check the authorization box before running `llm_assisted` semantic evaluation.")
        else:
            try:
                gt_ref = load_ground_truth_reference(patent_code, gt_version=gt_ver)
                recorder = session.get_recorder()
                ev_res = run_and_cache_semantic_evaluation(
                    attempt_id=attempt_id,
                    gt_ref=gt_ref,
                    raw_extraction=raw_extraction,
                    source_documents=source_documents,
                    evaluation_mode=eval_mode,
                    eval_provider=eval_prov.strip(),
                    eval_model=eval_model.strip(),
                    eval_prompt_version=eval_pver.strip() or "v1",
                    cache=cache,
                    recorder=recorder,
                    force_recompute=bool(force_eval),
                )
                session.active_semantic_evaluation = ev_res.model_dump()
                session.sync_recorder(recorder)
                st.success(
                    f"Semantic evaluation `{ev_res.eval_run_id}` complete "
                    f"({'cache HIT' if ev_res.cache_hit else 'computed'})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Semantic evaluation failed: {type(exc).__name__}: {exc}")

    if load_btn and attempt_id and load_pick:
        loaded = load_semantic_evaluation(attempt_id, load_pick)
        session.active_semantic_evaluation = loaded.model_dump()
        st.success(f"Loaded evaluation `{loaded.eval_run_id}` offline (0 LLM calls).")
        st.rerun()

    raw_active = getattr(session, "active_semantic_evaluation", None)
    if not raw_active:
        st.caption("No semantic evaluation loaded yet. Click **▶ Evaluate Semantic Matches** to run offline or with LLM assistance.")
        return

    try:
        ev = SemanticEvaluationResult.model_validate(raw_active)
    except Exception as exc:
        st.warning(f"Stored semantic evaluation could not be parsed: {exc}")
        return

    st.divider()
    st.caption(
        f"**Attempt:** `{ev.attempt_id or 'detached'}` · **Extraction:** `{extraction_model or '—'}` / `{extraction_prompt_version or '—'}` · "
        f"**GT:** `{ev.gt_version}` (`{ev.gt_hash[:8]}`) · **Mode:** `{ev.evaluation_mode}` · "
        f"**Eval Model:** `{ev.evaluation_model or 'deterministic_local'}` · **Eval Prompt:** `{ev.evaluation_prompt_version or '—'}` · "
        f"**Cache HIT:** `{ev.cache_hit}`"
    )

    m1, m2, m3 = st.columns(3)
    with m1.container(border=True):
        st.markdown("**Exact Deterministic Metrics**")
        st.caption(f"P: `{ev.exact_metrics.precision_display}` · R: `{ev.exact_metrics.recall_display}` · F1: `{ev.exact_metrics.f1_display}`")
    with m2.container(border=True):
        st.markdown("**Provisional Semantic Metrics**")
        st.caption("Provisional — automated semantic assessment")
        st.caption(
            f"P: `{ev.provisional_semantic_metrics.precision_display}` · "
            f"R: `{ev.provisional_semantic_metrics.recall_display}` · "
            f"F1: `{ev.provisional_semantic_metrics.f1_display}`"
        )
    with m3.container(border=True):
        st.markdown("**Human-Confirmed Semantic Metrics**")
        if ev.human_confirmed_semantic_metrics is not None:
            hm = ev.human_confirmed_semantic_metrics
            st.caption(f"P: `{hm.precision_display}` · R: `{hm.recall_display}` · F1: `{hm.f1_display}`")
        else:
            rp = ev.review_progress
            st.caption(
                f"`N/A — pending review` (expert {rp.approved_expert_rows}/{rp.total_expert_rows}, "
                f"additional {rp.approved_additional_rows}/{rp.total_additional_rows})"
            )

    sg = ev.source_groundedness_summary or {}
    st.caption(
        f"**Source-Available Recall (extra):** `{ev.source_available_recall_display}` · "
        f"**Source Groundedness:** `{sg.get('source_supported_ai_elements', '—')}/{ev.ai_count}`"
    )

    exp_table_rows = [
        {
            "Ref": r.expert_ref,
            "Expert Element": r.expert_name,
            "AI ID": r.effective_ai_element_id() or "—",
            "AI Name": (r.human_ai_name if r.human_review_status == "corrected" else r.automated_ai_name) or "—",
            "Auto Category": r.automated_category,
            "Human Category": r.human_category or "—",
            "Review": r.human_review_status,
            "Strict TP": r.effective_strict_tp(),
            "Evidence": f"{r.evidence_document_id or '—'} ({r.evidence_status or '—'})",
            "Competing": ", ".join(
                f"{c.ai_element_id}:{c.ai_name}({c.candidate_score:.2f})" for c in r.competing_candidates[:3]
            ),
            "Quote": (r.evidence_quote or "")[:100],
        }
        for r in ev.expert_rows
    ]
    st.markdown("##### Expert Reference Alignment (Global 1-to-1)")
    st.dataframe(pd.DataFrame(exp_table_rows), hide_index=True, width="stretch")

    if ev.additional_ai_rows:
        with st.expander(f"Additional Unmatched AI Elements ({len(ev.additional_ai_rows)})", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "AI ID": a.ai_element_id,
                            "AI Name": a.ai_name,
                            "Auto Category": a.automated_category,
                            "Human Category": a.human_category or "—",
                            "Review": a.human_review_status,
                            "Evidence": f"{a.evidence_document_id or '—'} ({a.evidence_status or '—'})",
                            "Quote": (a.evidence_quote or "")[:100],
                        }
                        for a in ev.additional_ai_rows
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    if ev.many_to_one_groups or ev.one_to_many_groups:
        with st.expander("Granularity Relationships (Many-to-One / One-to-Many)", expanded=False):
            st.json({"many_to_one_groups": ev.many_to_one_groups, "one_to_many_groups": ev.one_to_many_groups})

    st.markdown("##### Human Semantic Review & Correction (separate from HITL approval)")
    with st.container(border=True):
        h1, h2, h3, h4 = st.columns([1.2, 2.0, 2.0, 2.0])
        row_kind = h1.selectbox("Row Kind", ["expert", "additional"], key=f"{key_prefix}_hkind")
        if row_kind == "expert":
            row_opts = [r.expert_ref for r in ev.expert_rows]
            cat_opts = [
                "EXACT_MATCH",
                "SEMANTIC_EQUIVALENT",
                "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
                "PARTIAL_MATCH",
                "GRANULARITY_DIFFERENCE",
                "MISSING",
                "UNCERTAIN",
            ]
        else:
            row_opts = [a.ai_element_id for a in ev.additional_ai_rows]
            cat_opts = ["ADDITIONAL_SUPPORTED", "ADDITIONAL_REDUNDANT", "UNSUPPORTED", "UNCERTAIN"]
        row_key = h2.selectbox("Row Key", row_opts or ["—"], key=f"{key_prefix}_hkey")
        new_cat = h3.selectbox("New Category", cat_opts, key=f"{key_prefix}_hcat")
        ai_override = h4.text_input("AI Element ID Override (opt.)", value="", key=f"{key_prefix}_hai")
        h_notes = st.text_input("Human Review Notes", value="", key=f"{key_prefix}_hnotes")

        hb1, hb2 = st.columns(2)
        if hb1.button("Apply Correction", key=f"{key_prefix}_happly", disabled=not row_opts, width="stretch"):
            try:
                ai_id_clean = ai_override.strip() or None
                ai_name_clean: str | None = None
                if ai_id_clean:
                    for e in (raw_extraction.get("elements") or []):
                        if str(e.get("element_id") or "") == ai_id_clean:
                            ai_name_clean = str(e.get("canonical_name") or "")
                            break
                updated = apply_human_evaluation_correction(
                    ev,
                    row_kind=row_kind,
                    row_key=row_key,
                    new_category=new_cat,
                    new_ai_element_id=ai_id_clean,
                    new_ai_name=ai_name_clean,
                    human_notes=h_notes,
                    approve_row=True,
                )
                save_semantic_evaluation(updated)
                session.active_semantic_evaluation = updated.model_dump()
                st.success(f"Updated review for `{row_kind}:{row_key}`.")
                st.rerun()
            except Exception as exc:
                st.error(f"Correction failed: {exc}")
        if hb2.button("Approve All Rows", key=f"{key_prefix}_happrove_all", width="stretch"):
            updated = apply_human_evaluation_correction(ev, row_key="", approve_all=True)
            save_semantic_evaluation(updated)
            session.active_semantic_evaluation = updated.model_dump()
            st.success("All semantic evaluation rows approved.")
            st.rerun()

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Export CSV",
        data=export_semantic_evaluation_csv(ev),
        file_name=f"semantic_eval_{ev.patent_id}_{ev.gt_version}_{ev.eval_run_id}.csv",
        mime="text/csv",
        width="stretch",
        key=f"{key_prefix}_dl_csv",
    )
    dl2.download_button(
        "Export JSON",
        data=export_semantic_evaluation_json(ev),
        file_name=f"semantic_eval_{ev.patent_id}_{ev.gt_version}_{ev.eval_run_id}.json",
        mime="application/json",
        width="stretch",
        key=f"{key_prefix}_dl_json",
    )
