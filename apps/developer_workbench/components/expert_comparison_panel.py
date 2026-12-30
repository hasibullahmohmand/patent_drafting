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
