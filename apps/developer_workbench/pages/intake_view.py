"""Stage 1 — Document Intake (Mode A New Invention & Mode B Completed Cases)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.anti_leakage import resolve_source_patent_exclusions
from apps.developer_workbench.services.case_inventory_service import discover_test_folder_cases
from apps.developer_workbench.services.document_intake_service import (
    process_uploaded_invention_files,
    process_uploaded_test_case_files,
    remove_image_from_intake_bundle,
)
from apps.developer_workbench.services.extraction_service import load_semantic_adjudication_for_case
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature


def _store_bundle_in_session(session: WorkbenchSession, bundle: object, leakage: dict) -> None:
    docs_serialized = [d.model_dump() for d in bundle.source_documents]  # type: ignore[attr-defined]
    session.entry_mode = bundle.mode  # type: ignore[attr-defined]
    session.source_patent_code = bundle.case_id if bundle.mode == "completed_case" else None  # type: ignore[attr-defined]
    session.invention_title = bundle.title  # type: ignore[attr-defined]
    session.intake_bundle = {
        "mode": bundle.mode,  # type: ignore[attr-defined]
        "case_id": bundle.case_id,  # type: ignore[attr-defined]
        "title": bundle.title,  # type: ignore[attr-defined]
        "origin_tag": bundle.origin_tag,  # type: ignore[attr-defined]
        "source_documents": docs_serialized,
        "metadata": bundle.metadata,  # type: ignore[attr-defined]
        "document_hashes": bundle.document_hashes,  # type: ignore[attr-defined]
        "image_hashes": bundle.image_hashes,  # type: ignore[attr-defined]
        "warnings": bundle.warnings,  # type: ignore[attr-defined]
        "unsupported_files": bundle.unsupported_files,  # type: ignore[attr-defined]
        "expert_reference": bundle.expert_reference.to_dict() if bundle.expert_reference else None,  # type: ignore[attr-defined]
        "evaluation_only_files": bundle.evaluation_only_files,  # type: ignore[attr-defined]
        "search_report_files": bundle.search_report_files,  # type: ignore[attr-defined]
        "image_inventory": bundle.image_inventory,  # type: ignore[attr-defined]
    }
    session.leakage_resolution = leakage
    session.intake_signature = hash_signature(
        {
            "case_id": bundle.case_id,  # type: ignore[attr-defined]
            "doc_hashes": bundle.document_hashes,  # type: ignore[attr-defined]
            "img_hashes": bundle.image_hashes,  # type: ignore[attr-defined]
        }
    )
    if bundle.mode == "completed_case":  # type: ignore[attr-defined]
        session.semantic_adjudication_overlay = load_semantic_adjudication_for_case(bundle.case_id)  # type: ignore[attr-defined]
    else:
        session.semantic_adjudication_overlay = None


def _render_bundle_preview(session: WorkbenchSession) -> None:
    bundle = session.intake_bundle
    if not bundle:
        return
    st.divider()
    st.markdown(f"#### Loaded Inputs — `{bundle['case_id']}` (`{bundle['origin_tag']}`)")
    if bundle.get("title"):
        st.markdown(f"**Title:** {bundle['title']}")
    for warn in bundle.get("warnings") or []:
        st.warning(warn)
    for unsup in bundle.get("unsupported_files") or []:
        st.error(f"Unsupported format skipped: `{unsup['file_name']}` ({unsup['extension']}) — {unsup['reason']}")

    docs = bundle.get("source_documents") or []
    if docs:
        tabs = st.tabs([f"{d['document_id']} ({d['document_type']})" for d in docs])
        for tab, doc in zip(tabs, docs):
            with tab:
                st.caption(
                    f"Origin: `{bundle['origin_tag']}` · Chars: `{len(doc['text'])}` · "
                    f"SHA-256: `{str((bundle.get('document_hashes') or {}).get(doc['document_id'], ''))[:16]}...` · "
                    f"Images: `{len(doc.get('images') or [])}`"
                )
                st.text_area(
                    f"preview_{doc['document_id']}",
                    value=doc["text"],
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )
                imgs = doc.get("images") or []
                if imgs:
                    icols = st.columns(min(4, len(imgs)))
                    for i, img in enumerate(imgs):
                        p = Path(img["local_path"])
                        with icols[i % len(icols)]:
                            with st.container(border=True):
                                if p.is_file():
                                    st.image(str(p), caption=f"{img['image_id']} ({img.get('width')}×{img.get('height')})", width="stretch")
                                else:
                                    st.caption(f"Missing image: {img['image_id']}")
                                if st.button(
                                    "🗑️ Remove",
                                    key=f"rm_img_{session.session_id}_{doc['document_id']}_{img['image_id']}",
                                    width="stretch",
                                ):
                                    updated, removed = remove_image_from_intake_bundle(
                                        bundle,
                                        document_id=doc["document_id"],
                                        image_id=img["image_id"],
                                    )
                                    if removed:
                                        session.intake_bundle = updated
                                        session.intake_signature = hash_signature(
                                            {
                                                "case_id": updated["case_id"],
                                                "doc_hashes": updated.get("document_hashes") or {},
                                                "img_hashes": updated.get("image_hashes") or {},
                                            }
                                        )
                                        recorder = session.get_recorder()
                                        recorder.record(
                                            stage_name="document_intake",
                                            operation_status="executed",
                                            service_or_agent="remove_image_from_intake_bundle",
                                            file_path="apps/developer_workbench/services/document_intake_service.py",
                                            symbol_name="remove_image_from_intake_bundle",
                                            inputs_summary={
                                                "document_id": doc["document_id"],
                                                "image_id": img["image_id"],
                                            },
                                            outputs_summary={
                                                "remaining_images": len(updated.get("image_hashes") or {}),
                                            },
                                        )
                                        session.sync_recorder(recorder)
                                        st.rerun()

    if bundle.get("evaluation_only_files"):
        with st.expander(f"🔒 Quarantined Evaluation-Only References ({len(bundle['evaluation_only_files'])})", expanded=False):
            st.caption("These files are NEVER included in LLM extraction or generation prompts.")
            st.dataframe(
                pd.DataFrame(bundle["evaluation_only_files"])[["name", "relative_path", "suffix", "size_bytes"]],
                hide_index=True,
                width="stretch",
            )


def render_intake_page(session: WorkbenchSession) -> None:
    st.markdown("### Stage 1 — Document Intake")
    mode = st.segmented_control(
        "Entry Mode",
        options=["Mode A — New Patent", "Mode B — Test Mode"],
        default="Mode B — Test Mode" if session.entry_mode == "completed_case" else "Mode A — New Patent",
        key="intake_mode_selector",
    )
    if mode is None:
        mode = "Mode B — Test Mode" if session.entry_mode == "completed_case" else "Mode A — New Patent"

    if mode == "Mode A — New Patent":
        st.info(
            "Primary inputs are **Araştırma Raporu** and **BBF ile İlgili Notlar / Buluşçu ile Soru-Cevap / Önemli Notlar** "
            "(multiple files supported). **BBF** is optional/recommended when available. "
            "Files remain local unless you explicitly click an inference button. A completed Tanım is NOT required."
        )
        with st.form("new_invention_intake_form"):
            title = st.text_input("Invention Title (optional)", value=session.invention_title or "")
            domain_note = st.text_input("Technical Domain / Internal Notes (optional)", value="")
            sr_files = st.file_uploader(
                "Araştırma Raporu (Primary — .docx, .pdf, .txt, .md)",
                accept_multiple_files=True,
                key="upload_sr",
            )
            notes_files = st.file_uploader(
                "BBF ile İlgili Notlar / Buluşçu ile Soru-Cevap / Önemli Notlar (Primary — multiple files)",
                accept_multiple_files=True,
                key="upload_notes",
            )
            bbf_files = st.file_uploader(
                "BBF — Buluş Bildirim Formu (Recommended if available — .docx, .pdf, .txt, .md)",
                accept_multiple_files=True,
                key="upload_bbf",
            )
            other_files = st.file_uploader(
                "Technical Images & Other Supporting Docs (.png, .jpg, .webp, .docx, .pdf)",
                accept_multiple_files=True,
                key="upload_other",
            )
            manual_exclude = st.text_input(
                "Optional Manual Exclusion Patent Codes (comma-separated, e.g. P0257)",
                value="",
            )
            include_emb_imgs = st.checkbox("Extract embedded images from DOCX/PDF", value=True)
            submitted = st.form_submit_button("Process & Load New Invention Inputs", type="primary")

        if submitted:
            all_uploads: list[tuple[str, bytes, str]] = []
            for f in sr_files or []:
                all_uploads.append((f.name, f.getvalue(), "search_report"))
            for f in notes_files or []:
                all_uploads.append((f.name, f.getvalue(), "inventor_notes"))
            for f in bbf_files or []:
                all_uploads.append((f.name, f.getvalue(), "bbf"))
            for f in other_files or []:
                ext = Path(f.name).suffix.lower()
                dtype = "technical_image" if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"} else "supporting_doc"
                all_uploads.append((f.name, f.getvalue(), dtype))

            if not all_uploads:
                st.error("Upload at least one source document or technical image.")
            else:
                bundle = process_uploaded_invention_files(
                    session_id=session.session_id,
                    title=title or None,
                    files=all_uploads,
                    metadata={"domain_note": domain_note},
                    include_embedded_images=include_emb_imgs,
                )
                excl_codes = [c.strip() for c in manual_exclude.split(",") if c.strip()]
                leakage = resolve_source_patent_exclusions(
                    title=title or None,
                    is_completed_case=False,
                    manual_exclude_codes=excl_codes,
                ).to_dict()
                _store_bundle_in_session(session, bundle, leakage)
                recorder = session.get_recorder()
                recorder.record(
                    stage_name="document_intake",
                    operation_status="executed",
                    service_or_agent="process_uploaded_invention_files",
                    file_path="apps/developer_workbench/services/document_intake_service.py",
                    symbol_name="process_uploaded_invention_files",
                    inputs_summary={"file_count": len(all_uploads), "manual_exclude_codes": excl_codes},
                    outputs_summary={"loaded_docs": len(bundle.source_documents), "unsupported": len(bundle.unsupported_files)},
                )
                session.sync_recorder(recorder)
                st.success(f"Loaded {len(bundle.source_documents)} source document(s) locally.")
                st.rerun()

    else:
        st.markdown("#### Test Mode — Select Patent Folder (`data/evaluation/`)")
        if "test_folders_cache" not in st.session_state or st.button("Refresh Test Folders", key="refresh_test_folders_btn"):
            st.session_state["test_folders_cache"] = discover_test_folder_cases()
        test_folders = st.session_state["test_folders_cache"]

        if not test_folders:
            st.error("No test patent folders found under `data/evaluation/`.")
            _render_bundle_preview(session)
            return

        rows = [
            {
                "Patent Code": e.patent_code,
                "Test Folder": e.folder_name,
                "Expert Ground Truth (Eval Only)": f"{e.expert_unsur_count} Unsurlar" if e.expert_unsur_available else "MISSING",
                "Quarantined GT Files": e.quarantined_eval_only_count,
            }
            for e in test_folders
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        folder_codes = [e.patent_code for e in test_folders]
        folder_map = {e.patent_code: e for e in test_folders}
        default_idx = folder_codes.index(session.source_patent_code) if session.source_patent_code in folder_codes else 0
        selected_code = st.selectbox(
            "Select Test Patent (from data/evaluation/)",
            folder_codes,
            index=default_idx,
            format_func=lambda code: f"{code} — {folder_map[code].folder_name}",
            key="intake_test_case_select",
        )
        sel_entry = folder_map[selected_code]

        st.info(
            f"Selected test folder: **`{sel_entry.folder_name}`**. "
            "Files from this folder are **NOT** auto-loaded. Manually upload only the specific input files you want to analyze below. "
            "Database anti-leakage exclusion and evaluation-only ground-truth quarantine remain active."
        )

        with st.form(f"test_mode_intake_form_{selected_code}"):
            title = st.text_input(
                "Invention Title (optional)",
                value=sel_entry.expert_title or "",
            )
            sr_files = st.file_uploader(
                "Araştırma Raporu (.docx, .pdf, .txt, .md)",
                accept_multiple_files=True,
                key=f"test_upload_sr_{selected_code}",
            )
            notes_files = st.file_uploader(
                "BBF ile İlgili Notlar / Buluşçu ile Soru-Cevap / Önemli Notlar (multiple files)",
                accept_multiple_files=True,
                key=f"test_upload_notes_{selected_code}",
            )
            bbf_files = st.file_uploader(
                "BBF — Buluş Bildirim Formu (.docx, .pdf, .txt, .md)",
                accept_multiple_files=True,
                key=f"test_upload_bbf_{selected_code}",
            )
            other_files = st.file_uploader(
                "Technical Images & Other Supporting Docs (.png, .jpg, .webp, .docx, .pdf)",
                accept_multiple_files=True,
                key=f"test_upload_other_{selected_code}",
            )
            include_emb_imgs = st.checkbox("Extract embedded images from DOCX/PDF", value=True)
            submitted_test = st.form_submit_button(
                f"Process & Load Uploaded Inputs for {selected_code}",
                type="primary",
            )

        if submitted_test:
            all_uploads: list[tuple[str, bytes, str]] = []
            for f in sr_files or []:
                all_uploads.append((f.name, f.getvalue(), "search_report"))
            for f in notes_files or []:
                all_uploads.append((f.name, f.getvalue(), "inventor_notes"))
            for f in bbf_files or []:
                all_uploads.append((f.name, f.getvalue(), "bbf"))
            for f in other_files or []:
                ext = Path(f.name).suffix.lower()
                dtype = "technical_image" if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"} else "supporting_doc"
                all_uploads.append((f.name, f.getvalue(), dtype))

            if not all_uploads:
                st.error("Upload at least one input file for the selected test patent.")
            else:
                bundle = process_uploaded_test_case_files(
                    session_id=session.session_id,
                    patent_code=selected_code,
                    title=title or None,
                    files=all_uploads,
                    include_embedded_images=include_emb_imgs,
                )
                if not bundle.source_documents:
                    for warn in bundle.warnings:
                        st.warning(warn)
                    for unsup in bundle.unsupported_files:
                        st.error(f"Blocked / unsupported file: `{unsup['file_name']}` ({unsup['extension']}) — {unsup['reason']}")
                    st.error("No valid input documents remain after validation. Upload allowed pre-drafting files.")
                else:
                    leakage = resolve_source_patent_exclusions(
                        patent_code=selected_code,
                        title=bundle.title,
                        is_completed_case=True,
                    ).to_dict()
                    _store_bundle_in_session(session, bundle, leakage)
                    recorder = session.get_recorder()
                    recorder.record(
                        stage_name="document_intake",
                        operation_status="executed",
                        service_or_agent="process_uploaded_test_case_files",
                        file_path="apps/developer_workbench/services/document_intake_service.py",
                        symbol_name="process_uploaded_test_case_files",
                        inputs_summary={
                            "patent_code": selected_code,
                            "uploaded_file_count": len(all_uploads),
                            "folder_name": sel_entry.folder_name,
                        },
                        outputs_summary={
                            "loaded_docs": len(bundle.source_documents),
                            "unsupported_or_blocked": len(bundle.unsupported_files),
                            "quarantined_eval_files": len(bundle.evaluation_only_files),
                            "leakage_status": leakage["validation_status"],
                            "excluded_db_ids": leakage["excluded_db_patent_ids"],
                        },
                    )
                    session.sync_recorder(recorder)
                    st.success(
                        f"Loaded {len(bundle.source_documents)} manually uploaded document(s) for `{selected_code}` "
                        f"with anti-leakage status `{leakage['validation_status']}`."
                    )
                    st.rerun()

    _render_bundle_preview(session)
