"use client";
// New-run upload screen: separate, initially empty sections per document role. Nothing is pre-filled; each file can be
// previewed and removed individually. Saved runs / synthetic demo cases stay reachable separately (header selector).
import React, { useEffect, useState } from "react";
import { API_BASE, apiGet, apiUpload } from "../lib/api";
import { DocumentPreview } from "./StageViews";
import { Badge, ErrorBox } from "./ui";

type Section = { key: string; role: string; label: string; accept: string; required?: boolean; multiple?: boolean; hint: string };
const SECTIONS: Section[] = [
  { key: "bbf", role: "invention_disclosure_form", label: "BBF (invention disclosure form)", accept: ".pdf,.docx,.txt,.md", required: true, hint: "Main source text of the invention." },
  { key: "research", role: "research_report", label: "Research report", accept: ".pdf,.docx,.txt,.md", multiple: true, hint: "Prior-art search report (optional)." },
  { key: "drawings", role: "technical_drawings", label: "Technical drawings and images", accept: ".pdf,.png,.jpg,.jpeg", multiple: true, hint: "PDF, PNG or JPG; figures are extracted locally (PyMuPDF, OCR)." },
  { key: "qa", role: "inventor_qa", label: "Invention Q&A (optional)", accept: ".pdf,.docx,.txt,.md", multiple: true, hint: "Inventor answers; appended as current-invention text." },
];

export function UploadPanel({ onStart, busy, health }: { onStart: (req: any) => void; busy: boolean; health: any }) {
  const [files, setFiles] = useState<Record<string, any[]>>({});   // section key -> uploaded document metadata (this screen only)
  const [cls, setCls] = useState("corporate_confidential");
  const [familyId, setFamilyId] = useState("");
  const [elementPolicy, setElementPolicy] = useState("interrupt");
  const [selectionPolicy, setSelectionPolicy] = useState("interrupt");
  const [preview, setPreview] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [upBusy, setUpBusy] = useState<string | null>(null);
  const [cases, setCases] = useState<any[]>([]);
  const [caseId, setCaseId] = useState("");
  const [ocr, setOcr] = useState<any>(null);
  useEffect(() => {
    apiGet("/api/synthetic-cases").then(setCases).catch(() => {});
    apiGet("/api/document-roles").then((r) => setOcr(r?.ocr)).catch(() => {});
  }, []);

  const upload = async (sec: Section, list: FileList | null) => {
    if (!list?.length) return;
    setUpBusy(sec.key); setErr(null);
    try {
      const added: any[] = [];
      for (const f of Array.from(sec.multiple ? list : [list[0]])) {
        const form = new FormData();
        form.append("file", f); form.append("role", sec.role); form.append("data_classification", cls); form.append("title", "");
        added.push(await apiUpload("/api/documents", form));
      }
      setFiles((cur) => ({ ...cur, [sec.key]: sec.multiple ? [...(cur[sec.key] ?? []), ...added] : added }));
    } catch (e: any) { setErr(e.message); }
    setUpBusy(null);
  };
  const remove = async (sec: Section, docId: string) => {
    setErr(null);
    try {
      const res = await fetch(`${API_BASE}/api/documents/${docId}`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) throw new Error(`remove failed (${res.status})`);
      setFiles((cur) => ({ ...cur, [sec.key]: (cur[sec.key] ?? []).filter((d) => d.document_id !== docId) }));
      if (preview?.document_id === docId) setPreview(null);
    } catch (e: any) { setErr(e.message); }
  };

  const all = SECTIONS.flatMap((s) => files[s.key] ?? []);
  const hasBbf = (files.bbf ?? []).length > 0;
  const confidential = all.filter((d) => !d.external_calls_allowed);
  const canStart = hasBbf && !confidential.length && !!health?.external_calls_enabled && !busy;

  return (
    <div>
      <h2>New run · document upload</h2>
      <div className="card">
        <div className="row">
          <label>Data classification of the files you upload next:</label>
          <select value={cls} onChange={(e) => setCls(e.target.value)}>
            <option value="corporate_confidential">confidential (local only, never sent to external models)</option>
            <option value="synthetic">synthetic</option>
            <option value="public_authorized">public_authorized</option>
          </select>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <label>Patent/invention ID for leakage exclusion:</label>
          <input type="text" placeholder="e.g. P9102" value={familyId} onChange={(e) => setFamilyId(e.target.value)} />
          <span className="muted">Historical definitions of this patent family are excluded from retrieval. Leave empty if none.</span>
        </div>
        <p className="muted">Extraction runs locally (PyMuPDF, python-docx, OCR: {ocr?.engine ?? "–"}). Final patent documents are never accepted as inputs.</p>
      </div>

      {SECTIONS.map((sec) => (
        <div className="card" key={sec.key} style={{ marginTop: 10 }}>
          <div className="row">
            <b>{sec.label}</b> {sec.required ? <Badge kind="accent">required</Badge> : <Badge>optional</Badge>}
            <span className="muted">{sec.hint}</span>
          </div>
          <div className="row" style={{ marginTop: 6 }}>
            <input type="file" accept={sec.accept} multiple={!!sec.multiple} disabled={upBusy !== null}
              onChange={(e) => { upload(sec, e.target.files); e.currentTarget.value = ""; }} />
            {upBusy === sec.key && <span className="muted">extracting…</span>}
          </div>
          {(files[sec.key] ?? []).length === 0 ? <p className="muted">No file uploaded.</p> : (
            <table><tbody>
              {(files[sec.key] ?? []).map((d) => (
                <tr key={d.document_id}>
                  <td><code>{d.filename}</code></td>
                  <td><Badge kind={d.external_calls_allowed ? "ok" : "warn"}>{d.data_classification}</Badge></td>
                  <td className="muted">{d.counts?.blocks ?? 0} blocks · {d.counts?.tables ?? 0} tables · {d.counts?.images ?? 0} images</td>
                  <td>
                    <button onClick={() => apiGet(`/api/documents/${d.document_id}`).then(setPreview).catch((e) => setErr(e.message))}>preview</button>{" "}
                    <button onClick={() => remove(sec, d.document_id)}>remove</button>
                  </td>
                </tr>
              ))}
            </tbody></table>
          )}
        </div>
      ))}
      <ErrorBox error={err} />
      {preview && <DocumentPreview doc={preview} onClose={() => setPreview(null)} />}

      <h2>Start the drafting run</h2>
      <div className="card">
        <div className="row">
          <label>Element approval:</label>
          <select value={elementPolicy} onChange={(e) => setElementPolicy(e.target.value)}>
            <option value="interrupt">manual checkpoint (reviewer decides)</option>
            <option value="auto">automatic policy (labelled not human-reviewed)</option>
          </select>
          <label>Definition selection:</label>
          <select value={selectionPolicy} onChange={(e) => setSelectionPolicy(e.target.value)}>
            <option value="interrupt">manual checkpoint (AI pre-fill available)</option>
            <option value="ai_recommendation">AI recommendation (labelled not expert-reviewed)</option>
          </select>
        </div>
        {!hasBbf && <div className="banner warn">Upload a BBF to start a run.</div>}
        {confidential.length > 0 && <div className="banner warn">{confidential.length} file(s) are confidential: they can be previewed locally, but the server refuses to start a run that would send them to an external model.</div>}
        {!health?.external_calls_enabled && <div className="banner warn">External model calls are disabled on this server: open a saved run from the header instead.</div>}
        <button className="primary" disabled={!canStart}
          onClick={() => onStart({ source_type: "documents", document_ids: all.map((d) => d.document_id), exclude_family: familyId.trim() || null,
                                   element_policy: elementPolicy, selection_policy: selectionPolicy })}>
          Start live run (model: {health?.default_model ?? "–"})
        </button>
      </div>

      <details className="coll" style={{ marginTop: 14 }}>
        <summary>Saved runs and synthetic demo cases</summary>
        <div className="coll-body">
          <p className="muted">Saved experiments and live sessions open from the run selector in the header (read-only replay, no model calls).</p>
          <div className="row">
            <select value={caseId} onChange={(e) => setCaseId(e.target.value)}>
              <option value="">— synthetic benchmark case —</option>
              {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.case_id} — {c.title}</option>)}
            </select>
            <button disabled={!caseId || busy || !health?.external_calls_enabled}
              onClick={() => onStart({ source_type: "synthetic", case_id: caseId, element_policy: elementPolicy, selection_policy: selectionPolicy })}>
              Start synthetic demo run
            </button>
          </div>
        </div>
      </details>
    </div>
  );
}
