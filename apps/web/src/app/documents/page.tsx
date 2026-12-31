"use client";
import React, { useEffect, useState } from "react";
import { apiGet, apiUpload } from "@/lib/api";
import { Badge, ErrorBox, Table } from "@/components/ui";

export default function DocumentsPage() {
  const [docs, setDocs] = useState<any[]>([]);
  const [cases, setCases] = useState<any[]>([]);
  const [preview, setPreview] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [role, setRole] = useState("invention_disclosure_form");
  const [cls, setCls] = useState("corporate_confidential");
  const [title, setTitle] = useState("");
  const load = () => apiGet("/api/documents").then(setDocs).catch((e) => setErr(e.message));
  useEffect(() => { load(); apiGet("/api/synthetic-cases").then(setCases).catch(() => {}); }, []);
  const upload = async () => {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file); fd.append("role", role); fd.append("data_classification", cls); fd.append("title", title);
    try { const m = await apiUpload("/api/documents", fd); setErr(null); await load(); setPreview(await apiGet(`/api/documents/${m.document_id}`)); }
    catch (e: any) { setErr(e.message); }
  };
  return (
    <div>
      <h1>Documents</h1>
      <p className="muted">Upload an invention disclosure form or research report (.txt/.md). Final patent documents are never accepted as generation inputs.
        Files stay local under data/uploads/.</p>
      <ErrorBox error={err} />
      <div className="grid2">
        <div className="panel">
          <h2 style={{ marginTop: 0 }}>Upload</h2>
          <div className="row"><input type="file" accept=".txt,.md" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></div>
          <div className="row" style={{ marginTop: 8 }}>
            <label>Role</label>
            <select value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="invention_disclosure_form">invention disclosure form</option><option value="research_report">research report</option>
            </select>
            <label>Data classification</label>
            <select value={cls} onChange={(e) => setCls(e.target.value)}>
              <option value="corporate_confidential">corporate confidential (local only)</option>
              <option value="synthetic">synthetic</option>
              <option value="public_authorized">public / explicitly authorized</option>
            </select>
          </div>
          <div className="row" style={{ marginTop: 8 }}><label>Title</label><input type="text" value={title} onChange={(e) => setTitle(e.target.value)} style={{ flex: 1 }} /></div>
          {cls === "corporate_confidential" && <div className="banner warn" style={{ marginTop: 8 }}>Corporate documents can be previewed and explored locally, but the model adapter refuses to send them to any external model.</div>}
          <button className="primary" style={{ marginTop: 8 }} disabled={!file} onClick={upload}>Upload</button>
          <h3>Uploaded</h3>
          <Table rows={docs} cols={["filename", "role", "data_classification", "chars", "external_calls_allowed"]}
            render={{ filename: (d) => <a href="#" onClick={async (e) => { e.preventDefault(); setPreview(await apiGet(`/api/documents/${d.document_id}`)); }}>{d.filename}</a> }} />
          <h3>Synthetic cases (built in)</h3>
          <Table rows={cases} cols={["case_id", "role", "title"]}
            render={{ case_id: (c) => <a href="#" onClick={(e) => { e.preventDefault(); setPreview({ ...c, filename: c.case_id, data_classification: "synthetic", synthetic: true }); }}>{c.case_id}</a> }} />
        </div>
        <div className="panel">
          <h2 style={{ marginTop: 0 }}>Preview</h2>
          {!preview ? <p className="muted">Select a document.</p> : (
            <div>
              <p><b>{preview.filename}</b> <Badge>{preview.role}</Badge> <Badge kind={preview.data_classification === "corporate_confidential" ? "warn" : "ok"}>{preview.data_classification}</Badge></p>
              {preview.sections && <p>Sections: {preview.sections.map((s: any, i: number) => <Badge key={i}>{s.heading || "(header)"} · {s.chars}</Badge>)}</p>}
              {preview.prior_art_text && <><h3>Prior-art text (excluded from the invention)</h3><pre>{preview.prior_art_text}</pre></>}
              <h3>Full text</h3><div className="doc">{preview.text}</div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
