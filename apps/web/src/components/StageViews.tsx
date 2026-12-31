"use client";
// Center column: the actual inputs and outputs of each stage, from the loaded run (live session or saved replay).
// Missing artifacts are shown as "not run" / "not in saved run"; nothing is filled in.
import React, { useEffect, useState } from "react";
import { API_BASE, apiGet, apiUpload, enc } from "@/lib/api";
import { Badge, ErrorBox, fmt, Highlight, Kpi, Status, Table, WordDiff } from "./ui";
import { DefinitionSelectionForm, ElementApprovalForm, GroundingResolutionForm } from "./ReviewForms";

const SPEC_TITLES: Record<string, string> = {
  teknik_alan: "Teknik Alan", teknigin_bilinen_durumu: "Tekniğin Bilinen Durumu", bulusun_amaci: "Buluşun Amacı", kisa_aciklama: "Kısa Açıklama",
  sekillerin_aciklamasi: "Şekillerin Açıklaması", referans_numaralari: "Referans Numaraları", detayli_aciklama: "Detaylı Açıklama",
  sanayiye_uygulanabilirlik: "Sanayiye Uygulanabilirlik",
};

const norm = (t?: string) => (t ?? "").replace(/\s+/g, " ");

export function NotRun({ label }: { label?: string }) {
  return <div className="notrun">{label ?? "Not run in this run."}</div>;
}

// ------------------------------------------------------------------ 1 upload / start
export function UploadStage({ view, onStart, busy, health }: { view: any; onStart: (req: any) => void; busy: boolean; health: any }) {
  const [roles, setRoles] = useState<any>(null);
  const [docs, setDocs] = useState<any[]>([]);
  const [cases, setCases] = useState<any[]>([]);
  const [sel, setSel] = useState<Record<string, boolean>>({});
  const [file, setFile] = useState<File | null>(null);
  const [role, setRole] = useState("invention_disclosure_form");
  const [cls, setCls] = useState("corporate_confidential");
  const [title, setTitle] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [up, setUp] = useState(false);
  const [preview, setPreview] = useState<any>(null);
  const [source, setSource] = useState<"synthetic" | "documents">("synthetic");
  const [caseId, setCaseId] = useState("synthetic:P9102");
  const [elementPolicy, setElementPolicy] = useState("interrupt");
  const [selectionPolicy, setSelectionPolicy] = useState("interrupt");
  const reload = () => apiGet("/api/documents").then(setDocs).catch((e) => setErr(String(e.message)));
  useEffect(() => {
    apiGet("/api/document-roles").then(setRoles).catch(() => {});
    apiGet("/api/synthetic-cases").then(setCases).catch(() => {});
    reload();
  }, []);
  if (view) {
    const src = view.source ?? {};
    return (
      <div>
        <h2>Inputs of this run</h2>
        <div className="kv"><span>Source</span><b>{src.type ?? (view.mode === "saved_replay" ? "synthetic case (saved run)" : "–")}</b></div>
        <div className="kv"><span>Case</span><code>{view.case_id}</code> <Badge>{view.data_classification ?? view.state?.data_classification}</Badge></div>
        {(src.document_ids ?? []).map((d: string) => <div key={d} className="kv"><span>Document</span><code>{d}</code></div>)}
        <div className="kv"><span>Primary input role</span>{view.state?.input_document?.role ?? "–"}</div>
        <p className="muted">Final patents are never accepted as generation inputs. Start a new run from the header (“New run”).</p>
      </div>
    );
  }
  const upload = async () => {
    if (!file) return;
    setUp(true); setErr(null);
    const f = new FormData();
    f.append("file", file); f.append("role", role); f.append("data_classification", cls); f.append("title", title);
    try { const m = await apiUpload("/api/documents", f); setSel({ ...sel, [m.document_id]: true }); setSource("documents"); await reload(); }
    catch (e: any) { setErr(e.message); }
    setUp(false);
  };
  const chosen = docs.filter((d) => sel[d.document_id]);
  const corporate = chosen.some((d) => !d.external_calls_allowed);
  return (
    <div>
      <h2>Document upload</h2>
      <div className="card">
        <div className="row">
          <input type="file" accept=".pdf,.docx,.txt,.md,.png,.jpg,.jpeg" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <select value={role} onChange={(e) => setRole(e.target.value)}>
            {Object.entries(roles?.roles ?? {}).map(([k, v]: any) => <option key={k} value={k}>{v}</option>)}
          </select>
          <select value={cls} onChange={(e) => setCls(e.target.value)}>
            <option value="corporate_confidential">corporate_confidential (local only)</option>
            <option value="synthetic">synthetic</option>
            <option value="public_authorized">public_authorized</option>
          </select>
          <input type="text" placeholder="title (optional)" value={title} onChange={(e) => setTitle(e.target.value)} />
          <button className="primary" disabled={!file || up} onClick={upload}>{up ? "Extracting…" : "Upload & extract"}</button>
        </div>
        <p className="muted">PDF, DOCX, TXT, MD, PNG, JPG. Extraction runs locally (PyMuPDF, python-docx, OCR: {roles?.ocr?.engine ?? "–"}). Corporate documents can be previewed but are never sent to external models.</p>
        <ErrorBox error={err} />
      </div>
      <h3>Uploaded documents</h3>
      <Table rows={docs} cols={["use", "filename", "role", "classification", "blocks", "tables", "images", "chars", "preview"]} render={{
        use: (d) => <input type="checkbox" checked={!!sel[d.document_id]} onChange={(e) => setSel({ ...sel, [d.document_id]: e.target.checked })} />,
        role: (d) => d.role_label ?? d.role, classification: (d) => <Badge kind={d.external_calls_allowed ? "ok" : "warn"}>{d.data_classification}</Badge>,
        blocks: (d) => d.counts?.blocks, tables: (d) => d.counts?.tables, images: (d) => d.counts?.images,
        preview: (d) => <button onClick={() => apiGet(`/api/documents/${d.document_id}`).then(setPreview)}>preview</button>,
      }} />
      {preview && <DocumentPreview doc={preview} onClose={() => setPreview(null)} />}
      <h2>Start a live run</h2>
      <div className="card">
        <div className="row">
          <label><input type="radio" checked={source === "synthetic"} onChange={() => setSource("synthetic")} /> synthetic case</label>
          <select value={caseId} onChange={(e) => setCaseId(e.target.value)} disabled={source !== "synthetic"}>
            {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.case_id} — {c.title}</option>)}
          </select>
          <label><input type="radio" checked={source === "documents"} onChange={() => setSource("documents")} /> selected uploaded documents ({chosen.length})</label>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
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
        {source === "documents" && corporate && <div className="banner warn">A selected document is corporate_confidential: the model adapter refuses to send it externally, so a live run will stop at the first model call.</div>}
        {!health?.external_calls_enabled && <div className="banner warn">External model calls are disabled on this server: open a saved replay instead.</div>}
        <button className="primary" disabled={busy || !health?.external_calls_enabled || (source === "documents" && !chosen.length)}
          onClick={() => onStart(source === "synthetic" ? { source_type: "synthetic", case_id: caseId, element_policy: elementPolicy, selection_policy: selectionPolicy }
            : { source_type: "documents", document_ids: chosen.map((d) => d.document_id), element_policy: elementPolicy, selection_policy: selectionPolicy })}>
          Start live run (free model: {health?.default_model})
        </button>
      </div>
    </div>
  );
}

export function DocumentPreview({ doc, onClose }: { doc: any; onClose?: () => void }) {
  const ex = doc.extraction ?? {};
  return (
    <div className="card" style={{ margin: "10px 0" }}>
      <div className="row"><b>{doc.filename}</b> <Badge>{doc.role_label ?? doc.role}</Badge> <Badge kind={doc.external_calls_allowed ? "ok" : "warn"}>{doc.data_classification}</Badge>
        <span className="muted">{doc.extraction_seconds} s extraction</span>{onClose && <button className="link" onClick={onClose}>close</button>}</div>
      <div className="grid4">
        <Kpi v={doc.counts?.blocks ?? 0} l="text blocks" /><Kpi v={doc.counts?.tables ?? 0} l="tables" /><Kpi v={doc.counts?.images ?? 0} l="images / figures" />
        <Kpi v={doc.counts?.pages ?? 0} l={`pages (${doc.counts?.scanned_pages ?? 0} scanned)`} />
      </div>
      {(ex.images ?? []).length > 0 && <h4>Figures</h4>}
      <div className="figs">
        {(ex.images ?? []).map((im: any) => (
          <div className="fig" key={im.image_id}>
            <img src={`${API_BASE}/api/documents/${doc.document_id}/image?path=${enc(im.path)}`} alt={im.figure_id} />
            <div><b>{im.figure_id}</b> {im.page && <Badge>page {im.page}</Badge>} <Badge>{im.caption_link}</Badge></div>
            <div className="muted">{im.caption ?? "no caption"}</div>
            {im.ocr && <div className="muted">OCR ({im.ocr.status}): {(im.ocr.lines ?? []).map((l: any) => l.text).join(" · ") || "–"}</div>}
          </div>
        ))}
      </div>
      {(ex.tables ?? []).length > 0 && <><h4>Tables</h4>{ex.tables.map((t: any, i: number) => <pre key={i}>{t.text}</pre>)}</>}
      <h4>Text blocks (reading order)</h4>
      <table className="mini"><thead><tr><th>#</th><th>kind</th><th>page</th><th>text</th></tr></thead>
        <tbody>{(ex.blocks ?? []).slice(0, 80).map((b: any) => (
          <tr key={b.order} className={b.administrative ? "admin" : ""}><td>{b.order}</td><td>{b.kind}</td><td>{b.page ?? "–"}</td><td>{b.administrative ? "[administrative – excluded]" : b.text}</td></tr>
        ))}</tbody></table>
      {(ex.warnings ?? []).length > 0 && <div className="muted">Warnings: {ex.warnings.join(", ")}</div>}
    </div>
  );
}

// ------------------------------------------------------------------ 2 processing / 3 analysis
export function ProcessingStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  const [docs, setDocs] = useState<any[]>([]);
  const ids: string[] = view?.source?.document_ids ?? [];
  useEffect(() => { Promise.all(ids.map((d) => apiGet(`/api/documents/${d}`))).then(setDocs).catch(() => {}); }, [ids.join(",")]);
  if (!st.input_document) return <NotRun />;
  return (
    <div>
      <h2>Document processing</h2>
      {docs.map((d) => <DocumentPreview key={d.document_id} doc={d} />)}
      <div className="kv"><span>Primary input</span>{st.input_document.role} · {st.input_document.document_id} {st.input_document.truncated && <Badge kind="warn">truncated to limit</Badge>}</div>
      {st.input_document.rejected_roles?.length > 0 && <div className="kv"><span>Not used as primary text</span>{st.input_document.rejected_roles.join(", ")}</div>}
      <h3>Text passed to the workflow</h3>
      <div className="doc">{st.input_document.text}</div>
    </div>
  );
}

export function AnalysisStage({ view }: { view: any }) {
  const a = view?.state?.analysis;
  if (!a) return <NotRun />;
  return (
    <div>
      <h2>Invention analysis <Badge>deterministic</Badge></h2>
      <div className="kv"><span>Sections</span>{(a.sections ?? []).map((s: string) => <Badge key={s}>{s}</Badge>)}</div>
      <div className="grid2">
        <div><h3>Prior art (excluded from claims)</h3><div className="doc small">{a.prior_art_text || "–"}</div></div>
        <div><h3>Current invention</h3><div className="doc small">{a.invention_text || "–"}</div></div>
      </div>
      <h3>Advantages</h3><div className="doc small">{a.advantages_text || "–"}</div>
    </div>
  );
}

// ------------------------------------------------------------------ 4 extraction (+ visual evidence)
function FigureOverlay({ fig, detections }: { fig: any; detections: any[] }) {
  const src = fig.document_id ? `${API_BASE}/api/documents/${fig.document_id}/image?path=${enc(fig.path)}` : null;
  if (!src) return null;
  const hl = detections.filter((d) => d.highlight && d.validated_bbox && d.figure_id === fig.figure_id);
  return (
    <div className="overlay">
      <img src={src} alt={fig.figure_id} />
      <svg viewBox={`0 0 ${fig.width} ${fig.height}`} preserveAspectRatio="none">
        {hl.map((d, i) => { const [x0, y0, x1, y1] = d.validated_bbox; return (
          <g key={i}><rect x={x0 - 4} y={y0 - 4} width={x1 - x0 + 8} height={y1 - y0 + 8} className="hlbox" />
            <text x={x1 + 8} y={y0 + 14} className="hltext">{d.label}{d.component ? ` ${d.component}` : ""}</text></g>); })}
      </svg>
    </div>
  );
}

export function ExtractionStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  const ex = st.extraction;
  if (!ex) return <NotRun />;
  const vis = st.visual;
  return (
    <div>
      <h2>Element extraction</h2>
      <p className="muted">{ex.summary}</p>
      <Table rows={ex.elements ?? []} cols={["id", "kind", "name", "ref", "evidence", "visual"]} render={{
        evidence: (e) => <span>«{e.evidence}» {e.evidence && !norm(st.input_document?.text).includes(norm(e.evidence)) && <Badge kind="warn">not verbatim</Badge>}</span>,
        visual: (e) => (vis?.by_element?.[e.id] ?? []).map((d: any, i: number) => <Badge key={i} kind={d.status === "ocr_confirmed" ? "ok" : "warn"}>{d.figure_id} · {d.label} · {d.status}</Badge>),
      }} />
      <div className="grid2">
        <div><h3>Technical features</h3><Table rows={ex.technical_features ?? []} cols={["id", "text", "elements"]} /></div>
        <div><h3>Relationships</h3><Table rows={ex.relationships ?? []} cols={["source", "relation", "target"]} /></div>
      </div>
      <div className="kv"><span>Excluded prior art</span>{(ex.excluded_prior_art ?? []).map((p: string) => <Badge key={p} kind="bad">{p}</Badge>)}</div>
      {st.extraction_issues?.length > 0 && <div className="kv"><span>Structural issues</span>{st.extraction_issues.join("; ")}</div>}
      <h3>Visual evidence from drawings</h3>
      {!vis ? <NotRun label="Not in this run (visual evidence step added in graph e2e.v3)." /> : vis.status === "not_run" ? <NotRun label={`Not run: ${vis.reason}`} /> : (
        <div>
          <div className="row"><Badge>{vis.status}</Badge> <code>{vis.model_id}</code> <span className="muted">{vis.figures} figure(s); regions are highlighted only when local OCR confirms the model's box.</span></div>
          {(vis.errors ?? []).map((e: any, i: number) => <div key={i} className="banner bad">{e.figure_id}: {e.error}</div>)}
          <div className="figs">{(vis.figure_list ?? []).map((f: any) => <div className="fig wide" key={f.figure_id + f.document_id}><FigureOverlay fig={f} detections={vis.detections ?? []} /><b>{f.figure_id}</b> <span className="muted">{f.caption}</span></div>)}</div>
          <Table rows={vis.detections ?? []} cols={["figure_id", "page", "label", "component", "status", "model_bbox", "validated_bbox"]} />
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ 5 retrieval
function RetrievalExplorer({ caseId, defaultQuery }: { caseId?: string; defaultQuery?: string }) {
  const [mode, setMode] = useState<"synthetic" | "real">("synthetic");
  const [q, setQ] = useState(defaultQuery ?? "");
  const [res, setRes] = useState<any>(null);
  const [status, setStatus] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try {
      if (mode === "real") { setStatus(await apiGet("/api/retrieval/real/status")); setRes(await apiGet(`/api/retrieval/real/search?q=${enc(q)}&element_name=${enc(q.split(" ").slice(0, 2).join(" "))}&k=5`)); }
      else setRes(await apiGet(`/api/retrieval/search?q=${enc(q)}&element_name=${enc(q.split(" ").slice(0, 2).join(" "))}&k=5${caseId?.startsWith("synthetic:") ? `&case_id=${enc(caseId)}` : ""}`));
    } catch (e: any) { setRes({ error: e.message }); }
    setBusy(false);
  };
  return (
    <div className="card">
      <div className="row">
        <b>Retrieval explorer</b>
        <label><input type="radio" checked={mode === "synthetic"} onChange={() => setMode("synthetic")} /> synthetic KB (30)</label>
        <label><input type="radio" checked={mode === "real"} onChange={() => setMode("real")} /> real historical KB (9,034 · local only)</label>
        <input type="text" value={q} onChange={(e) => setQ(e.target.value)} style={{ minWidth: 260 }} />
        <button disabled={busy || !q} onClick={run}>{busy ? "…" : "Compare methods"}</button>
      </div>
      {mode === "real" && <p className="muted">Real-corpus mode is for authorized historical retrieval experiments on this machine; its content is never sent to external models. The six frozen benchmark families, their exact duplicates and confirmed near-duplicates are excluded.</p>}
      {status && mode === "real" && <div className="muted">Corpus {status.corpus_size} · allowed {status.audit?.allowed} · excluded {status.audit?.excluded_held_out_families} benchmark-family + {status.audit?.excluded_exact_duplicates} duplicate definitions · dense: {status.dense_available ? "yes" : "unavailable"} — {status.dense_note}</div>}
      {res?.error && <ErrorBox error={res.error} />}
      {res?.methods && <div className="grid2">{Object.entries(res.methods).map(([m, r]: any) => (
        <div key={m}><h4>{r.label} <span className="muted">{r.seconds ? `${r.seconds}s` : ""}</span></h4>
          {r.error ? <p className="muted">{r.error}</p> : <Table rows={r.results} cols={["rank", "element_name", "score", "text", "synthetic_relevance"]} />}</div>
      ))}</div>}
      {res?.relevance_note && <p className="muted">{res.relevance_note}</p>}
    </div>
  );
}

export function RetrievalStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  const r = st.retrieval;
  const els: any[] = st.extraction?.elements ?? [];
  return (
    <div>
      <h2>Contextual retrieval</h2>
      {!r ? <NotRun /> : (
        <>
          <div className="row"><Badge kind="accent">{r.method}</Badge> <span className="muted">k={r.k} · own family excluded: {r.family_excluded ?? "–"} · held-out families: {(st.leakage_policy?.held_out_families ?? []).length}</span></div>
          <p className="muted">Historical definitions are used for terminology and general knowledge only, never copied into the invention.</p>
          {els.map((e) => (
            <div key={e.id}>
              <h4>{e.id} {e.name}</h4>
              <Table rows={r.by_element?.[e.id] ?? []} cols={["rank", "definition_id", "element_name", "score", "text", "specificity_markers"]} />
            </div>
          ))}
        </>
      )}
      <RetrievalExplorer caseId={view?.case_id} defaultQuery={els[0] ? `${els[0].name} ${els[0].evidence ?? ""}` : "ivme sensörü titreşimi ölçen"} />
    </div>
  );
}

// ------------------------------------------------------------------ 6 approval
export function ApprovalStage({ view, onResume, busy }: { view: any; onResume: (d: any) => void; busy: boolean }) {
  const st = view?.state ?? {};
  const naming = st.naming;
  const pending = view?.pending?.stage === "element_approval" ? view.pending : null;
  if (!naming && !pending) return <NotRun />;
  return (
    <div>
      <h2>Element names and approval</h2>
      {naming && Object.entries(naming.names ?? {}).map(([id, n]: any) => (
        <div className="card" key={id} style={{ marginBottom: 8 }}>
          <b>{id}</b> original: <b>{n.original_name}</b> {n.ref && <Badge>ref {n.ref}</Badge>} <span className="muted">«{n.evidence}»</span>
          <table className="mini"><tbody>{(n.alternatives ?? []).map((a: any) => (
            <tr key={a.name}><td><b>{a.name}</b></td><td><Badge kind={a.basis === "historical" ? "accent" : undefined}>{a.basis}</Badge></td>
              <td>{a.sources?.join(", ")}</td>
              <td>{a.equivalence ? <>{a.equivalence.current_action} ≈ {a.equivalence.historical_action} <Badge>{a.equivalence.relation}</Badge> <span className="muted">{a.equivalence_check}</span></> : <span className="muted">{a.reason}</span>}</td></tr>
          ))}</tbody></table>
          {(n.rejected ?? []).length > 0 && <div className="muted">Rejected: {n.rejected.map((r: any) => <Badge key={r.name} kind="bad">{r.name}: {r.rejection}</Badge>)}</div>}
        </div>
      ))}
      {naming?.additional_suggestions?.length > 0 && (
        <div className="card"><b>Additional element suggestions</b> <Badge kind="warn">require evidence · never auto-approved</Badge>
          <ul>{naming.additional_suggestions.map((s: any, i: number) => <li key={i}>{s.name} <span className="muted">— {s.reason} {s.evidence ? `«${s.evidence}»` : "(no evidence)"}</span></li>)}</ul></div>
      )}
      {pending && <ElementApprovalForm pending={pending} onSubmit={onResume} busy={busy} />}
      {st.element_review && (
        <>
          <h3>Approval record</h3>
          <div className="kv"><span>Reviewer</span><Badge kind={st.element_review.reviewer?.includes("not_human") ? "warn" : "ok"}>{st.element_review.reviewer}</Badge> <span className="muted">policy {st.element_review.policy}</span></div>
          <Table rows={st.approved_elements ?? []} cols={["id", "original_name", "term", "name_source", "ref"]} />
          <div className="kv"><span>Rejected</span>{(st.element_review.rejected ?? []).join(", ") || "–"}</div>
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ 7 knowledge
export function KnowledgeStage({ view }: { view: any }) {
  const r = view?.state?.research;
  if (!r) return <NotRun label={view?.state?.final ? "Not in this run (knowledge research step added in graph e2e.v3)." : undefined} />;
  return (
    <div>
      <h2>General & case-specific knowledge</h2>
      {Object.entries(r.elements ?? {}).map(([id, e]: any) => (
        <div className="card" key={id} style={{ marginBottom: 8 }}>
          <b>{id} {e.term}</b>
          <h4>General principles</h4>
          <Table rows={e.general_principles} cols={["principle", "sources", "applicability", "applicability_evidence", "reason"]} render={{
            applicability: (p) => <Badge kind={p.applicability === "applies_verified" ? "ok" : p.applicability === "unverified" ? "warn" : undefined}>{p.applicability}</Badge> }} />
          <h4>Historical invention-specific details <Badge kind="bad">excluded</Badge></h4>
          <Table rows={e.historical_specific} cols={["detail", "source"]} />
          <h4>Case facts</h4>
          <Table rows={e.case_facts} cols={["fact", "evidence", "verbatim"]} />
        </div>
      ))}
      {view.state.research_issues?.length > 0 && <div className="muted">Issues: {view.state.research_issues.join("; ")}</div>}
    </div>
  );
}

// ------------------------------------------------------------------ 8 definitions
function SemBadge({ v }: { v: any }) {
  if (!v) return <Badge kind="replay">no semantic check</Badge>;
  return v.passed ? <Badge kind="ok">grounded (semantic)</Badge> : <Badge kind="bad">blocked: {(v.blocking ?? []).join("; ")}</Badge>;
}

export function DefinitionsStage({ view, onResume, busy }: { view: any; onResume: (d: any) => void; busy: boolean }) {
  const st = view?.state ?? {};
  const p = view?.pending;
  const gate = st.definition_grounding;
  const selected = Object.fromEntries((st.selected_definitions ?? []).map((s: any) => [s.id, s]));
  const gateRow = (id: string) => (gate?.before ?? []).find((r: any) => r.element_id === id);
  if (!st.definitions && !p) return <NotRun />;
  return (
    <div>
      <h2>Definitions: three alternatives, selection, grounding gate</h2>
      {(st.definitions?.definitions ?? []).map((d: any) => {
        const row = gateRow(d.element_id);
        return (
          <div className="card" key={d.element_id} style={{ marginBottom: 8 }}>
            <b>{d.element_id}</b> <span className="muted">AI recommends {d.recommended}: {d.reason}</span>
            {(d.alternatives ?? []).map((a: any) => (
              <div key={a.id} className={`alt ${selected[d.element_id]?.definition_id === a.id ? "sel" : ""}`}>
                <b>{a.id}</b> <Badge>{a.style}</Badge> {selected[d.element_id]?.definition_id === a.id && <Badge kind="accent">selected</Badge>} {a.text}
                <div>{row && <SemBadge v={row.semantic_alternatives?.[a.id]} />} {row?.alternatives?.[a.id]?.historical_only?.length > 0 && <Badge kind="warn">lexical warning: {row.alternatives[a.id].historical_only.join(", ")}</Badge>}</div>
              </div>
            ))}
          </div>
        );
      })}
      {p?.stage === "definition_selection" && <DefinitionSelectionForm pending={p} onSubmit={onResume} busy={busy} />}
      {p?.stage === "definition_grounding" && <GroundingResolutionForm pending={p} onSubmit={onResume} busy={busy} />}
      {st.definition_selection && <div className="kv"><span>Selection</span><Badge kind={st.definition_selection.reviewer?.includes("not_") ? "warn" : "ok"}>{st.definition_selection.reviewer}</Badge> {JSON.stringify(st.definition_selection.choices)}</div>}
      {gate && (
        <>
          <h3>Source-grounding gate <Badge kind={gate.passed ? "ok" : "bad"}>{gate.passed ? "passed" : "unresolved"}</Badge></h3>
          <Table rows={gate.after ?? []} cols={["element_id", "definition_id", "decision_basis", "passed", "historical_only", "ungrounded"]} />
          {Object.keys(gate.actions ?? {}).length > 0 && <div className="kv"><span>Actions</span>{JSON.stringify(gate.actions)} · {gate.reviewer}</div>}
          {gate.semantic_error && <div className="banner warn">Semantic verifier failed; lexical fallback used: {gate.semantic_error}</div>}
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ 9 claims
export function ClaimsStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  if (!st.claims) return <NotRun />;
  const g = st.claims_grounding;
  const rows = g?.rows ?? [];
  return (
    <div>
      <h2>Claims {(st.revision?.claim_issues ?? []).length > 0 ? <Badge kind="accent">revised once</Badge> : st.revision ? <Badge>not revised (only the specification was revised)</Badge> : null}</h2>
      <div className="doc">{st.claims.map((c: any) => <p key={c.no}><b>{c.no}.</b> {c.text} <span className="muted">[{c.type}{c.depends_on ? ` → ${c.depends_on}` : ""}]</span></p>)}</div>
      <h3>Automatic checks</h3>
      <Table rows={st.claims_checks ?? []} cols={["name", "passed", "details"]} render={{ passed: (c) => <Status s={c.passed ? "passed" : "failed"} /> }} />
      <h3>Source-grounding gate {g && <Badge kind={g.passed ? "ok" : "bad"}>{g.passed ? "passed" : "failed"}</Badge>} {g?.stage && <span className="muted">{g.stage}</span>}</h3>
      {!g ? <NotRun label="Gate not in this saved run." /> : rows.map((r: any) => (
        <div key={r.claim} className="card" style={{ marginBottom: 6 }}>
          <b>Claim {r.claim}</b> <Badge kind={r.passed ? "ok" : "bad"}>{r.decision_basis}: {r.passed ? "pass" : "fail"}</Badge>
          {(r.lexical_warnings?.historical_only ?? []).length > 0 && <Badge kind="warn">lexical (warning): {r.lexical_warnings.historical_only.join(", ")}</Badge>}
          {r.semantic && <table className="mini"><tbody>{r.semantic.statements.map((s: any, i: number) => (
            <tr key={i}><td>{s.statement}</td><td><Badge kind={["supported", "paraphrase_supported"].includes(s.status) ? "ok" : s.status === "unverified_support" ? "warn" : "bad"}>{s.status}</Badge></td>
              <td>{s.source_quote ? `«${s.source_quote}»` : s.historical_quote ? `historical: «${s.historical_quote}»` : ""}</td></tr>))}</tbody></table>}
        </div>
      ))}
      {g?.before_revision && <p className="muted">Before revision the gate {g.before_revision.passed ? "passed" : "failed"} (see Critic stage for the diff).</p>}
      {view?.grounding_recheck && <div className="banner replay">{view.grounding_recheck.label}: final claims {view.grounding_recheck.claims_final.every((r: any) => r.passed) ? "pass" : "fail"} the lexical gate.</div>}
    </div>
  );
}

// ------------------------------------------------------------------ 10 specification
export function SpecificationStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  const sp = st.specification;
  if (!sp) return <NotRun />;
  return (
    <div>
      <h2>Specification</h2>
      <div className="doc">
        {Object.entries(SPEC_TITLES).map(([k, t]) => (
          <div key={k}><h4>{t}</h4>
            {Array.isArray(sp[k]) ? (k === "referans_numaralari" ? <ul>{sp[k].map((r: any, i: number) => <li key={i}>{r.ref} — {r.term}</li>)}</ul> : <ul>{sp[k].map((x: any, i: number) => <li key={i}>{typeof x === "string" ? x : JSON.stringify(x)}</li>)}</ul>)
              : <p>{sp[k] ?? <span className="muted">missing</span>}</p>}
          </div>
        ))}
      </div>
      <h3>Automatic checks</h3>
      <Table rows={st.specification_checks ?? []} cols={["name", "passed", "details"]} render={{ passed: (c) => <Status s={c.passed ? "passed" : "failed"} /> }} />
    </div>
  );
}

// ------------------------------------------------------------------ 11 critic
export function CriticStage({ view }: { view: any }) {
  const st = view?.state ?? {};
  const c = st.critique;
  if (!c) return <NotRun />;
  const rev = st.revision;
  return (
    <div>
      <h2>Critic <Badge kind={c.overall === "pass" ? "ok" : "warn"}>{c.overall}</Badge></h2>
      <Table rows={c.issues ?? []} cols={["severity", "category", "target", "problem", "suggestion", "evidence"]} />
      <h3>Revision (max 1)</h3>
      {!rev ? <p className="muted">No revision ran (critic passed and grounding gate passed).</p> : (
        <>
          <div className="kv"><span>Issues sent</span>{(rev.claim_issues ?? []).length} claim · {(rev.spec_issues ?? []).length} specification</div>
          <h4>Claims before → after</h4>
          {(rev.claim_issues ?? []).length === 0 && <p className="muted">Claims were not revised; only the specification was.</p>}
          {(rev.claim_issues ?? []).length > 0 && (st.claims ?? []).map((a: any) => {
            const b = (rev.claims_before ?? []).find((x: any) => x.no === a.no);
            return <div key={a.no}><b>{a.no}.</b> <WordDiff before={b?.text ?? ""} after={a.text} /></div>;
          })}
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ 12 evaluation
const JUDGE_STAGE: Record<string, string> = {
  element_extraction: "extraction", technical_features: "extraction", retrieval_relevance: "retrieval", general_knowledge: "knowledge",
  definition_quality: "definitions", claims: "claims", specification: "specification", critic_effectiveness: "critic",
};

function JudgeTable({ rows, onGoto }: { rows: any[]; onGoto?: (stage: string) => void }) {
  return (
    <table className="mini">
      <thead><tr><th>rubric</th><th>judge</th><th>status</th><th>verdict</th><th>mean (valid)</th><th>valid criteria</th><th>errors</th><th>uncertainty</th><th>evaluated output</th><th></th></tr></thead>
      <tbody>{rows.map((r: any) => {
        const ok = r.status === "evaluated";
        const span = (r.generation_span_ids ?? [])[0] ?? r.generation_span_id;
        return (
          <tr key={r.stage}>
            <td><b>{r.stage}</b></td><td><code>{r.judge_model_id ?? "–"}</code></td>
            <td>{ok ? <Badge kind="ok">evaluated</Badge> : r.status === "not_evaluated" || !r.status ? <Badge kind="warn">Not evaluated</Badge> : <Badge kind="bad">{r.status}</Badge>}</td>
            <td>{ok ? (r.verdict ?? "not given") : "–"}</td>
            <td>{ok && r.mean_valid_score !== null && r.mean_valid_score !== undefined ? `${r.mean_valid_score} / 2` : "–"}</td>
            <td>{ok ? `${r.valid_criteria}/${r.total_criteria}` : "–"}</td>
            <td>{ok ? (r.errors ?? []).length : "–"}</td><td>{ok ? (r.uncertainty ?? "–") : "–"}</td>
            <td>{span ? <code title={span}>span {String(span).slice(0, 8)}</code> : r.evaluated_output_sha256 ? <code>sha {r.evaluated_output_sha256.slice(0, 10)}</code> : <span className="muted">unlinked</span>}</td>
            <td>{onGoto && JUDGE_STAGE[r.stage] && <button className="link" onClick={() => onGoto(JUDGE_STAGE[r.stage])}>open →</button>}</td>
          </tr>
        );
      })}</tbody>
    </table>
  );
}

export function EvaluationStage({ view, experiments, onGoto }: { view: any; experiments: any; onGoto?: (stage: string) => void }) {
  const st = view?.state ?? {};
  const f = st.final;
  const ev = view?.evaluation;
  const mc = (experiments?.model_comparisons ?? []).filter((m: any) => m.by_model?.length && !m.invalid && m.run.startsWith("compare")).slice(-1)[0];
  return (
    <div>
      <h2>Evaluation</h2>
      {!f ? <NotRun label="The draft is not finished yet." /> : (
        <>
          <div className="row"><Status s={f.status} /> <Badge kind={f.grounding_passed ? "ok" : "bad"}>grounding {f.grounding_passed ? "passed" : "failed"}</Badge>
            <Badge>checks {f.checks?.passed}/{f.checks?.total}</Badge> {f.revised && <Badge kind="accent">revised</Badge>}</div>
          {f.checks?.failed?.length > 0 && <div className="kv"><span>Failed checks</span>{f.checks.failed.join(", ")}</div>}
          <div className="grid4">
            <Kpi v={view.tokens?.calls} l="model calls" /><Kpi v={view.tokens?.cache_hits} l="cache hits" />
            <Kpi v={fmt(view.tokens?.output_tokens)} l="output tokens (new calls)" /><Kpi v={`$${view.tokens?.cost_usd ?? 0}`} l="cost" />
          </div>
        </>
      )}
      <h3>Independent judge (LLM-as-a-judge) {ev?.judge_model_id && <code>{ev.judge_model_id}</code>} <Badge kind="replay">provisional · not ground truth</Badge></h3>
      {!ev || ev.status === "not_evaluated" || !Object.keys(ev.stages ?? {}).length ? <div className="notrun">Not evaluated — run it from the inspector's JUDGEMENT tab.</div> : (
        <>
          <h4>Final claims / specification quality</h4>
          <JudgeTable rows={["claims", "specification"].map((k) => ev.stages?.[k] ?? { stage: k, status: "not_evaluated" })} onGoto={onGoto} />
          <h4>Per-agent evaluation</h4>
          <JudgeTable rows={Object.entries(ev.stages ?? {}).filter(([k]) => k !== "claims" && k !== "specification").map(([k, r]: any) => ({ stage: k, ...r }))} onGoto={onGoto} />
          <p className="muted">Mean = mean of the judge's valid criterion scores only (evidence verified verbatim, scale 0–2); invalid or missing scores are excluded, never filled in.</p>
        </>
      )}
      {ev?.note && <p className="muted">{ev.note}</p>}
      {f && <><h3>Draft document</h3><div className="doc">{f.document_text}</div></>}
      <h2>Saved experiment results <span className="muted">(read from files; nothing re-run)</span></h2>
      {mc && (<><h3>Model comparison {mc.run}</h3>
        <Table rows={mc.by_model ?? []} cols={["model_id", "runs", "status_success", "status_rate_limited", "element_f1", "terminology_exact_rate", "latency_median_s", "output_tokens_mean"]} />
        <p className="muted">{(mc.caveats ?? []).join(" ")}</p></>)}
      {experiments?.stage_judge_validation && <JudgeValidation r={experiments.stage_judge_validation} />}
      {experiments?.crosslingual && (<><h3>Cross-lingual terminology retrieval <span className="muted">{experiments.crosslingual.run}</span></h3>
        <Table rows={experiments.crosslingual.data.summary} cols={["method", "query_language", "queries", "hit_at_1", "hit_at_3", "mrr", "relevant_above_hard_negatives"]} />
        <p className="muted">{experiments.crosslingual.data.label_status}; {experiments.crosslingual.data.corpus}</p></>)}
      {experiments?.vision && (<><h3>Multimodal extraction test <span className="muted">{experiments.vision.run} · {experiments.vision.data.model_id}</span></h3>
        <Table rows={experiments.vision.data.rows.flatMap((r: any) => ["no_text_hints", "with_text_hints"].map((v) => ({ case: r.case_id, variant: v, status: r[v]?.status, ...(r[v]?.score ?? {}), error: r[v]?.errors?.slice(-1)[0]?.slice(0, 120) })))}
          cols={["case", "variant", "status", "label_precision", "label_recall", "component_exact_match", "bbox_iou_mean", "ocr_confirmed", "error"]} /></>)}
      {(experiments?.colab_retrieval ?? []).filter((c: any) => c.comparison_table).slice(0, 1).map((c: any) => (
        <div key={c.run}><h3>Imported Colab retrieval run {c.run} <span className="muted">{c.wallclock?.gpu}</span></h3><pre>{c.comparison_table}</pre><p className="muted">{c.label}</p></div>))}
    </div>
  );
}

function JudgeValidation({ r }: { r: any }) {
  return (
    <>
      <h3>Judge validation <span className="muted">{r.run}</span></h3>
      <Table rows={r.data.summary ?? []} cols={["judge", "evaluated", "failed_calls", "detection_rate", "false_alarm_rate", "verdict_repeat_agreement", "evidence_valid_rate", "detection_by_kind", "uncertainty"]} />
      <p className="muted">{r.data.label}</p>
    </>
  );
}

export { Highlight };
