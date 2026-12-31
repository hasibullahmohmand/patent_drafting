"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import React, { useEffect, useState } from "react";
import { apiGet, apiPost, enc } from "@/lib/api";
import { Badge, ErrorBox, Status, Table } from "@/components/ui";

export default function Studio() {
  const router = useRouter();
  const [health, setHealth] = useState<any>(null);
  const [runs, setRuns] = useState<any[]>([]);
  const [sessions, setSessions] = useState<any[]>([]);
  const [cases, setCases] = useState<any[]>([]);
  const [docs, setDocs] = useState<any[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [form, setForm] = useState({ source_type: "synthetic", case_id: "synthetic:P9102", document_id: "", element_policy: "interrupt", selection_policy: "interrupt" });
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Promise.all([apiGet("/api/health"), apiGet("/api/runs"), apiGet("/api/sessions"), apiGet("/api/synthetic-cases"), apiGet("/api/documents")])
      .then(([h, r, s, c, d]) => { setHealth(h); setRuns(r); setSessions(s); setCases(c); setDocs(d); })
      .catch((e) => setErr(`API not reachable at the configured address: ${e.message}`));
  }, []);

  const start = async () => {
    setBusy(true); setErr(null);
    try {
      const v = await apiPost("/api/sessions", { ...form, document_id: form.source_type === "document" ? form.document_id : null, case_id: form.source_type === "synthetic" ? form.case_id : null });
      router.push(`/sessions/${v.session_id}`);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };

  return (
    <div>
      <h1>Patent Studio</h1>
      <p className="muted">Agentic patent drafting: invention analysis → element extraction → contextual RAG → element naming → human approval → three definitions → selection → grounding gate → claims → grounding gate → specification → critic → one revision.</p>
      <ErrorBox error={err} />
      {health && (
        <div className="row" style={{ marginBottom: 12 }}>
          <Badge kind="ok">API {health.status}</Badge>
          <Badge kind={health.external_calls_enabled ? "ok" : "warn"}>live model calls {health.external_calls_enabled ? "enabled" : "disabled (replay only)"}</Badge>
          <Badge kind={health.dense_enabled ? "ok" : "warn"}>BGE-M3 semantic retrieval {health.dense_enabled ? "on" : "off"}</Badge>
          <Badge>default model {health.default_model}</Badge>
          <Badge>{health.tracing}</Badge>
        </div>
      )}
      <div className="grid2">
        <div className="panel">
          <h2 style={{ marginTop: 0 }}>Saved replays <Badge kind="replay">recorded outputs · no model calls</Badge></h2>
          {runs.filter((r) => r.mode === "saved_replay").map((r) => (
            <div key={r.run_id} className="card" style={{ marginBottom: 10 }}>
              <b>{r.run_id}</b> <span className="muted">{r.model_id} · {r.retrieval_method}</span>
              <Table rows={r.cases} cols={["case_id", "status", "final_status", "calls", "output_tokens", "wall_seconds"]}
                render={{
                  case_id: (c) => <Link href={`/replay/${r.run_id}/${enc(c.case_id)}`}>{c.case_id}</Link>,
                  status: (c) => <Status s={c.status} />, final_status: (c) => <Status s={c.final_status} />,
                  calls: (c) => c.tokens.calls, output_tokens: (c) => c.tokens.output_tokens.toLocaleString(),
                }} />
            </div>
          ))}
          {runs.filter((r) => r.mode === "live_record").length > 0 && (
            <>
              <h3>Recorded live sessions (from disk)</h3>
              <Table rows={runs.filter((r) => r.mode === "live_record").flatMap((r) => r.cases.map((c: any) => ({ ...c, run_id: r.run_id })))}
                cols={["run_id", "case_id", "status", "final_status"]}
                render={{ case_id: (c) => <Link href={`/replay/${c.run_id}/${enc(c.case_id)}`}>{c.case_id}</Link>, status: (c) => <Status s={c.status} />, final_status: (c) => <Status s={c.final_status} /> }} />
            </>
          )}
        </div>
        <div className="panel">
          <h2 style={{ marginTop: 0 }}>Start a live session <Badge kind="ok">real workflow · human checkpoints</Badge></h2>
          <p className="muted">Runs the actual LangGraph workflow with the free model. Steps already run with identical inputs are served from the local cache (no API call).
            Review checkpoints pause the graph until you submit a decision with your name.</p>
          <div className="row"><label>Input</label>
            <select value={form.source_type} onChange={(e) => setForm({ ...form, source_type: e.target.value })}>
              <option value="synthetic">synthetic case</option><option value="document">uploaded document</option>
            </select>
            {form.source_type === "synthetic" ? (
              <select value={form.case_id} onChange={(e) => setForm({ ...form, case_id: e.target.value })}>
                {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.case_id} — {c.title}</option>)}
              </select>
            ) : (
              <select value={form.document_id} onChange={(e) => setForm({ ...form, document_id: e.target.value })}>
                <option value="">choose…</option>
                {docs.map((d) => <option key={d.document_id} value={d.document_id}>{d.filename} ({d.data_classification})</option>)}
              </select>
            )}
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <label>Element approval</label>
            <select value={form.element_policy} onChange={(e) => setForm({ ...form, element_policy: e.target.value })}>
              <option value="interrupt">human checkpoint</option><option value="auto">automatic (labelled not human-reviewed)</option>
            </select>
            <label>Definition selection</label>
            <select value={form.selection_policy} onChange={(e) => setForm({ ...form, selection_policy: e.target.value })}>
              <option value="interrupt">human checkpoint</option><option value="ai_recommendation">AI recommendation (labelled)</option>
            </select>
          </div>
          <div style={{ marginTop: 10 }}>
            <button className="primary" disabled={busy || !health?.external_calls_enabled || (form.source_type === "document" && !form.document_id)} onClick={start}>Start live session</button>
            {health && !health.external_calls_enabled && <span className="muted"> Start the API with ARIES_ALLOW_EXTERNAL_CALLS=1 to enable live runs.</span>}
          </div>
          {sessions.length > 0 && (<><h3>Sessions in this API process</h3>
            <Table rows={sessions} cols={["session_id", "case_id", "status", "model_id"]}
              render={{ session_id: (s) => <Link href={`/sessions/${s.session_id}`}>{s.session_id}</Link>, status: (s) => <Status s={s.status} /> }} /></>)}
        </div>
      </div>
    </div>
  );
}
