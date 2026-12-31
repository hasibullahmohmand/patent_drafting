"use client";
// Trace and span explorer over the local trace files (LangChain callbacks + LangGraph events; no hosted tracing).
import React, { useEffect, useMemo, useState } from "react";
import { apiGet } from "@/lib/api";
import { Badge, Status } from "./ui";

export function SpanExplorer({ path }: { path: string }) {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<any>(null);
  const [kind, setKind] = useState("all");
  useEffect(() => { apiGet(path).then(setData).catch((e) => setErr(String(e.message ?? e))); }, [path]);
  const rows = useMemo(() => {
    if (!data) return [];
    const spans: any[] = data.spans;
    const byId = new Map(spans.map((s) => [s.span_id, s]));
    const depth = (s: any) => { let d = 0, p = s.parent_span_id; while (p && byId.has(p) && d < 12) { d++; p = byId.get(p).parent_span_id; } return d; };
    return spans.map((s) => ({ ...s, depth: depth(s) })).filter((s) => kind === "all" || s.kind === kind);
  }, [data, kind]);
  if (err) return <div className="banner bad">{err}</div>;
  if (!data) return <p className="muted">loading spans…</p>;
  const t0 = Math.min(...data.spans.map((s: any) => s.start_time || Infinity));
  const t1 = Math.max(...data.spans.map((s: any) => s.end_time || s.start_time || 0));
  const total = Math.max(t1 - t0, 0.001);
  const kinds = Array.from(new Set(data.spans.map((s: any) => s.kind))) as string[];
  return (
    <div>
      <div className="row">
        <span className="muted">{data.spans.length} spans · trace {data.trace_ids?.join(", ")}</span>
        <select value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="all">all kinds</option>
          {kinds.map((k) => <option key={k}>{k}</option>)}
        </select>
      </div>
      <div className="grid2" style={{ gridTemplateColumns: "3fr 2fr" }}>
        <table>
          <thead><tr><th>span</th><th>kind</th><th>timeline</th><th>ms</th><th>tokens</th><th>status</th></tr></thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.span_id} className="span-row" onClick={() => setSel(s)} style={{ cursor: "pointer", background: sel?.span_id === s.span_id ? "#eef3fd" : undefined }}>
                <td style={{ paddingLeft: 6 + s.depth * 14 }}>{s.name}{s.prompt_version && <span className="muted"> · {s.prompt_version}</span>}</td>
                <td><Badge>{s.kind}</Badge></td>
                <td style={{ width: 160 }}>
                  <div style={{ position: "relative", height: 8 }}>
                    <div className="bar" style={{ position: "absolute", left: `${((s.start_time - t0) / total) * 100}%`, width: `${Math.max((((s.end_time ?? s.start_time) - s.start_time) / total) * 100, 0.8)}%` }} />
                  </div>
                </td>
                <td>{s.latency_ms != null ? Math.round(s.latency_ms).toLocaleString() : "–"}</td>
                <td>{s.token_usage?.total_tokens ?? ""}</td>
                <td><Status s={s.status} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="panel" style={{ position: "sticky", top: 10, maxHeight: "80vh", overflow: "auto" }}>
          {!sel ? <p className="muted">Select a span to inspect inputs, outputs, model, tokens and metadata.</p> : (
            <div>
              <b>{sel.name}</b> <Badge>{sel.kind}</Badge> <Status s={sel.status} />
              <p className="muted">model {sel.model_id ?? "–"} · provider {sel.provider ?? "–"} · attempt {sel.attempt ?? "–"} · cost {sel.cost_usd ?? 0}</p>
              {sel.error_message && <div className="banner bad">{sel.error_class}: {sel.error_message}</div>}
              <h3>Token usage</h3><pre>{JSON.stringify(sel.token_usage, null, 1)}</pre>
              <h3>Metadata</h3><pre>{JSON.stringify(sel.metadata, null, 1)}</pre>
              <h3>Input preview</h3><pre>{typeof sel.input_preview === "string" ? sel.input_preview : JSON.stringify(sel.input_preview, null, 1)}</pre>
              <h3>Output preview</h3><pre>{typeof sel.output_preview === "string" ? sel.output_preview : JSON.stringify(sel.output_preview, null, 1)}</pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
