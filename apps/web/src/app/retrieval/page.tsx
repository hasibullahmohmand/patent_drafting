"use client";
import React, { useEffect, useState } from "react";
import { apiGet, enc } from "@/lib/api";
import { Badge, ErrorBox, Table } from "@/components/ui";

const METHODS = ["R1_exact_name", "R2_bm25", "R3_dense", "R4_hybrid_rrf", "R5_context_fusion"];

export default function RetrievalPage() {
  const [status, setStatus] = useState<any>(null);
  const [patents, setPatents] = useState<any[]>([]);
  const [q, setQ] = useState("ivme sensörü titreşimi ölçen");
  const [name, setName] = useState("ivme sensörü");
  const [caseId, setCaseId] = useState("synthetic:P9101");
  const [k, setK] = useState(5);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState("elements");
  useEffect(() => {  // ?auto=1 runs the default query (presentation deep link)
    if (new URLSearchParams(window.location.search).get("auto") === "1") search();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    apiGet("/api/retrieval/status").then(setStatus).catch((e) => setErr(e.message));
    apiGet("/api/retrieval/patents").then(setPatents).catch(() => {});
  }, []);
  const search = async () => {
    setBusy(true); setErr(null);
    try { setRes(await apiGet(`/api/retrieval/search?q=${enc(q)}&element_name=${enc(name)}&case_id=${enc(caseId)}&k=${k}&methods=${METHODS.join(",")}`)); }
    catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <div>
      <h1>Retrieval Explorer</h1>
      <p className="muted">Historical knowledge base: {status?.knowledge_base} · {status?.corpus_size} definitions · semantic: {status?.dense_available ? `BGE-M3 (dim ${status?.dense?.dim}, corpus vectors ${status?.dense?.cache_hit ? "from cache" : "built"})` : "unavailable"}
        {status?.dense_available && !status?.encoder_loaded && " · encoder loads on the first uncached query (~1 min on CPU)"}</p>
      <ErrorBox error={err} />
      <div className="tabs">
        <button className={tab === "elements" ? "on" : ""} onClick={() => setTab("elements")}>Element retrieval (BM25 / semantic / hybrid)</button>
        <button className={tab === "patents" ? "on" : ""} onClick={() => setTab("patents")}>Patent-level browser</button>
      </div>
      {tab === "elements" && (
        <>
          <div className="panel">
            <div className="row">
              <label>Query</label><input type="text" value={q} onChange={(e) => setQ(e.target.value)} style={{ width: 340 }} />
              <label>Element name</label><input type="text" value={name} onChange={(e) => setName(e.target.value)} />
              <label>Active case (its family is excluded)</label>
              <select value={caseId} onChange={(e) => setCaseId(e.target.value)}>
                <option value="">none</option>{["synthetic:P9101", "synthetic:P9102", "synthetic:P9103", "synthetic:P9104"].map((c) => <option key={c}>{c}</option>)}
              </select>
              <label>k</label><input type="text" value={k} onChange={(e) => setK(Number(e.target.value) || 5)} style={{ width: 50 }} />
              <button className="primary" onClick={search} disabled={busy}>{busy ? "searching…" : "Search"}</button>
            </div>
          </div>
          {res && (
            <>
              <p className="muted">Excluded family: {res.excluded_family ?? "none"} · {res.relevance_note}</p>
              <div className="grid2">
                {Object.entries(res.methods).map(([m, v]: any) => (
                  <div className="panel" key={m}>
                    <h3 style={{ marginTop: 0 }}>{v.label} <Badge>{m}</Badge> {v.seconds != null && <span className="muted">{v.seconds}s</span>}</h3>
                    {v.error ? <div className="banner warn">{v.error}</div> : (
                      <Table rows={v.results} cols={["rank", "definition_id", "element_name", "score", "synthetic_relevance", "family_key", "specificity_markers", "text"]}
                        render={{ synthetic_relevance: (r) => r.synthetic_relevance == null ? <span className="muted">–</span> : <Badge kind={r.synthetic_relevance === 2 ? "ok" : r.synthetic_relevance === 1 ? "warn" : undefined}>{r.synthetic_relevance}</Badge> }} />
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}
      {tab === "patents" && (
        <div className="grid2">
          {patents.map((p) => (
            <div className="panel" key={p.family_key}>
              <b>{p.patent_title}</b> <Badge>{p.family_key}</Badge>
              <Table rows={p.elements} cols={["definition_id", "element_name", "specificity_markers", "definition"]} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
