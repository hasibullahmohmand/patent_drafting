"use client";
// Human review forms bound to real LangGraph checkpoints (interrupt payloads). Nothing is pre-approved:
// the reviewer must make each choice and enter their name; the decision is sent with Command(resume=...).
import React, { useState } from "react";
import { Badge } from "./ui";

function ReviewerField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <div className="row" style={{ margin: "10px 0" }}>
      <label>Reviewer name (recorded with the decision):</label>
      <input type="text" value={value} onChange={(e) => onChange(e.target.value)} placeholder="e.g. your name" />
    </div>
  );
}

export function ElementApprovalForm({ pending, onSubmit, busy }: { pending: any; onSubmit: (d: any) => void; busy: boolean }) {
  const [approved, setApproved] = useState<Record<string, boolean>>({});
  const [names, setNames] = useState<Record<string, string>>({});
  const [custom, setCustom] = useState<Record<string, string>>({});
  const [reviewer, setReviewer] = useState("");
  const [assisted, setAssisted] = useState(false);
  const els: any[] = pending.elements ?? [];
  const prefill = () => {
    // AI-assisted: physical elements with evidence, first validated name suggestion (or the source name); the reviewer still decides
    const ap: Record<string, boolean> = {}, nm: Record<string, string> = {};
    els.forEach((e) => { if (e.kind === "physical" && e.evidence) { ap[e.id] = true; nm[e.id] = e.name_suggestions?.[0]?.name ?? e.name; } });
    setApproved(ap); setNames(nm); setAssisted(true);
  };
  const chosen = (e: any) => (names[e.id] === "__custom__" ? custom[e.id] ?? "" : names[e.id]);
  const ready = reviewer.trim() && els.some((e) => approved[e.id]) && els.filter((e) => approved[e.id]).every((e) => (chosen(e) ?? "").trim());
  return (
    <div>
      <div className="banner warn">Checkpoint: element and name approval. Approve elements of the current invention and choose each approved name.</div>
      <button onClick={prefill}>Pre-fill with AI suggestions (you still review and submit)</button>
      {els.map((e) => (
        <div className="card" key={e.id} style={{ marginBottom: 10 }}>
          <div className="row">
            <label className="row">
              <input type="checkbox" checked={!!approved[e.id]} onChange={(x) => setApproved({ ...approved, [e.id]: x.target.checked })} />
              <b>{e.id}</b> {e.name} {e.ref && <Badge>ref {e.ref}</Badge>} <Badge>{e.kind}</Badge>
            </label>
          </div>
          <div className="muted">Evidence: «{e.evidence}»</div>
          <div className="muted">Retrieved historical terms: {(e.historical_terms ?? []).map((h: any) => `${h.term} [${h.definition_id}]`).join(", ") || "–"}</div>
          {approved[e.id] && (
            <div style={{ marginTop: 6 }}>
              <label className="alt">
                <input type="radio" name={`n-${e.id}`} checked={names[e.id] === e.name} onChange={() => setNames({ ...names, [e.id]: e.name })} />{" "}
                {e.name} <Badge>source name</Badge>
              </label>
              {(e.name_suggestions ?? []).map((a: any) => (
                <label className="alt" key={a.name}>
                  <input type="radio" name={`n-${e.id}`} checked={names[e.id] === a.name} onChange={() => setNames({ ...names, [e.id]: a.name })} />{" "}
                  {a.name} <Badge kind={a.basis === "historical" ? "accent" : undefined}>{a.basis}</Badge>{" "}
                  {a.sources?.length > 0 && <span className="muted">[{a.sources.join(", ")}]</span>} <span className="muted">{a.reason}</span>
                </label>
              ))}
              <label className="alt">
                <input type="radio" name={`n-${e.id}`} checked={names[e.id] === "__custom__"} onChange={() => setNames({ ...names, [e.id]: "__custom__" })} />{" "}
                custom name:{" "}
                <input type="text" value={custom[e.id] ?? ""} onChange={(x) => setCustom({ ...custom, [e.id]: x.target.value })} onFocus={() => setNames({ ...names, [e.id]: "__custom__" })} />
              </label>
            </div>
          )}
        </div>
      ))}
      {(pending.additional_suggestions ?? []).length > 0 && (
        <div className="card">
          <b>Additional element suggestions</b> <Badge kind="warn">require evidence · cannot be approved here</Badge>
          <ul>
            {pending.additional_suggestions.map((s: any, i: number) => (
              <li key={i}>
                {s.name} <span className="muted">— {s.reason} {s.evidence ? `«${s.evidence}»` : "(no evidence in the text)"}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <ReviewerField value={reviewer} onChange={setReviewer} />
      <button className="primary" disabled={!ready || busy}
        onClick={() => {
          const ids = els.filter((e) => approved[e.id]).map((e) => e.id);
          onSubmit({ approved: ids, names: Object.fromEntries(ids.map((id) => [id, chosen(els.find((e) => e.id === id))])), reviewer: reviewer.trim(), assisted_by_ai_suggestions: assisted });
        }}>
        Submit approval
      </button>
    </div>
  );
}

export function DefinitionSelectionForm({ pending, onSubmit, busy }: { pending: any; onSubmit: (d: any) => void; busy: boolean }) {
  const defs: any[] = pending.definitions ?? [];
  const [choices, setChoices] = useState<Record<string, string>>({});
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [assisted, setAssisted] = useState(false);
  const [reviewer, setReviewer] = useState("");
  const ready = reviewer.trim() && defs.every((d) => choices[d.element_id]);
  return (
    <div>
      <div className="banner warn">Checkpoint: definition selection. Choose one of the three alternatives per element (optionally edit it).</div>
      <button onClick={() => { setChoices(Object.fromEntries(defs.map((d) => [d.element_id, d.recommended]))); setAssisted(true); }}>
        Pre-fill with AI recommendations (you still review and submit)
      </button>
      {defs.map((d) => (
        <div className="card" key={d.element_id} style={{ margin: "10px 0" }}>
          <b>{d.element_id}</b> <span className="muted">AI reason: {d.reason}</span>
          {(d.alternatives ?? []).map((a: any) => (
            <label key={a.id} className={`alt ${a.id === d.recommended ? "rec" : ""}`}>
              <input type="radio" name={`d-${d.element_id}`} checked={choices[d.element_id] === a.id} onChange={() => setChoices({ ...choices, [d.element_id]: a.id })} />{" "}
              <b>{a.id}</b> <Badge>{a.style}</Badge> {a.id === d.recommended && <Badge kind="accent">AI recommended</Badge>} {a.text}
            </label>
          ))}
          <textarea rows={2} placeholder="optional: edited definition text" value={edits[d.element_id] ?? ""} onChange={(e) => setEdits({ ...edits, [d.element_id]: e.target.value })} />
        </div>
      ))}
      <ReviewerField value={reviewer} onChange={setReviewer} />
      <button className="primary" disabled={!ready || busy}
        onClick={() => onSubmit({ choices, edits: Object.fromEntries(Object.entries(edits).filter(([, v]) => v.trim())), reviewer: reviewer.trim(), assisted_by_ai_recommendation: assisted })}>
        Submit selection
      </button>
    </div>
  );
}

export function GroundingResolutionForm({ pending, onSubmit, busy }: { pending: any; onSubmit: (d: any) => void; busy: boolean }) {
  const findings: any[] = pending.findings ?? [];
  const [res, setRes] = useState<Record<string, any>>({});
  const [reviewer, setReviewer] = useState("");
  const set = (id: string, v: any) => setRes({ ...res, [id]: { ...(res[id] ?? {}), ...v } });
  const ready = reviewer.trim() && findings.every((f) => {
    const r = res[f.element_id];
    return r && (r.action === "choose" ? r.definition_id : r.action === "edit" ? (r.text ?? "").trim() : r.action === "accept" ? (r.justification ?? "").trim() : false);
  });
  return (
    <div>
      <div className="banner bad">Source-grounding gate: the semantic verifier (or, if it failed, the lexical check) found content in these selected definitions that is not supported by the invention text.</div>
      {findings.map((f) => (
        <div className="card" key={f.element_id} style={{ marginBottom: 10 }}>
          <b>{f.element_id}</b> {f.term} — selected {f.definition_id}: «{f.text}»
          <div>Decision basis: <Badge>{f.decision_basis}</Badge> {f.semantic?.blocking?.length > 0 && <>blocked statements: {f.semantic.blocking.map((w: string) => <Badge key={w} kind="bad">{w}</Badge>)}</>}</div>
          <div>Lexical warning (historical-only words): {(f.historical_only ?? []).map((w: string) => <Badge key={w} kind="warn">{w}</Badge>)}</div>
          <div style={{ marginTop: 6 }}>
            {Object.entries(f.alternatives ?? {}).map(([aid, r]: any) => (
              <label key={aid} className="alt">
                <input type="radio" name={`g-${f.element_id}`} checked={res[f.element_id]?.action === "choose" && res[f.element_id]?.definition_id === aid}
                  onChange={() => set(f.element_id, { action: "choose", definition_id: aid })} />{" "}
                choose {aid} {f.semantic_alternatives?.[aid] ? (f.semantic_alternatives[aid].passed ? <Badge kind="ok">grounded (semantic)</Badge> : <Badge kind="bad">blocked (semantic)</Badge>) : null}{" "}
                {r.passed ? <Badge kind="ok">lexical ok</Badge> : <Badge kind="warn">lexical: {r.historical_only.join(", ")}</Badge>}
              </label>
            ))}
            <label className="alt">
              <input type="radio" name={`g-${f.element_id}`} checked={res[f.element_id]?.action === "edit"} onChange={() => set(f.element_id, { action: "edit" })} /> edit:
              <textarea rows={2} value={res[f.element_id]?.text ?? ""} onChange={(e) => set(f.element_id, { action: "edit", text: e.target.value })} />
            </label>
            <label className="alt">
              <input type="radio" name={`g-${f.element_id}`} checked={res[f.element_id]?.action === "accept"} onChange={() => set(f.element_id, { action: "accept" })} />{" "}
              accept the historical content (justification required, e.g. shown in drawings):
              <textarea rows={2} value={res[f.element_id]?.justification ?? ""} onChange={(e) => set(f.element_id, { action: "accept", justification: e.target.value })} />
            </label>
          </div>
        </div>
      ))}
      <ReviewerField value={reviewer} onChange={setReviewer} />
      <button className="primary" disabled={!ready || busy} onClick={() => onSubmit({ resolutions: res, reviewer: reviewer.trim() })}>
        Submit resolution
      </button>
    </div>
  );
}
