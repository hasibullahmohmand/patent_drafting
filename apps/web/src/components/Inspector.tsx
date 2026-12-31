"use client";
// Right-hand Agent Inspector: PROMPT | OUTPUT | JUDGEMENT for the selected stage, built only from saved or live
// execution artifacts (call records, workflow state, evaluation records, spans). Nothing here is an example prompt:
// when an artifact was not recorded, the panel says so.
import React, { useMemo, useState } from "react";
import { StageDef } from "@/lib/stages";
import { Badge, fmt, WordDiff } from "./ui";

const SOURCE_LABEL: Record<string, [string, "ok" | "warn" | "bad" | "replay"]> = {
  recorded_with_call: ["exact prompt recorded with the call", "ok"],
  agent_module_same_version_not_recorded_with_call: ["from agent module, same prompt version (not recorded with this saved call)", "replay"],
  unavailable_prompt_version_no_longer_in_code: ["unavailable: this prompt version is no longer in the code", "bad"],
  not_recorded_in_this_run: ["not recorded in this saved run (recorded from graph e2e.v3 on)", "warn"],
};

function SourceTag({ s }: { s?: string }) {
  if (!s) return null;
  const [t, k] = SOURCE_LABEL[s] ?? [s, "warn"];
  return <Badge kind={k}>{t}</Badge>;
}

function Collapsible({ title, children, open = false }: { title: React.ReactNode; children: React.ReactNode; open?: boolean }) {
  return (
    <details className="coll" open={open}>
      <summary>{title}</summary>
      <div className="coll-body">{children}</div>
    </details>
  );
}

function Pre({ text, max = 20000 }: { text?: string | null; max?: number }) {
  if (!text) return <p className="muted">–</p>;
  return <pre className="insp-pre">{text.length > max ? text.slice(0, max) + `\n… [${text.length - max} more characters]` : text}</pre>;
}

const short = (x?: string | null, n = 8) => (x ? (x.length > n + 2 ? x.slice(0, n) + "…" : x) : null);

/** Trace/span identity of a recorded call; "unlinked" when the backend did not record it for this call. */
export function SpanLink({ call }: { call: any }) {
  if (!call) return null;
  const span = call.span_id ?? call.span_link?.span_id;
  const trace = call.trace_id ?? call.span_link?.trace_id;
  return (
    <span className="row" style={{ gap: 4 }}>
      {span ? <Badge kind="accent"><span title={span}>span {short(span)}</span></Badge> : <Badge kind="warn">span: unlinked</Badge>}
      {trace ? <Badge><span title={trace}>trace {short(trace, 14)}</span></Badge> : <Badge kind="warn">trace: unlinked</Badge>}
    </span>
  );
}

function stageCalls(stage: StageDef, view: any): any[] {
  return (view?.state?.calls ?? []).filter((c: any) => stage.agents.includes(c.agent));
}

// ------------------------------------------------------------------ PROMPT
function PromptTab({ stage, view, registry, call }: { stage: StageDef; view: any; registry: any; call: any }) {
  const st = view?.state ?? {};
  if (stage.kind === "retrieval") {
    const r = st.retrieval;
    return r ? (
      <div>
        <div className="kv"><span>Component</span><b>retriever (no language model)</b></div>
        <div className="kv"><span>Responsibility</span>{registry?.retrieval?.contextual_rag}</div>
        <div className="kv"><span>Retrieval method</span><b>{r.method}</b></div>
        <div className="kv"><span>k</span>{r.k}</div>
        <div className="kv"><span>Own family excluded</span>{r.family_excluded ?? "–"}</div>
        <div className="kv"><span>Leakage policy</span>{JSON.stringify(st.leakage_policy?.audit ?? st.leakage_policy ?? {}) || "–"}</div>
        <p className="muted">Queries are built from each element's term and evidence with other elements' names and reference numerals removed.</p>
      </div>
    ) : <NotRun />;
  }
  if (!stage.agents.length) {
    return <div><div className="kv"><span>Component</span><b>{stage.kind === "input" ? "user input" : "deterministic code (no model)"}</b></div>
      {stage.nodes.map((n) => <p key={n} className="muted">{registry?.deterministic?.[n]}</p>)}</div>;
  }
  if (!call) return <NotRun what="No model call of this stage in this run." />;
  const reg = registry?.agents?.[call.agent];
  const served = [...new Set((call.attempts ?? []).map((a: any) => a.model_name).filter(Boolean))];
  return (
    <div>
      <div className="kv"><span>Agent</span><b>{call.agent}</b></div>
      <div className="kv"><span>Recorded as</span><SpanLink call={call} /></div>
      <div className="kv"><span>Responsibility</span>{call.responsibility || reg?.responsibility}</div>
      <div className="kv"><span>Requested model</span><code>{call.model_id}</code></div>
      <div className="kv"><span>Served model</span>{served.length ? served.map((m: any) => <code key={m}>{m}</code>) : <span className="muted">from cache / not reported</span>}</div>
      <div className="kv"><span>Prompt version</span><code>{call.prompt_version}</code></div>
      <div className="kv"><span>Settings</span><code>{JSON.stringify({ ...(call.generation_settings ?? { reasoning_effort: call.reasoning_effort }), max_tokens: call.max_tokens })}</code></div>
      {call.images?.length > 0 && <div className="kv"><span>Images sent</span>{call.images.map((i: any) => <code key={i.sha256}>{i.sha256.slice(0, 12)}…</code>)}</div>}
      <h4>System prompt <SourceTag s={call.system_prompt_source} /></h4>
      <Pre text={call.system_prompt} />
      <h4>Model input (sanitized) <SourceTag s={call.user_input_source} /> {call.redactions > 0 && <Badge kind="warn">{call.redactions} redactions</Badge>}</h4>
      <Pre text={call.user_input} />
      <p className="muted">Credentials are never part of call records. Provider reasoning is not shown (only its token count).</p>
    </div>
  );
}

// ------------------------------------------------------------------ OUTPUT
const OUTPUT_KEYS: Record<string, string[]> = {
  processing: ["input_document"], analysis: ["analysis"], extraction: ["extraction", "extraction_issues", "visual"], retrieval: ["retrieval"],
  approval: ["naming", "naming_issues", "element_review", "approved_elements"], knowledge: ["research", "research_issues"],
  definitions: ["definitions", "definition_issues", "definition_selection", "selected_definitions", "definition_grounding"],
  claims: ["claims", "claims_checks", "claims_grounding"], specification: ["specification", "specification_checks"], critic: ["critique", "revision"],
  evaluation: ["final"],
};

function evidenceFor(stage: StageDef, st: any): { label: string; quote: string; ok?: boolean }[] {
  const out: { label: string; quote: string; ok?: boolean }[] = [];
  const src = ((st.input_document?.text ?? "") as string).replace(/\s+/g, " ");
  const inSrc = (q?: string) => !!q && src.includes(q.replace(/\s+/g, " "));
  if (stage.id === "extraction") (st.extraction?.elements ?? []).forEach((e: any) => e.evidence && out.push({ label: `${e.id} ${e.name}`, quote: e.evidence, ok: inSrc(e.evidence) }));
  if (stage.id === "approval") Object.entries(st.naming?.names ?? {}).forEach(([id, n]: any) => (n.alternatives ?? []).forEach((a: any) => a.equivalence &&
    out.push({ label: `${id} → ${a.name} [${a.sources?.join(", ")}]`, quote: `${a.equivalence.current_action} ≈ ${a.equivalence.historical_action} (${a.equivalence.relation}; ${a.equivalence_check})` })));
  if (stage.id === "knowledge") Object.entries(st.research?.elements ?? {}).forEach(([id, r]: any) => (r.general_principles ?? []).forEach((p: any) =>
    out.push({ label: `${id} ${p.applicability}`, quote: p.applicability_evidence ?? "(no applicability evidence)", ok: p.applicability === "applies_verified" })));
  if (stage.id === "definitions") (st.definitions?.definitions ?? []).forEach((d: any) => (d.case_facts ?? []).forEach((f: any) =>
    out.push({ label: `${d.element_id} case fact`, quote: f.evidence ?? "", ok: inSrc(f.evidence) })));
  if (stage.id === "claims") (st.claims_grounding?.rows ?? []).forEach((r: any) => (r.semantic?.statements ?? []).forEach((s: any) =>
    out.push({ label: `claim ${r.claim}: ${s.status}`, quote: s.source_quote ?? s.historical_quote ?? s.statement, ok: s.source_quote_verbatim })));
  if (stage.id === "critic") (st.critique?.issues ?? []).forEach((i: any) => out.push({ label: `${i.severity} ${i.target}`, quote: i.evidence || i.problem }));
  return out;
}

function OutputTab({ stage, view, call }: { stage: StageDef; view: any; call: any }) {
  const st = view?.state ?? {};
  const keys = OUTPUT_KEYS[stage.id] ?? [];
  const parsed = Object.fromEntries(keys.filter((k) => st[k] !== undefined).map((k) => [k, st[k]]));
  const ev = evidenceFor(stage, st);
  if (!Object.keys(parsed).length && !call) return <NotRun />;
  return (
    <div>
      {call && (
        <>
          <div className="row" style={{ marginBottom: 6 }}>
            <Badge>{call.status}</Badge> <SpanLink call={call} /> {call.cache_hit && <Badge kind="replay">cache hit (no new API call)</Badge>}
            {call.budget_retry && <Badge kind="warn">budget retry</Badge>}
          </div>
          <table className="mini"><tbody>
            <tr><td>input tokens</td><td>{fmt(call.input_tokens)}</td><td>output tokens</td><td>{fmt(call.output_tokens)}</td></tr>
            <tr><td>reasoning tokens</td><td>{fmt(call.reasoning_tokens)}</td><td>latency (s)</td><td>{fmt(call.latency_s)}</td></tr>
            <tr><td>finish reason</td><td>{fmt(call.finish_reason)}</td><td>cost (USD)</td><td>{fmt(call.cost_usd)}</td></tr>
          </tbody></table>
          <h4>Actual generated response (sanitized)</h4>
          <Pre text={call.raw_output} max={12000} />
        </>
      )}
      <h4>Parsed structured output (workflow state)</h4>
      <Pre text={JSON.stringify(parsed, null, 1)} max={15000} />
      <h4>Supporting source evidence</h4>
      {ev.length ? (
        <table className="mini"><tbody>
          {ev.slice(0, 60).map((e, i) => (
            <tr key={i}><td style={{ width: "34%" }}>{e.label}</td><td>«{e.quote}»</td>
              <td>{e.ok === undefined ? null : e.ok ? <Badge kind="ok">verbatim</Badge> : <Badge kind="warn">not verbatim</Badge>}</td></tr>
          ))}
        </tbody></table>
      ) : <p className="muted">No evidence quotes recorded for this stage.</p>}
    </div>
  );
}

// ------------------------------------------------------------------ JUDGEMENT
function EvalLink({ rec }: { rec: any }) {
  const calls: string[] = rec.evaluated_call_ids ?? [];
  const spans: string[] = rec.generation_span_ids ?? (rec.generation_span_id ? [rec.generation_span_id] : []);
  const sha: string | undefined = rec.evaluated_output_sha256;
  return (
    <div className="kv"><span>Evaluated output</span>
      {spans.length || calls.length || sha ? (
        <span className="row" style={{ gap: 4 }}>
          {spans.map((s) => <Badge key={s} kind="accent"><span title={s}>→ generation span {short(s)}</span></Badge>)}
          {calls.map((c) => <code key={c} title={c}>call {short(c, 12)}</code>)}
          {sha && <code title={sha}>sha256 {sha.slice(0, 12)}</code>}
          {rec.judge_span_id && <Badge><span title={rec.judge_span_id}>judge span {short(rec.judge_span_id)}</span></Badge>}
        </span>
      ) : <Badge kind="warn">unlinked (this evaluation record has no output/span link)</Badge>}
    </div>
  );
}

function ContractCriteria({ rows }: { rows: any[] }) {
  return (
    <table className="mini">
      <thead><tr><th>criterion</th><th>score</th><th>evidence</th><th>explanation</th></tr></thead>
      <tbody>{rows.map((c: any, i: number) => (
        <tr key={c.name ?? i}><td><b>{c.name ?? c.criterion_id}</b></td>
          <td>{c.score === null || c.score === undefined ? <Badge kind="warn">no valid score</Badge> : <b>{c.score}{c.max !== undefined ? ` / ${c.max}` : ""}</b>}</td>
          <td>{(Array.isArray(c.evidence) ? c.evidence : c.evidence ? [c.evidence] : []).map((e: string, j: number) => <div key={j}>«{e}»</div>)}</td>
          <td>{c.explanation}</td></tr>
      ))}</tbody>
    </table>
  );
}

function JudgeRecord({ rec }: { rec: any }) {
  if (!rec || rec.status === "queued") return <div className="notrun">Not evaluated</div>;
  if (rec.status === "running") return <div className="banner live">Judge running…</div>;
  if (rec.status === "not_evaluated") return <div className="notrun">Not evaluated — {rec.reason}</div>;
  return (
    <div>
      <div className="row" style={{ marginBottom: 6 }}>
        <Badge kind="accent">{rec.rubric_title}</Badge> <code>{rec.rubric_id}</code>
        {rec.status === "evaluated" ? (
          <>
            <Badge kind={rec.verdict === "acceptable" ? "ok" : rec.verdict ? "bad" : "warn"}>verdict: {rec.verdict ?? "not given"}</Badge>
            <Badge kind={rec.uncertainty === "low" ? "ok" : "warn"}>uncertainty: {rec.uncertainty ?? "not given"}</Badge>
            <Badge>valid criteria {rec.valid_criteria}/{rec.total_criteria}</Badge>
            {rec.mean_valid_score !== null && <Badge kind="accent">mean {rec.mean_valid_score} / 2</Badge>}
          </>
        ) : <Badge kind="bad">{rec.status}</Badge>}
        <Badge kind="replay">provisional · not ground truth</Badge>
      </div>
      {rec.error && <div className="banner bad">{rec.error}</div>}
      <div className="kv"><span>Judge model</span><code>{rec.judge_model_id ?? "–"}</code> {rec.served_model && <span className="muted">served: {rec.served_model}</span>}</div>
      <EvalLink rec={rec} />
      <div className="kv"><span>Prompt version</span><code>{rec.prompt_version}</code> <span className="muted">{fmt(rec.latency_s)} s · {fmt(rec.output_tokens)} output tokens</span></div>
      {rec.status === "evaluated" && (
        <>
          <h4>Per-criterion scores</h4>
          {!rec.scores && Array.isArray(rec.criteria) && rec.criteria.some((c: any) => "score" in c) ? <ContractCriteria rows={rec.criteria} /> : (
          <table className="mini">
            <thead><tr><th>criterion</th><th>score</th><th>evidence (verbatim check)</th><th>explanation</th></tr></thead>
            <tbody>
              {(rec.rubric_criteria ?? rec.criteria ?? []).map((c: any) => {
                const s = rec.scores?.[c.criterion_id ?? c.name] ?? {};
                return (
                  <tr key={c.criterion_id ?? c.name}>
                    <td><b>{c.criterion_id ?? c.name}</b><div className="muted">{c.question}</div></td>
                    <td>{s.valid ? <b>{s.score}</b> : <Badge kind="warn">{s.score ?? "–"} invalid: {s.invalid_reason}</Badge>}</td>
                    <td>{(s.evidence ?? []).map((e: string, i: number) => <div key={i}>«{e}» {s.evidence_verbatim?.[i] ? <Badge kind="ok">✓</Badge> : <Badge kind="bad">not found</Badge>}</div>)}</td>
                    <td>{s.explanation}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>)}
          <h4>Detected errors</h4>
          {rec.errors?.length ? (
            <table className="mini"><tbody>{rec.errors.map((e: any, i: number) => (
              <tr key={i}><td><b>{e.type}</b></td><td>{e.description}</td><td>{e.evidence && <>«{e.evidence}» {e.evidence_verbatim ? <Badge kind="ok">✓</Badge> : <Badge kind="warn">not verbatim</Badge>}</>}</td></tr>
            ))}</tbody></table>
          ) : <p className="muted">The judge reported no errors.</p>}
          <div className="kv"><span>Uncertainty reason</span>{rec.uncertainty_reason || "–"}</div>
          <div className="kv"><span>Summary</span>{rec.summary || "–"}</div>
        </>
      )}
      {rec.before_after && (
        <Collapsible title="Before / after the critic revision" open>
          <WordDiff before={rec.before_after.claims_before} after={rec.before_after.claims_after} />
        </Collapsible>
      )}
      <Collapsible title="Evaluation rubric and criteria"><ul>{(rec.rubric_criteria ?? rec.criteria ?? []).map((c: any) => <li key={c.criterion_id ?? c.name}><b>{c.criterion_id ?? c.name}</b>: {c.question}</li>)}</ul><p className="muted">Scale: {rec.scale}</p></Collapsible>
      <Collapsible title="Actual evaluation system prompt"><Pre text={rec.system_prompt ?? rec.judge_system_prompt} /></Collapsible>
      <Collapsible title="Actual evaluation user prompt (as sent to the judge)"><Pre text={rec.user_prompt ?? rec.judge_user_input} /></Collapsible>
      <Collapsible title="Reference evidence supplied to the judge"><Pre text={rec.reference_evidence} /></Collapsible>
      <Collapsible title="Candidate output supplied to the judge"><Pre text={rec.candidate_output} /></Collapsible>
      <Collapsible title="Actual structured judge response (raw)"><Pre text={rec.raw_response} /></Collapsible>
    </div>
  );
}

function JudgementTab({ stage, view, onEvaluate, evalBusy }: { stage: StageDef; view: any; onEvaluate?: (judge: string) => void; evalBusy?: boolean }) {
  const ev = view?.evaluation;
  const [judge, setJudge] = useState("particle-ai/particle-1:free");
  if (!stage.judge.length)
    return <div className="notrun">Not evaluated — no judge rubric is defined for this stage{stage.kind === "checkpoint" ? " (human checkpoint)" : ""}.</div>;
  return (
    <div>
      <div className="muted" style={{ marginBottom: 8 }}>
        Independent judge: a different model reads the saved artifacts and scores them per rubric; it never modifies the outputs.
        Generator: <code>{view?.model_id ?? "–"}</code>
      </div>
      {(!ev || ev.status === "not_evaluated") && onEvaluate && (
        <div className="row" style={{ marginBottom: 10 }}>
          <select value={judge} onChange={(e) => setJudge(e.target.value)}>
            <option value="particle-ai/particle-1:free">particle-ai/particle-1:free</option>
            <option value="nvidia/nemotron-3.5-super-vl:free">nvidia/nemotron-3.5-super-vl:free</option>
            <option value="z-ai/glm-5.3:free">z-ai/glm-5.3:free</option>
          </select>
          <button disabled={evalBusy || judge === view?.model_id} onClick={() => onEvaluate(judge)}>Run independent evaluation (all stages)</button>
        </div>
      )}
      {stage.judge.map((j) => (
        <div key={j} className="judge-block"><JudgeRecord rec={ev?.stages?.[j]} /></div>
      ))}
    </div>
  );
}

function NotRun({ what }: { what?: string }) {
  return <div className="notrun">{what ?? "Not run in this run — no artifact to show."}</div>;
}

// ------------------------------------------------------------------ technical details
const t0 = (v: any) => (typeof v === "number" ? v : v ? Date.parse(v) / 1000 : NaN);

function inStage(stage: StageDef, s: any): boolean {
  const agent = s.agent ?? s.metadata?.agent;
  return stage.nodes.includes(s.node_name ?? "") || (agent && stage.agents.includes(agent)) || stage.agents.some((a) => (s.name ?? "").startsWith(a));
}

/** Compact timeline of all recorded spans (bars on one time axis); spans of the selected stage are highlighted. */
function Timeline({ stage, spans, callSpanIds }: { stage: StageDef; spans: any[]; callSpanIds: Set<string> }) {
  const rows = spans.filter((s) => s.kind !== "trace").slice(0, 150);
  if (!rows.length) return <p className="muted">No spans recorded for this run.</p>;
  const starts = rows.map((s) => t0(s.start_time)).filter((x) => !isNaN(x));
  const ends = rows.map((s) => { const e = t0(s.end_time); return isNaN(e) ? t0(s.start_time) + (s.latency_ms ?? 0) / 1000 : e; }).filter((x) => !isNaN(x));
  const lo = Math.min(...starts), hi = Math.max(...ends), span = Math.max(hi - lo, 1e-3);
  return (
    <div className="timeline">
      <div className="muted" style={{ fontSize: 11 }}>{rows.length} spans · {fmt(Math.round(span))} s wall time · highlighted: this stage</div>
      {rows.map((s) => {
        const a = t0(s.start_time), lat = (s.latency_ms ?? 0) / 1000;
        const left = isNaN(a) ? 0 : ((a - lo) / span) * 100, width = Math.max((lat / span) * 100, 0.6);
        const hit = inStage(stage, s), linked = callSpanIds.has(s.span_id);
        return (
          <div key={s.span_id} className={`tl-row ${hit ? "hit" : ""}`} title={`${s.name} · ${s.span_id} · trace ${s.trace_id} · ${fmt(s.latency_ms)} ms · ${s.status ?? ""}`}>
            <span className="tl-name">{s.name}{linked ? " ●" : ""}</span>
            <span className="tl-track"><span className={`tl-bar ${s.status === "error" ? "err" : ""} ${s.kind === "llm" || s.model_id ? "llm" : ""}`}
              style={{ left: `${Math.min(left, 99.4)}%`, width: `${Math.min(width, 100 - Math.min(left, 99.4))}%` }} /></span>
            <span className="tl-ms">{lat >= 1 ? `${lat.toFixed(1)}s` : `${fmt(s.latency_ms)}ms`}</span>
          </div>
        );
      })}
      <p className="muted" style={{ fontSize: 11 }}>● = span linked to a recorded model call of this stage.</p>
    </div>
  );
}

function Spans({ stage, spans }: { stage: StageDef; spans: any[] }) {
  const rows = spans.filter((s) => inStage(stage, s));
  if (!rows.length) return <p className="muted">No spans recorded for this stage.</p>;
  return (
    <table className="mini">
      <thead><tr><th>span</th><th>kind</th><th>ms</th><th>model / prompt</th><th>tokens</th><th>status</th></tr></thead>
      <tbody>{rows.slice(0, 80).map((s) => (
        <tr key={s.span_id} title={s.span_id}>
          <td>{s.name} <code>{short(s.span_id)}</code></td><td>{s.kind}</td><td>{fmt(s.latency_ms)}</td><td>{s.model_id ?? ""} {s.prompt_version ?? ""}</td>
          <td>{s.token_usage ? `${s.token_usage.input_tokens ?? "–"}/${s.token_usage.output_tokens ?? "–"}` : ""}</td><td>{s.status}</td>
        </tr>
      ))}</tbody>
    </table>
  );
}

export function Inspector({ stage, view, registry, spans, open, setOpen, onEvaluate, evalBusy }:
  { stage: StageDef; view: any; registry: any; spans: any[]; open: boolean; setOpen: (b: boolean) => void; onEvaluate?: (judge: string) => void; evalBusy?: boolean }) {
  // optional deep link for screenshots/review: ?insp=judgement&tech=1
  const q = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
  const [tab, setTab] = useState<"prompt" | "output" | "judgement">(
    (["prompt", "output", "judgement"].includes(q?.get("insp") ?? "") ? q!.get("insp") : "prompt") as "prompt" | "output" | "judgement");
  const calls = useMemo(() => stageCalls(stage, view), [stage, view]);
  const [ci, setCi] = useState(0);
  const call = calls[Math.min(ci, calls.length - 1)];
  if (!open)
    return <aside className="insp collapsed"><button onClick={() => setOpen(true)} title="Open inspector">◀ Inspector</button></aside>;
  return (
    <aside className="insp">
      <div className="insp-head">
        <b>Agent Inspector</b> <span className="muted">· {stage.label}</span>
        <button className="link" onClick={() => setOpen(false)}>collapse ▶</button>
      </div>
      {calls.length > 1 && (
        <div className="row" style={{ margin: "4px 0 8px" }}>
          <span className="muted">model call:</span>
          {calls.map((c, i) => <button key={i} className={`chip ${i === ci ? "on" : ""}`} onClick={() => setCi(i)}>{c.agent}{c.figure_id ? ` · ${c.figure_id}` : ""}{c.span_id ? ` · ${short(c.span_id, 6)}` : ""}</button>)}
        </div>
      )}
      <div className="tabs">
        {(["prompt", "output", "judgement"] as const).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t.toUpperCase()}</button>
        ))}
      </div>
      {tab === "prompt" && <PromptTab stage={stage} view={view} registry={registry} call={call} />}
      {tab === "output" && <OutputTab stage={stage} view={view} call={call} />}
      {tab === "judgement" && <JudgementTab stage={stage} view={view} onEvaluate={onEvaluate} evalBusy={evalBusy} />}
      <Collapsible open={q?.get("tech") === "1"} title={<span>Technical details · trace and spans <span className="muted">({view?.trace_ids?.length ?? (view?.trace_id ? 1 : 0)} traces)</span></span>}>
        <div className="kv"><span>Trace IDs</span><code>{(view?.trace_ids ?? [view?.trace_id]).filter(Boolean).join(", ") || "–"}</code></div>
        <h4>Timeline</h4>
        <Timeline stage={stage} spans={spans} callSpanIds={new Set(calls.map((c: any) => c.span_id ?? c.span_link?.span_id).filter(Boolean))} />
        <h4>Spans of this stage</h4>
        <Spans stage={stage} spans={spans} />
        {call?.attempts && <><h4>Attempts</h4><Pre text={JSON.stringify(call.attempts, null, 1)} /></>}
      </Collapsible>
    </aside>
  );
}
