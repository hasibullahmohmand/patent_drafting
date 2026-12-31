"use client";
import React, { useEffect, useState } from "react";
import { DefinitionSelectionForm, ElementApprovalForm, GroundingResolutionForm } from "./ReviewForms";
import { SpanExplorer } from "./SpanExplorer";
import { StepPanel } from "./StepPanels";
import { Badge, ErrorBox, Kpi, Status } from "./ui";

const STAGE_NODE: Record<string, string> = {
  element_approval: "element_approval", definition_selection: "definition_selection", definition_grounding: "definition_grounding_gate",
};

export function WorkflowView({ view, spansPath, onResume, busy, resumeError }: {
  view: any; spansPath: string; onResume?: (d: any) => void; busy?: boolean; resumeError?: string | null;
}) {
  const pendingNode = view.pending ? STAGE_NODE[view.pending.stage] : null;
  const firstDone = [...view.steps].reverse().find((s: any) => s.status === "done")?.node ?? view.steps[0].node;
  const [sel, setSel] = useState<string>(pendingNode ?? (view.mode === "live" ? firstDone : "invention_analysis"));
  const [tab, setTab] = useState("workflow");
  useEffect(() => { if (pendingNode) setSel(pendingNode); }, [pendingNode]);
  useEffect(() => {  // ?step=<node>&tab=<tab> deep links (presentation)
    const q = new URLSearchParams(window.location.search);
    if (q.get("step") && !pendingNode) setSel(q.get("step")!);
    if (q.get("tab")) setTab(q.get("tab")!);
  }, []);
  const replay = view.mode !== "live";
  const t = view.tokens ?? {};
  const final = view.state?.final;
  const rc = view.grounding_recheck;
  const recheckFailed = rc && [...(rc.claims_final ?? []), ...(rc.definitions ?? [])].some((r: any) => !r.passed);
  const finalStatus = final ? (final.status ?? (rc ? (recheckFailed ? "needs_review_offline_recheck" : "passed_offline_recheck") : "status_not_recorded")) : null;
  return (
    <div>
      <div className={`banner ${replay ? "replay" : "live"}`}>{view.label}</div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>{view.state?.title ?? view.case_id}</h1>
          <span className="muted">{view.case_id} · {view.run_id} · model {view.model_id}</span> <Status s={view.status} />{" "}
          {finalStatus && <Status s={finalStatus} />}
        </div>
      </div>
      <ErrorBox error={view.error} />
      <div className="grid3" style={{ gridTemplateColumns: "repeat(6, 1fr)", margin: "12px 0" }}>
        <Kpi v={t.calls ?? 0} l="model calls" />
        <Kpi v={t.cache_hits ?? 0} l="cache hits (no API call)" />
        <Kpi v={(t.output_tokens ?? 0).toLocaleString()} l="output tokens" />
        <Kpi v={(t.reasoning_tokens ?? 0).toLocaleString()} l="of which reasoning" />
        <Kpi v={t.budget_retries ?? 0} l="budget retries" />
        <Kpi v={`$${t.cost_usd ?? 0}`} l="cost" />
      </div>
      <div className="tabs">
        {[["workflow", "Workflow"], ["traces", "Traces & spans"], ["raw", "Raw state"]].map(([k, l]) => (
          <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>
        ))}
      </div>
      {tab === "workflow" && (
        <div className="layout">
          <div className="panel stepper">
            {view.steps.map((s: any, i: number) => (
              <div key={s.node} className={`step ${sel === s.node ? "sel" : ""}`} onClick={() => setSel(s.node)}>
                <span><span className="n">{i + 1}</span>{s.label}</span>
                <Status s={s.status} />
              </div>
            ))}
          </div>
          <div className="panel">
            {pendingNode === sel && onResume ? (
              <>
                <ErrorBox error={resumeError} />
                {view.pending.stage === "element_approval" && <ElementApprovalForm pending={view.pending} onSubmit={onResume} busy={!!busy} />}
                {view.pending.stage === "definition_selection" && <DefinitionSelectionForm pending={view.pending} onSubmit={onResume} busy={!!busy} />}
                {view.pending.stage === "definition_grounding" && <GroundingResolutionForm pending={view.pending} onSubmit={onResume} busy={!!busy} />}
              </>
            ) : (
              <>
                <h2 style={{ marginTop: 0 }}>{view.steps.find((s: any) => s.node === sel)?.label} <Status s={view.steps.find((s: any) => s.node === sel)?.status} /></h2>
                {replay && ["element_approval", "definition_selection"].includes(sel) && (
                  <p className="muted">Saved replay: the recorded decision is shown read-only with its recorded reviewer label. Start a live session to review at this checkpoint.</p>
                )}
                <StepPanel node={sel} state={view.state ?? {}} view={view} />
              </>
            )}
          </div>
        </div>
      )}
      {tab === "traces" && <SpanExplorer key={`${spansPath}-${(view.trace_ids ?? []).length}`} path={spansPath} />}
      {tab === "raw" && <pre>{JSON.stringify(view.state, null, 1)}</pre>}
      {view.decisions?.length > 0 && (
        <div className="panel"><h3>Recorded review decisions</h3>
          {view.decisions.map((d: any, i: number) => <div key={i}><Badge kind="ok">{d.stage}</Badge> by <b>{d.reviewer}</b> <span className="muted">{new Date(d.time * 1000).toLocaleTimeString()}</span></div>)}
        </div>
      )}
    </div>
  );
}
