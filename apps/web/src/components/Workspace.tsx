"use client";
// Single sequential research workspace: left = stage navigation, center = stage inputs/outputs, right = Agent Inspector.
// A run is either a LIVE session (real LangGraph workflow with checkpoints, persisted locally) or a SAVED REPLAY of
// recorded outputs. URL: /?session=<id>&stage=<stage>  or  /?run=<run_id>&case=<case_id>&stage=<stage>
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { apiGet, apiPost, enc } from "@/lib/api";
import { STAGES, STATUS_LABEL, stageStatus } from "@/lib/stages";
import { Inspector } from "./Inspector";
import * as V from "./StageViews";
import { Badge, ErrorBox } from "./ui";
import { UploadPanel } from "./UploadPanel";

export function Workspace() {
  const router = useRouter();
  const sp = useSearchParams();
  const sessionId = sp.get("session");
  const runId = sp.get("run");
  const caseId = sp.get("case");
  const stageId = sp.get("stage") ?? (sessionId || runId ? "extraction" : "upload");
  const stage = STAGES.find((s) => s.id === stageId) ?? STAGES[0];

  const [view, setView] = useState<any>(null);
  const [spans, setSpans] = useState<any[]>([]);
  const [registry, setRegistry] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [runs, setRuns] = useState<any[]>([]);
  const [sessions, setSessions] = useState<any[]>([]);
  const [experiments, setExperiments] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [inspOpen, setInspOpen] = useState(true);
  const uploading = stage.id === "upload" && !view; // new run: the inspector is hidden during document upload

  const go = useCallback((params: Record<string, string | null>) => {
    const q = new URLSearchParams();
    const merged = { session: sessionId, run: runId, case: caseId, stage: stageId, ...params };
    Object.entries(merged).forEach(([k, v]) => v && q.set(k, v));
    router.push(`/?${q.toString()}`);
  }, [router, sessionId, runId, caseId, stageId]);

  useEffect(() => {
    apiGet("/api/inspector/registry").then(setRegistry).catch(() => {});
    apiGet("/api/health").then(setHealth).catch((e) => setErr(`API not reachable: ${e.message}`));
    apiGet("/api/runs").then(setRuns).catch(() => {});
    apiGet("/api/sessions").then(setSessions).catch(() => {});
    apiGet("/api/experiments").then(setExperiments).catch(() => {});
  }, []);

  const load = useCallback(async () => {
    try {
      if (sessionId) {
        const v = await apiGet(`/api/sessions/${sessionId}`);
        setView(v);
        apiGet(`/api/sessions/${sessionId}/spans`).then((s) => setSpans(s.spans ?? [])).catch(() => {});
        return v;
      }
      if (runId && caseId) {
        const v = await apiGet(`/api/runs/${enc(runId)}/cases/${enc(caseId)}`);
        setView(v);
        apiGet(`/api/runs/${enc(runId)}/cases/${enc(caseId)}/spans`).then((s) => setSpans(s.spans ?? [])).catch(() => {});
        return v;
      }
      setView(null); setSpans([]);
    } catch (e: any) { setErr(e.message); }
    return null;
  }, [sessionId, runId, caseId]);

  useEffect(() => { setErr(null); load(); }, [load]);
  // poll while a live session runs or an evaluation is in progress
  useEffect(() => {
    if (!view) return;
    const active = view.status === "running" || view.status === "starting" || view.evaluation?.status === "running";
    if (!active) return;
    const t = setInterval(load, 2500);
    return () => clearInterval(t);
  }, [view, load]);

  const start = async (req: any) => {
    setBusy(true); setErr(null);
    try { const v = await apiPost("/api/sessions", req); router.push(`/?session=${v.session_id}&stage=extraction`); }
    catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  const resume = async (decision: any) => {
    if (!sessionId) return;
    setBusy(true); setErr(null);
    try { setView(await apiPost(`/api/sessions/${sessionId}/resume`, { decision })); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  const cont = async () => {
    setBusy(true);
    try { setView(await apiPost(`/api/sessions/${sessionId}/continue`, {})); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  const evaluate = async (judge: string) => {
    setBusy(true); setErr(null);
    try {
      await apiPost("/api/evaluations", sessionId ? { source: "session", run_id: sessionId, judge_model: judge } : { source: "run", run_id: runId, case_id: caseId, judge_model: judge });
      await load();
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };

  const statuses = useMemo(() => Object.fromEntries(STAGES.map((s) => [s.id, stageStatus(s, view)])), [view]);
  const pendingStage = view?.pending?.stage;

  const center = () => {
    switch (stage.id) {
      case "upload": return view ? <V.UploadStage view={view} onStart={start} busy={busy} health={health} /> : <UploadPanel onStart={start} busy={busy} health={health} />;
      case "processing": return <V.ProcessingStage view={view} />;
      case "analysis": return <V.AnalysisStage view={view} />;
      case "extraction": return <V.ExtractionStage view={view} />;
      case "retrieval": return <V.RetrievalStage view={view} />;
      case "approval": return <V.ApprovalStage view={view} onResume={resume} busy={busy} />;
      case "knowledge": return <V.KnowledgeStage view={view} />;
      case "definitions": return <V.DefinitionsStage view={view} onResume={resume} busy={busy} />;
      case "claims": return <V.ClaimsStage view={view} />;
      case "specification": return <V.SpecificationStage view={view} />;
      case "critic": return <V.CriticStage view={view} />;
      default: return <V.EvaluationStage view={view} experiments={experiments} onGoto={(st) => go({ stage: st })} />;
    }
  };

  return (
    <div className="ws">
      <header className="ws-head">
        <span className="brand">ARIES · Patent drafting research workspace</span>
        <select value={sessionId ? `s:${sessionId}` : runId ? `r:${runId}|${caseId}` : ""} onChange={(e) => {
          const v = e.target.value;
          if (!v) router.push("/?stage=upload");
          else if (v.startsWith("s:")) router.push(`/?session=${v.slice(2)}&stage=${stageId === "upload" ? "extraction" : stageId}`);
          else { const [r, c] = v.slice(2).split("|"); router.push(`/?run=${enc(r)}&case=${enc(c)}&stage=${stageId === "upload" ? "extraction" : stageId}`); }
        }}>
          <option value="">New run…</option>
          <optgroup label="Live sessions (persisted)">
            {sessions.map((s) => <option key={s.session_id} value={`s:${s.session_id}`}>{s.session_id} · {s.case_id} · {s.status}</option>)}
          </optgroup>
          <optgroup label="Saved replays (recorded outputs)">
            {runs.filter((r) => r.mode === "saved_replay").flatMap((r) => r.cases.map((c: any) => (
              <option key={r.run_id + c.case_id} value={`r:${r.run_id}|${c.case_id}`}>{r.run_id} · {c.case_id}</option>)))}
          </optgroup>
        </select>
        {view && (view.mode === "live" ? <Badge kind="ok">LIVE · {view.status}</Badge> : <Badge kind="replay">SAVED REPLAY · no model calls</Badge>)}
        {view?.model_id && <code className="hdr-code">{view.model_id}</code>}
        {view?.restored_after_restart && <Badge kind="accent">restored from local checkpoint</Badge>}
        {(view?.status === "interrupted" || view?.status === "failed") && view?.mode === "live" && <button className="primary" disabled={busy} onClick={cont}>Continue from last checkpoint</button>}
        <span className="spacer" />
        {health && <span className="muted">API ok · external calls {health.external_calls_enabled ? "enabled" : "disabled"} · no hosted tracing</span>}
      </header>
      <div className={`ws-body ${uploading ? "no-insp" : inspOpen ? "" : "insp-closed"}`}>
        <nav className="ws-nav">
          {STAGES.map((s, i) => {
            const st = statuses[s.id];
            return (
              <div key={s.id} className={`nstep ${s.id === stage.id ? "sel" : ""} st-${st}`} onClick={() => go({ stage: s.id })}>
                <span className="num">{i + 1}</span>
                <span className="lbl">{s.label}</span>
                <span className={`dot ${st}`} title={STATUS_LABEL[st] ?? st} />
                <div className="sub">{STATUS_LABEL[st] ?? st}{pendingStage && s.nodes.some((n) => n.startsWith(pendingStage.split("_")[0])) && st === "awaiting_review" ? " ← your decision" : ""}</div>
              </div>
            );
          })}
          <div className="nav-foot muted">Decisions at checkpoints are recorded with the reviewer name entered. Automatic policies are labelled “not human-reviewed”.</div>
        </nav>
        <main className="ws-center">
          <ErrorBox error={err ?? (view?.status === "failed" ? view.error : null)} />
          {view?.label && <div className={`banner ${view.mode === "live" ? "live" : "replay"}`}>{view.label}</div>}
          {view?.status === "running" && <div className="banner live">Running… the view refreshes automatically.</div>}
          {view?.status === "read_only_no_checkpoint" && <div className="banner warn">{view.error}</div>}
          {center()}
          <div className="stage-nav-buttons">
            {STAGES.findIndex((s) => s.id === stage.id) > 0 && <button onClick={() => go({ stage: STAGES[STAGES.findIndex((s) => s.id === stage.id) - 1].id })}>← previous stage</button>}
            {STAGES.findIndex((s) => s.id === stage.id) < STAGES.length - 1 && <button onClick={() => go({ stage: STAGES[STAGES.findIndex((s) => s.id === stage.id) + 1].id })}>next stage →</button>}
          </div>
        </main>
        {!uploading && <Inspector key={stage.id + (view?.run_id ?? "")} stage={stage} view={view} registry={registry} spans={spans} open={inspOpen} setOpen={setInspOpen}
          onEvaluate={view && view.state?.final ? evaluate : undefined} evalBusy={busy} />}
      </div>
    </div>
  );
}
