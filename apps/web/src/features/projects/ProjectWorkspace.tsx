"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  advanceWorkflow,
  approveFinalDraft,
  approveSpecification,
  generateSpecification,
  getProgress,
  listRuns,
  reviewAnalysis,
  planClaims,
  runExtraction,
  type AnalysisReviewPayload,
  type ProjectSummary,
  type RunRecord,
  type WorkflowCheckpoint,
} from "@/lib/api";
import { Icon } from "@/features/shell/Icon";
import { Shell, type ShellProps } from "@/features/shell/Shell";
import { StepList } from "@/features/shell/StepList";
import { AnalysisStep, hasEdits } from "./AnalysisStep";
import { ClaimsStep } from "./ClaimsStep";
import { Progress } from "./Progress";
import { SearchSettings } from "./SearchSettings";
import { NODES, nextJob, nodeStatuses, type FlowData } from "./flow";
import { errorText, pauseText, staleSummary } from "./labels";
import { NodeHead, NodeInspector, StepDetails, type Rerun } from "./NodeInspector";
import { Overview } from "./Overview";
import { RunLog } from "./RunLog";
import { SourcesStep } from "./SourcesStep";
import { SpecificationStep } from "./SpecificationStep";
import { TermsStep, writeMissingDefinitions } from "./TermsStep";
import { loadWorkspace, stepStates } from "./workspaceData";
import { Notice, type RunAction } from "./WorkspacePanels";

interface Loaded extends FlowData {
  runs: RunRecord[];
  recording: boolean;
}

async function loadAll(key: string, token?: string): Promise<Loaded> {
  const [d, { runs, recording }] = await Promise.all([
    loadWorkspace(key, token),
    listRuns(key, token),
  ]);
  return { d, artifacts: d.artifacts, runs, recording };
}

const turnOf = (loaded: Loaded) => {
  const statuses = nodeStatuses(loaded, loaded.runs);
  return NODES.find((n) => statuses[n.id] === "turn")?.id ?? "final_expert_review";
};

export function ProjectWorkspace({
  project,
  shell,
  startAt,
  problem,
  token,
}: {
  project: ProjectSummary;
  shell: ShellProps;
  startAt?: string;
  /** What stopped the work before this page opened. */
  problem?: string;
  token?: string;
}) {
  const key = project.project_key;
  const { view, onView, runtime } = shell;
  // Expert steps need the width; the others open with their details beside them.
  const [details, setDetails] = useState<boolean | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [selected, setSelected] = useState<string | null>(startAt ?? null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(problem ?? null);
  const [done, setDone] = useState<string | null>(null);
  const [paused, setPaused] = useState<WorkflowCheckpoint | null>(null);
  const [edits, setEdits] = useState<AnalysisReviewPayload>({});
  const working = useRef(false);

  const load = useCallback(async () => {
    const next = await loadAll(key, token);
    setLoaded(next);
    return next;
  }, [key, token]);

  useEffect(() => {
    let active = true;
    loadAll(key, token)
      .then((next) => {
        if (!active) return;
        setLoaded(next);
        setSelected((prev) => prev ?? turnOf(next));
      })
      .catch((e: unknown) => active && setError(errorText(e)));
    return () => {
      active = false;
    };
  }, [key, token]);

  // A reload does not stop the server; follow what is still running and show its result.
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    let followed = false;
    const look = async () => {
      if (!active || working.current) return;
      const now = await getProgress(key, token).catch(() => null);
      if (!active || working.current) return;
      if (now?.active) {
        followed = true;
        setBusy(true);
        timer = setTimeout(() => void look(), 2000);
      } else if (followed) {
        await load().catch((e: unknown) => setError(errorText(e)));
        setBusy(false);
      }
    };
    void look();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [key, token, load]);

  useEffect(() => {
    if (!done) return;
    const timer = setTimeout(() => setDone(null), 6000);
    return () => clearTimeout(timer);
  }, [done]);

  const run: RunAction = async (message, fn) => {
    if (working.current) return false;
    working.current = true;
    setBusy(true);
    setError(null);
    setDone(null);
    let ok = false;
    try {
      await fn();
      ok = true;
    } catch (e) {
      setError(errorText(e));
    }
    try {
      await load();
      if (ok) setDone(message);
    } catch (e) {
      setError(errorText(e));
    }
    working.current = false;
    setBusy(false);
    return ok;
  };

  /** Let the workflow run to the next point where it needs the expert. */
  const advance = async (options: { paraphrase?: boolean; acknowledge?: boolean } = {}) => {
    const checkpoint = await advanceWorkflow(
      key,
      {
        paraphrase_claims: Boolean(options.paraphrase),
        paraphrase_specification: Boolean(options.paraphrase),
        acknowledge_critic: Boolean(options.acknowledge),
      },
      token,
    );
    setPaused(pauseText(checkpoint.current_stage, undefined) ? checkpoint : null);
  };

  const go = (id: string) => {
    setSelected(id);
    setError(null);
    onView("flow");
    window.scrollTo({ top: 0 });
  };

  if (!loaded || !selected)
    return (
      <Shell {...shell}>
        <div className="page">
          {error ? <Notice tone="bad">{error}</Notice> : <p className="empty">Buluş açılıyor…</p>}
        </div>
      </Shell>
    );

  const { d: data, runs } = loaded;
  const statuses = nodeStatuses(loaded, runs);
  const turn = NODES.find((n) => statuses[n.id] === "turn");
  const node = NODES.find((n) => n.id === selected) ?? NODES[0];
  // Before the first claims exist there is nothing that a change could have outdated.
  const stale =
    stepStates(data).analysis === "done" && data.draft
      ? staleSummary(data.staleKeys, data.analysis?.snapshot.elements ?? [])
      : [];
  const shared = { projectKey: key, token, data, busy, run };

  const showDetails = details ?? node.kind !== "you";
  const position = NODES.indexOf(node);
  const neighbours = [NODES[position - 1], NODES[position + 1]];
  const reruns: Record<string, Rerun> = {
    technical_extraction: {
      warning: "Unsurlar yeniden çıkarılır. Yeni bir analiz sürümü oluşur ve onayınız gerekir.",
      start: () =>
        void run("Unsurlar yeniden çıkarıldı", async () => {
          await runExtraction(key, token);
          await advance();
        }),
    },
    corporate_retrieval: {
      warning: "Bütün onaylı unsurlar kurumsal kayıtlarda yeniden aranır.",
      form: <SearchSettings projectKey={key} token={token} data={data} busy={busy} run={run} />,
    },
    element_definition: {
      warning: "Yazılamayan ya da dayanağı değişen tanımlar yeniden istenir; diğerleri korunur.",
      start: () => void run("Tanımlar yenilendi", () => writeMissingDefinitions(key, token)),
    },
    protection_strategy: {
      warning: "Belgeler yeniden okunur ve istem planı baştan yazılır. Onayınız gerekir.",
      start: () => void run("İstem planı yeniden yazıldı", () => planClaims(key, "", token)),
    },
    specification_generation: {
      warning: "Tarifname yeniden yazılır. Elle düzelttiğiniz bölümler korunur.",
      start: () =>
        void run("Tarifname yeniden yazıldı", () => generateSpecification(key, undefined, token)),
    },
  };

  const toasts = (
    <div className="toasts" aria-live="polite">
      {busy && <Progress projectKey={key} token={token} runs={runs} />}
      {error && !busy && (
        <Notice tone="bad" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}
      {done && !busy && (
        <Notice tone="ok" onClose={() => setDone(null)}>
          {done}
        </Notice>
      )}
    </div>
  );

  const steps = (
    <StepList
      statuses={statuses}
      current={view === "flow" ? node.id : null}
      phase={view === "flow" ? node.phase : (turn?.phase ?? "specification")}
      onOpen={go}
    />
  );
  if (view === "log")
    return (
      <Shell {...shell} steps={steps}>
        {toasts}
        <RunLog runs={runs} recording={loaded.recording} onOpen={go} />
      </Shell>
    );
  if (view !== "flow")
    return (
      <Shell {...shell} steps={steps}>
        {toasts}
        <Overview
          project={project}
          data={data}
          statuses={statuses}
          runs={runs}
          job={turn ? nextJob(data) : null}
          onOpen={go}
          onLog={() => onView("log")}
        />
      </Shell>
    );

  return (
    <Shell {...shell} steps={steps}>
      {toasts}
      <div
        className={showDetails ? "bench with-details" : "bench"}
        aria-busy={busy}
        data-phase={node.phase}
      >
        <div className="stage">
          <NodeHead node={node} status={statuses[node.id]}>
            <button
              type="button"
              className="details-toggle"
              aria-pressed={showDetails}
              onClick={() => setDetails(!showDetails)}
            >
              <Icon name="panel" size={16} />
              Ayrıntı
            </button>
          </NodeHead>
          <div className="messages" aria-live="polite">
            {turn && turn.id !== node.id && !busy && (
              <div className="turn">
                <span>
                  Sıradaki işiniz: <strong>{nextJob(data)}</strong>
                </span>
                <button type="button" onClick={() => go(turn.id)}>
                  Adıma git
                </button>
              </div>
            )}
            {paused && !busy && (
              <Notice tone="wait" onClose={() => setPaused(null)}>
                {pauseText(
                  paused.current_stage,
                  paused.state_payload.stage_notes?.[paused.current_stage],
                )}{" "}
                {paused.current_stage === "claim_critic" && (
                  <button
                    type="button"
                    className="link"
                    onClick={() =>
                      void run("Denetçi notları kabul edildi", () =>
                        advance({ acknowledge: true }),
                      ).then((ok) => ok && go("final_expert_review"))
                    }
                  >
                    Notları okudum, devam et
                  </button>
                )}
              </Notice>
            )}
            {stale.length > 0 && !busy && (
              <Notice tone="wait">
                <strong>Değişiklikten etkilenenler</strong>
                <ul className="stale">
                  {stale.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ul>
              </Notice>
            )}
          </div>

          {node.kind !== "you" ? (
            <NodeInspector
              key={node.id}
              node={node}
              status={statuses[node.id]}
              flow={loaded}
              runs={runs}
              runtime={runtime}
            />
          ) : (
            <div className="columns" key={node.id}>
              {node.id === "source_registration" && (
                <SourcesStep
                  {...shared}
                  onContinue={() =>
                    void run("Belgeler incelendi", () => advance()).then(
                      (ok) => ok && go("technical_extraction"),
                    )
                  }
                />
              )}
              {node.id === "expert_technical_review" && (
                <AnalysisStep
                  {...shared}
                  edits={edits}
                  onEdit={setEdits}
                  onNumber={() =>
                    void run("Numaralar verildi, tanımlar yenilendi", async () => {
                      await reviewAnalysis(key, {}, token);
                      await advance();
                    })
                  }
                  onApprove={() =>
                    void run("Teknik analiz onaylandı, kurumsal arama yapıldı", async () => {
                      if (data.analysis?.status !== "approved" || hasEdits(edits)) {
                        await reviewAnalysis(key, edits, token);
                        setEdits({});
                      }
                      await advance();
                    }).then((ok) => ok && go("corporate_retrieval"))
                  }
                />
              )}
              {node.id === "terminology_review" && (
                <TermsStep
                  {...shared}
                  onContinue={() =>
                    void run("Koruma seçenekleri hazırlandı", () => advance()).then(
                      (ok) => ok && go("protection_strategy_review"),
                    )
                  }
                />
              )}
              {(node.id === "protection_strategy_review" || node.id === "claims_review") && (
                <ClaimsStep
                  {...shared}
                  startWith={node.id === "claims_review" ? "claims" : "strategy"}
                  onAssembled={() => go("claims_review")}
                  onApprove={(paraphrase) =>
                    void run("İstemler onaylandı, tarifname yazıldı", async () => {
                      if (data.draft?.status !== "approved") await approveFinalDraft(key, token);
                      await advance({ paraphrase });
                    }).then((ok) => ok && go("final_expert_review"))
                  }
                />
              )}
              {node.id === "final_expert_review" && (
                <SpecificationStep
                  {...shared}
                  onApprove={() =>
                    void run("Tarifname onaylandı, taslak indirilebilir", async () => {
                      await approveSpecification(key, token);
                      await advance();
                    })
                  }
                />
              )}
            </div>
          )}
          <nav className="pager" aria-label="Komşu adımlar">
            {neighbours.map((n, i) =>
              n ? (
                <button key={n.id} type="button" onClick={() => go(n.id)}>
                  {!i && <Icon name="left" size={16} />}
                  <span>
                    <small>{i ? "Sonraki adım" : "Önceki adım"}</small>
                    {n.label}
                  </span>
                  {i > 0 && <Icon name="right" size={16} />}
                </button>
              ) : (
                <span key={i} />
              ),
            )}
          </nav>
        </div>
        {showDetails && (
          <StepDetails
            node={node}
            runs={runs}
            busy={busy}
            rerun={statuses[node.id] === "later" ? undefined : reruns[node.id]}
          />
        )}
      </div>
    </Shell>
  );
}
