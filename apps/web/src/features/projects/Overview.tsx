"use client";

import type { ProjectSummary, RunRecord } from "@/lib/api";
import { Icon, Ring } from "@/features/shell/Icon";
import { finishedCount } from "@/features/shell/StepList";
import { KIND_LABEL, NODES, PHASES, STATUS_LABEL, type Kind, type NodeStatus } from "./flow";
import { duration } from "./NodeInspector";
import { actionName } from "./RunLog";
import { termDecision, verifiedElements, type WorkspaceData } from "./workspaceData";

export const nodeTime = (runs: RunRecord[], id: string) =>
  runs.flatMap((r) => r.nodes).find((n) => n.stage === id)?.duration_ms;

const count = new Intl.NumberFormat("tr-TR");
const KINDS: Kind[] = ["you", "model", "search", "rule"];

/** The invention at a glance: how far it is, what it holds, and the whole workflow as a map. */
export function Overview({
  project,
  data,
  statuses,
  runs,
  job,
  onOpen,
  onLog,
}: {
  project: ProjectSummary;
  data: WorkspaceData;
  statuses: Record<string, NodeStatus>;
  runs: RunRecord[];
  job: string | null;
  onOpen: (id: string) => void;
  onLog: () => void;
}) {
  const turn = NODES.find((n) => statuses[n.id] === "turn");
  const calls = runs.flatMap((r) => r.llm_calls);
  const tokens = calls.reduce(
    (n, c) => n + c.token_usage.input_tokens + c.token_usage.output_tokens,
    0,
  );
  const cost = calls.reduce((n, c) => n + (c.estimated_cost_usd ?? 0), 0);
  const elements = verifiedElements(data);
  const approvedTerms = elements.filter(
    (e) => termDecision(data, e.element_id)?.status === "approved",
  ).length;
  const silent = (data.analysis?.snapshot.elements ?? []).filter(
    (e) => !e.technical_function,
  ).length;
  const issues = data.draft?.validation_summary.issues?.length ?? 0;
  const tiles = [
    { label: "Belge", value: data.sources.length, note: "yüklü", to: "source_registration" },
    {
      label: "Unsur",
      value: data.analysis?.snapshot.elements.length ?? 0,
      note: silent ? `${silent} tanesinin işlevi yok` : "bulundu",
      to: "expert_technical_review",
    },
    {
      label: "Terim",
      value: approvedTerms,
      note: elements.length ? `${elements.length} unsurdan onaylanan` : "henüz onaylı yok",
      to: "terminology_review",
    },
    {
      label: "İstem",
      value: data.draft?.claims.length ?? 0,
      note: data.draft ? (issues ? `${issues} kural uyarısı` : "kurallar temiz") : "yazılmadı",
      to: "claims_review",
    },
    {
      label: "Tarifname bölümü",
      value: data.specification?.sections.length ?? 0,
      note: data.specification ? "yazıldı" : "yazılmadı",
      to: "final_expert_review",
    },
    {
      label: "Model harcaması",
      value: `$${cost.toFixed(3)}`,
      note: `${count.format(calls.length)} istek, ${count.format(tokens)} token`,
    },
  ];
  const slowest = NODES.flatMap((n) => {
    const ms = nodeTime(runs, n.id);
    return ms === undefined ? [] : [{ node: n, ms }];
  })
    .sort((a, b) => b.ms - a.ms)
    .slice(0, 6);
  return (
    <div className="page">
      <header className="hero">
        <Ring value={finishedCount(NODES, statuses)} total={NODES.length} />
        <div className="grow">
          <p className="hero-key">
            {project.project_key}
            {project.technical_field && `, ${project.technical_field}`}
          </p>
          <h1>{project.title}</h1>
          <p>
            {turn ? (
              <>
                Sıradaki işiniz: <strong>{job}</strong>
              </>
            ) : (
              "Bütün adımlar tamamlandı. Tarifname Word olarak indirilebilir."
            )}
          </p>
        </div>
        <button
          type="button"
          className="primary big"
          onClick={() => onOpen(turn?.id ?? "final_expert_review")}
        >
          {turn ? "Devam et" : "Tarifnameyi aç"}
          <Icon name="right" size={16} />
        </button>
      </header>

      <ul className="tiles">
        {tiles.map((t) => (
          <li key={t.label}>
            {t.to ? (
              <button type="button" onClick={() => onOpen(t.to)}>
                <span>{t.label}</span>
                <strong>{t.value}</strong>
                <small>{t.note}</small>
              </button>
            ) : (
              <div>
                <span>{t.label}</span>
                <strong>{t.value}</strong>
                <small>{t.note}</small>
              </div>
            )}
          </li>
        ))}
      </ul>

      <section className="card">
        <div className="card-head">
          <h2>Akış haritası</h2>
          <ul className="legend">
            {KINDS.map((k) => (
              <li key={k}>
                <Icon name={k} size={15} /> {KIND_LABEL[k]}
              </li>
            ))}
          </ul>
        </div>
        <div className="map">
          {PHASES.map((phase) => (
            <section key={phase.id} data-phase={phase.id}>
              <h3>
                {phase.label}
                <span>
                  {finishedCount(phase.nodes, statuses)}/{phase.nodes.length}
                </span>
              </h3>
              <progress value={finishedCount(phase.nodes, statuses)} max={phase.nodes.length} />
              <ol>
                {phase.nodes.map((n) => {
                  const status = statuses[n.id];
                  const time = nodeTime(runs, n.id);
                  return (
                    <li key={n.id} className={`is-${status}`}>
                      <button type="button" title={n.what} onClick={() => onOpen(n.id)}>
                        <span className="node-icon">
                          <Icon name={n.kind} size={16} />
                        </span>
                        <span className="grow">
                          {n.label}
                          <small>
                            {status === "done" && time !== undefined
                              ? duration(time)
                              : STATUS_LABEL[status]}
                          </small>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            </section>
          ))}
        </div>
      </section>

      {runs.length > 0 && (
        <div className="split">
          <section className="card">
            <h2>En uzun süren adımlar</h2>
            <ul className="bars">
              {slowest.map(({ node, ms }) => (
                <li key={node.id} data-phase={node.phase}>
                  <button type="button" className="link" onClick={() => onOpen(node.id)}>
                    {node.label}
                  </button>
                  <span className="track">
                    <span style={{ width: `${(ms / slowest[0].ms) * 100}%` }} />
                  </span>
                  <span className="figure-text">{duration(ms)}</span>
                </li>
              ))}
            </ul>
          </section>
          <section className="card">
            <div className="card-head">
              <h2>Son işlemler</h2>
              <button type="button" className="link" onClick={onLog}>
                Hepsini gör
              </button>
            </div>
            <ul className="recent">
              {runs.slice(0, 6).map((r) => (
                <li key={r.run_id}>
                  <time>{new Date(r.started_at).toLocaleTimeString("tr-TR")}</time>
                  <span className="grow">{actionName(r.action)}</span>
                  <span className="figure-text">{duration(r.duration_ms)}</span>
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}
    </div>
  );
}
