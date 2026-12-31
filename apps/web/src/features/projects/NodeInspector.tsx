"use client";

import { useState, type ReactNode } from "react";
import type { LlmCall, RunRecord, Runtime } from "@/lib/api";
import {
  KIND_LABEL,
  STATUS_LABEL,
  lastRun,
  type FlowData,
  type FlowNode,
  type Item,
  type NodeStatus,
} from "./flow";
import {
  NO_SAME_KIND,
  VERDICT,
  corporateSource,
  methodText,
  onlyOtherKinds,
  rationaleText,
} from "./labels";
import type { WorkspaceData } from "./workspaceData";
import { Icon } from "@/features/shell/Icon";
import { Notice, Tag } from "./WorkspacePanels";

export const duration = (ms: number) =>
  ms < 1000 ? `${Math.max(1, Math.round(ms))} ms` : `${(ms / 1000).toFixed(1)} sn`;

const FIRST = 6;

function ItemList({ items }: { items: Item[] }) {
  const [all, setAll] = useState(false);
  return (
    <>
      <ul className="items">
        {(all ? items : items.slice(0, FIRST)).map((item, i) => {
          // "Sensör (12)" shows its reference number the way a patent figure does.
          const numbered = /^(.*) \((\d+\w?)\)$/.exec(item.title);
          return (
            <li key={i} className={item.tone ? `item-${item.tone}` : undefined}>
              {numbered && <span className="numeral">{numbered[2]}</span>}
              <div>
                <span className="item-title">{numbered ? numbered[1] : item.title}</span>
                {item.detail && <p>{item.detail}</p>}
                {item.note && <small>{item.note}</small>}
              </div>
            </li>
          );
        })}
      </ul>
      {items.length > FIRST && (
        <button type="button" className="link" onClick={() => setAll(!all)}>
          {all ? "Daha az göster" : `${items.length - FIRST} tane daha göster`}
        </button>
      )}
    </>
  );
}

export function pretty(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

export function LlmCalls({ calls }: { calls: LlmCall[] }) {
  return (
    <ul className="calls">
      {calls.map((c, i) => (
        <li key={i}>
          <details>
            <summary>
              {i + 1}. istek, {c.model_id}
            </summary>
            <h4>Talimat</h4>
            <pre>{c.system_prompt}</pre>
            <h4>Gönderilen metin{c.image_count > 0 && ` ve ${c.image_count} görsel`}</h4>
            <pre>{c.user_prompt}</pre>
            <h4>Yanıt</h4>
            <pre>{c.response ? pretty(c.response) : c.sanitized_error_message}</pre>
          </details>
          <span className="call-facts">
            {c.status !== "ok" && <Tag tone="bad">Hata</Tag>}
            {duration(c.duration_ms)}, {c.token_usage.input_tokens + c.token_usage.output_tokens}{" "}
            token
            {c.estimated_cost_usd ? `, $${c.estimated_cost_usd.toFixed(4)}` : ""}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** A raw score with a bar that compares it only with the others in the same column. */
function Score({
  value,
  max,
  rank,
  digits = 2,
}: {
  value?: number | null;
  max: number;
  rank?: number | null;
  digits?: number;
}) {
  if (value == null) return <span className="empty">–</span>;
  return (
    <div className="score">
      <strong>{value.toFixed(digits)}</strong>
      {rank && <small>{rank}. sıra</small>}
      <span className="track">
        <span style={{ width: `${max > 0 ? Math.max(3, (value / max) * 100) : 0}%` }} />
      </span>
    </div>
  );
}

/** Every ranking that led to the order of the candidates, side by side. */
function SearchScores({ d }: { d: WorkspaceData }) {
  const [selected, setSelected] = useState(d.runs[0]?.element_id);
  const run = d.runs.find((r) => r.element_id === selected) ?? d.runs[0];
  if (!run) return <p className="card empty">Kurumsal kayıt bulunamadı.</p>;
  const top = (key: "lexical_score" | "dense_similarity" | "fused_score") =>
    Math.max(0, ...run.results.map((r) => r[key] ?? 0));
  const name = (id: string) =>
    d.analysis?.snapshot.elements.find((e) => e.element_id === id)?.canonical_name ?? id;
  return (
    <section className="card">
      <h2>Sıralama nasıl oluştu?</h2>
      <p className="hint">
        {methodText(run.method)}. RRF, iki sıralamadaki yerleri birleştirir; ham puanlar birbiriyle
        karşılaştırılmaz.
        {run.query_payload?.search_scope === "nearest" &&
          " Benzer patentlerden gelen aynı tür en fazla iki kayıt, puanı düşük olsa da başa alınır."}
      </p>
      <div className="chips" role="group" aria-label="Unsur">
        {d.runs.map((r) => (
          <button
            key={r.element_id}
            type="button"
            aria-pressed={r === run}
            onClick={() => setSelected(r.element_id)}
          >
            {name(r.element_id)}
          </button>
        ))}
      </div>
      {onlyOtherKinds(run.results) && <p className="hint">{NO_SAME_KIND}</p>}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Sıra</th>
              <th>Kurumsal kayıt</th>
              <th>Kelime (BM25)</th>
              <th>Anlam</th>
              <th>RRF</th>
              <th>Kelime karşılaştırması</th>
            </tr>
          </thead>
          <tbody>
            {run.results.map((r, i) => (
              <tr key={r.definition_id}>
                <td>
                  <span className="place">{i + 1}</span>
                </td>
                <td>
                  <strong>{r.suggested_term}</strong>
                  <p>{r.corporate_definition}</p>
                  <small>
                    {corporateSource(r.source_file_name, r.excel_row_number)}
                    {r.selected_patent_rank &&
                      `, buluşa en yakın ${r.selected_patent_rank}. patent`}
                  </small>
                </td>
                <td>
                  <Score value={r.lexical_score} rank={r.lexical_rank} max={top("lexical_score")} />
                </td>
                <td>
                  <Score
                    value={r.dense_similarity}
                    rank={r.dense_rank}
                    max={top("dense_similarity")}
                  />
                </td>
                <td>
                  <Score value={r.fused_score} max={top("fused_score")} digits={4} />
                </td>
                <td>
                  <Tag tone={VERDICT[r.suitability_verdict]?.tone}>
                    {VERDICT[r.suitability_verdict]?.label ?? r.suitability_verdict}
                  </Tag>
                  <small>{rationaleText(r.suitability_rationale)}</small>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function NodeHead({
  node,
  status,
  children,
}: {
  node: FlowNode;
  status: NodeStatus;
  children?: ReactNode;
}) {
  return (
    <header className="node-head" data-phase={node.phase}>
      <span className="node-icon">
        <Icon name={node.kind} size={24} />
      </span>
      <div className="grow">
        <h1>{node.label}</h1>
        <p>{node.what}</p>
      </div>
      <span className={`pill is-${status}`}>
        <span className="dot" aria-hidden />
        {STATUS_LABEL[status]}
      </span>
      {children}
    </header>
  );
}

/** What stands behind a step: who does it, how, and what its last run took. */
export function StepDetails({
  node,
  runs,
  busy,
  rerun,
}: {
  node: FlowNode;
  runs: RunRecord[];
  busy: boolean;
  rerun?: Rerun;
}) {
  const last = lastRun(runs, node.id);
  const tokens = last?.calls.reduce(
    (n, c) => n + c.token_usage.input_tokens + c.token_usage.output_tokens,
    0,
  );
  const cost = last?.calls.reduce((n, c) => n + (c.estimated_cost_usd ?? 0), 0);
  return (
    <aside className="details" aria-label="Adım ayrıntısı">
      <h2>Adım ayrıntısı</h2>
      {node.how && <p>{node.how}</p>}
      <dl className="facts-list">
        <dt>Yapan</dt>
        <dd>{KIND_LABEL[node.kind]}</dd>
        <dt>Node</dt>
        <dd>{node.id === "claims_review" ? "Son onayın parçası" : <code>{node.id}</code>}</dd>
        {last && (
          <>
            <dt>Son çalışma</dt>
            <dd>{new Date(last.run.started_at).toLocaleString("tr-TR")}</dd>
          </>
        )}
        {last?.node && (
          <>
            <dt>Süre</dt>
            <dd>{duration(last.node.duration_ms)}</dd>
          </>
        )}
        {last && last.calls.length > 0 && (
          <>
            <dt>Model</dt>
            <dd>{last.calls[0].model_id}</dd>
            <dt>İstek ve token</dt>
            <dd>
              {last.calls.length} istek, {tokens} token
            </dd>
            <dt>Harcama</dt>
            <dd>${(cost ?? 0).toFixed(4)}</dd>
          </>
        )}
      </dl>
      {rerun && (
        <section className="rerun">
          <h3>Bu adımı yeniden dene</h3>
          <p>{rerun.warning}</p>
          {rerun.form ?? (
            <button type="button" disabled={busy} onClick={rerun.start}>
              <Icon name="redo" size={16} />
              Yeniden çalıştır
            </button>
          )}
        </section>
      )}
    </aside>
  );
}

/** How a step is run again: a button, or a form where the step has choices. */
export type Rerun = { warning: string; start?: () => void; form?: ReactNode };

type Tab = "io" | "scores" | "model" | "raw";

export function NodeInspector({
  node,
  status,
  flow,
  runs,
  runtime,
}: {
  node: FlowNode;
  status: NodeStatus;
  flow: FlowData;
  runs: RunRecord[];
  runtime: Runtime | null;
}) {
  const searched = node.id === "corporate_retrieval" && status !== "later";
  const [tab, setTab] = useState<Tab>(searched ? "scores" : "io");
  const last = lastRun(runs, node.id);
  const input = node.input?.(flow) ?? [];
  const output = status === "later" ? [] : (node.output?.(flow) ?? []);
  const empty =
    status === "later"
      ? "Bu adımın sırası henüz gelmedi."
      : status === "skipped"
        ? (node.nothing ?? "Bu buluşta bu adıma gerek olmadı.")
        : (node.nothing ?? "Bu adımın kayıtlı çıktısı yok.");
  const calls = last?.calls ?? [];
  const tabs: Array<{ id: Tab; label: string; count?: number }> = [
    ...(searched ? [{ id: "scores" as const, label: "Arama puanları" }] : []),
    { id: "io", label: "Girdi ve çıktı", count: output.length },
    ...(node.kind === "model" || calls.length > 0
      ? [{ id: "model" as const, label: "Model konuşması", count: calls.length }]
      : []),
    { id: "raw", label: "Ham veri" },
  ];
  return (
    <>
      {last?.node && ["failed", "error"].includes(last.node.status) && (
        <Notice tone="bad">{last.node.note}</Notice>
      )}
      <div className="tabs" role="tablist" aria-label="Adımın içeriği">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={t.id === tab}
            onClick={() => setTab(t.id)}
          >
            {t.label}
            {t.count ? <span>{t.count}</span> : null}
          </button>
        ))}
      </div>
      {tab === "scores" && <SearchScores d={flow.d} />}
      {tab === "io" && (
        <div className="io">
          <section className="card">
            <h2>Girdi</h2>
            {input.length ? <ItemList items={input} /> : <p className="empty">Henüz girdi yok.</p>}
          </section>
          <section className="card panel-out">
            <h2>Çıktı</h2>
            {output.length ? <ItemList items={output} /> : <p className="empty">{empty}</p>}
          </section>
        </div>
      )}
      {tab === "model" && (
        <section className="card">
          <h2>Modele ne soruldu, ne yanıt geldi?</h2>
          {calls.length > 0 ? (
            <LlmCalls calls={calls} />
          ) : (
            <p className="empty">
              {!last
                ? runtime?.run_recording === false
                  ? "Çalışma kaydı kapalı. Sunucuyu PATENT_TRACING_ENABLED=1 ile başlatın."
                  : "Bu adım henüz çalışmadı."
                : runtime?.semantic_agents_mode === "deterministic"
                  ? "Bu çalışmada dil modeline istek gitmedi; adımın kural tabanlı sürümü çalıştı. Gerçek modeli bağlayınca istek ve yanıt burada görünür."
                  : "Son çalışmada önceki sonuç kullanıldı, yeni istek gitmedi."}
            </p>
          )}
        </section>
      )}
      {tab === "raw" && (
        <section className="card">
          <h2>Ham veri</h2>
          <pre className="tall">{JSON.stringify({ girdi: input, cikti: output }, null, 2)}</pre>
        </section>
      )}
    </>
  );
}
