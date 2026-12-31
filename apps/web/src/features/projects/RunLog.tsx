"use client";

import type { RunRecord } from "@/lib/api";
import { KIND_LABEL, NODES, callNode } from "./flow";
import { LlmCalls, duration } from "./NodeInspector";
import { Tag } from "./WorkspacePanels";

const ACTIONS: Array<[RegExp, string]> = [
  [/^POST sources/, "Belge yüklendi"],
  [/^PATCH sources/, "Belge rolü değişti"],
  [/advance$/, "Akış ilerletildi"],
  [/analysis\/review/, "Teknik analiz kaydedildi"],
  [/terminology/, "Terim kararı verildi"],
  [/retrieval/, "Kurumsal arama yapıldı"],
  [/strategy/, "Strateji onaylandı, istemler yazıldı"],
  [/claims\/approve/, "İstemler onaylandı"],
  [/expressions/, "İstem ifadesi seçildi"],
  [/claims\//, "İstem düzenlendi"],
  [/specification\/approve/, "Tarifname onaylandı"],
  [/specification\/sections/, "Tarifname bölümü düzenlendi"],
  [/specification/, "Tarifname yazıldı"],
  [/prior-art\/.*approve/, "Karşılaştırma onaylandı"],
  [/prior-art/, "Önceki teknik karşılaştırıldı"],
  [/visual/, "Şekil okundu"],
  [/promotions/, "Kurumsal hafıza değişti"],
];
export const actionName = (action: string) =>
  ACTIONS.find(([pattern]) => pattern.test(action))?.[1] ?? action;

export function RunLog({
  runs,
  recording,
  onOpen,
}: {
  runs: RunRecord[];
  recording: boolean;
  onOpen: (id: string) => void;
}) {
  const cost = runs.reduce(
    (sum, r) => sum + r.llm_calls.reduce((s, c) => s + (c.estimated_cost_usd ?? 0), 0),
    0,
  );
  const calls = runs.reduce((sum, r) => sum + r.llm_calls.length, 0);
  return (
    <div className="page">
      <header className="page-head">
        <h1>Çalışma kaydı</h1>
        <p>
          Her satır bir düğmeye basışınız. Açınca çalışan adımları, sürelerini ve modele ne
          sorulduğunu görürsünüz.
        </p>
      </header>
      {runs.length > 0 && (
        <ul className="tiles tiles-few">
          {[
            ["İşlem", runs.length],
            ["Model isteği", calls],
            ["Harcama", `$${cost.toFixed(3)}`],
          ].map(([label, value]) => (
            <li key={label}>
              <div>
                <span>{label}</span>
                <strong>{value}</strong>
              </div>
            </li>
          ))}
        </ul>
      )}
      <div className="card">
        {!recording && (
          <p className="empty">
            Kayıt kapalı. Sunucuyu PATENT_TRACING_ENABLED=1 ile başlatırsanız yeni işlemler burada
            görünür.
          </p>
        )}
        {recording && !runs.length && <p className="empty">Bu buluşta henüz kayıtlı işlem yok.</p>}
        <ol className="runs">
          {runs.map((r) => (
            <li key={r.run_id}>
              <details>
                <summary>
                  <time>{new Date(r.started_at).toLocaleTimeString("tr-TR")}</time>
                  <strong>{actionName(r.action)}</strong>
                  {r.status_code >= 400 && <Tag tone="bad">Reddedildi ({r.status_code})</Tag>}
                  <span>
                    {[
                      r.nodes.length && `${r.nodes.length} adım`,
                      r.llm_calls.length && `${r.llm_calls.length} model isteği`,
                      duration(r.duration_ms),
                    ]
                      .filter(Boolean)
                      .join(", ")}
                  </span>
                </summary>
                {r.nodes.length > 0 && (
                  <ul className="run-nodes">
                    {r.nodes.map((n, i) => {
                      const node = NODES.find((x) => x.id === n.stage);
                      const before = r.nodes.slice(0, i).reduce((t, x) => t + x.duration_ms, 0);
                      return (
                        <li key={i} data-phase={node?.phase}>
                          <button type="button" className="link" onClick={() => onOpen(n.stage)}>
                            {node?.label ?? n.stage}
                          </button>
                          <span className="kind">{node && KIND_LABEL[node.kind]}</span>
                          <span className="track">
                            <span
                              style={{
                                marginLeft: `${(before / r.duration_ms) * 100}%`,
                                width: `${Math.max(1, (n.duration_ms / r.duration_ms) * 100)}%`,
                              }}
                            />
                          </span>
                          <span className="figure-text">{duration(n.duration_ms)}</span>
                        </li>
                      );
                    })}
                  </ul>
                )}
                {r.llm_calls.length > 0 && (
                  <>
                    <h3>Model istekleri</h3>
                    <LlmCalls
                      calls={r.llm_calls.map((c) => ({
                        ...c,
                        model_id: `${NODES.find((x) => x.id === callNode(r, c))?.label ?? c.operation}, ${c.model_id}`,
                      }))}
                    />
                  </>
                )}
                {!r.nodes.length && !r.llm_calls.length && (
                  <p className="hint">Yalnızca sizin kararınız kaydedildi, başka adım çalışmadı.</p>
                )}
              </details>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
