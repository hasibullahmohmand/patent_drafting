"use client";

import { useEffect, useState } from "react";
import { SpecificationText } from "@/components/SpecificationText";
import { api } from "@/lib/api";
import type { DraftState, History } from "@/lib/types";

const TABS = ["İstemler", "Tarifname", "Kontroller", "Sürümler"] as const;

export function DraftPanel({ id, state, version }: { id: string; state: DraftState; version: string }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("İstemler");
  const [history, setHistory] = useState<History>();
  useEffect(() => {
    if (tab === "Sürümler") api.history(id).then(setHistory, () => setHistory(undefined));
  }, [tab, id, version]);

  const claims = state.claims ?? [];
  const problems = state.problems ?? [];
  return (
    <aside className="draft" aria-label="Taslak">
      <div className="draft-head"><h2>Taslak</h2><span className="small muted">otomatik kaydedilir</span></div>
      <div className="tabs" role="tablist">
        {TABS.map((name) => (
          <button key={name} type="button" role="tab" aria-selected={tab === name} className={tab === name ? "tab on" : "tab"} onClick={() => setTab(name)}>
            {name}{name === "Kontroller" && problems.length > 0 ? ` (${problems.length})` : ""}
          </button>
        ))}
      </div>
      <div className="draft-body">
        {tab === "İstemler" && (claims.length ? claims.map((claim) => (
          <div key={claim.number} className="draft-card">
            <h3>İstem {claim.number} · <span>{claim.depends_on ? `bağımlı → ${claim.depends_on}` : "bağımsız"}</span></h3>
            <p>{claim.text}</p>
          </div>
        )) : state.definitions?.length ? state.definitions.map((item) => (
          <div key={item.name} className="draft-card"><h3>{item.name}</h3><p>{item.text}</p></div>
        )) : <p className="muted">Onayladığınız tanımlar ve istemler burada görünecek.</p>)}
        {tab === "Tarifname" && (state.specification ? <SpecificationText sections={state.specification} /> : <p className="muted">İstemler onaylanınca yazılacak.</p>)}
        {tab === "Kontroller" && (!claims.length ? <p className="muted">İstemler kurulunca kontrol edilir.</p> : (
          <ul className="checks">
            {problems.length === 0 && <li className="ok">Terimler, numaralar ve bağlılıklar tutarlı</li>}
            {problems.map((problem) => <li key={problem} className="bad">{problem}</li>)}
            <li className="info">Kapsam ve patentlenebilirlik kararı uzmana aittir</li>
          </ul>
        ))}
        {tab === "Sürümler" && (
          history?.definitions.length || history?.claims.length ? (
            <>
              {history.claims.map((item) => (
                <details key={item.version} className="draft-card"><summary>İstem takımı, sürüm {item.version}</summary>
                  {item.claims.map((claim) => <p key={claim.number}>{claim.number}. {claim.text}</p>)}</details>
              ))}
              {history.definitions.map((item) => (
                <div key={`${item.element_name}-${item.version}`} className="draft-card">
                  <h3>{item.element_name} · <span>sürüm {item.version}</span></h3><p>{item.text}</p>
                  <p className="small muted">{item.unchanged ? "Öneri aynen kabul edildi" : "Uzman değiştirdi"} · {new Date(item.approved_at).toLocaleString("tr-TR")}</p>
                </div>
              ))}
            </>
          ) : <p className="muted">Henüz onaylı sürüm yok.</p>
        )}
      </div>
      {claims.length > 0 && <a className="secondary wide" href={api.wordUrl(id)}>Word olarak indir</a>}
    </aside>
  );
}
