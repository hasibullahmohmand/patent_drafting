"use client";

import { useEffect, useState } from "react";
import { api, type Answer } from "@/lib/api";
import type { DraftState, Part, TermStatus } from "@/lib/types";

interface Row extends Part {
  kept: boolean;
}

function firstRows(state: DraftState): Row[] {
  const approved = new Map((state.elements ?? []).map((part) => [part.name, part]));
  const found = state.candidates ?? [];
  const known = new Set(found.map((part) => part.name));
  return [
    ...found.map((part) => ({ ...part, ...approved.get(part.name), kept: approved.size === 0 || approved.has(part.name) })),
    ...[...approved.values()].filter((part) => !known.has(part.name)).map((part) => ({ ...part, kept: true })),
  ];
}

/** "Elmaya elma": the same thing always gets the name that the company already uses. */
function Term({ term, original, known, onRename }: {
  term?: TermStatus; original?: string; known: Record<string, TermStatus>; onRename: (name: string) => void;
}) {
  if (!term) {
    const chosen = Object.values(known).flatMap((item) => item.name === original ? item.alternatives : []);
    return chosen.length ? <button type="button" className="link small" onClick={() => onRename(original ?? "")}>“{original}” adına dön</button> : <span className="small muted">—</span>;
  }
  return (
    <>
      {term.patents > 0 ? <span className="badge good">{term.patents} patentte var</span> : <span className="badge warn">Kurumsal kaynaksız</span>}
      {term.patents < 3 && term.alternatives.slice(0, 2).map((other) => (
        <button key={other.name} type="button" className="link small" title="Bu adı kullan" onClick={() => onRename(other.name)}>
          {other.name} mi? ({other.patents})
        </button>
      ))}
    </>
  );
}

export function PartsStep({ id, state, onAnswer }: { id: string; state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const [rows, setRows] = useState(() => firstRows(state));
  const [sending, setSending] = useState(false);
  const [terms, setTerms] = useState<Record<string, TermStatus>>({});

  useEffect(() => {  // only a help for the expert, so an error here does not stop the work
    api.terms(id).then((list) => setTerms(Object.fromEntries(list.map((term) => [term.name, term]))), () => undefined);
  }, [id]);

  const change = (index: number, values: Partial<Row>) =>
    setRows((old) => old.map((row, i) => (i === index ? { ...row, ...values } : row)));
  const add = (name: string) => setRows((old) => [...old, { name, function: "", relations: [], evidence: "", kept: true }]);

  const kept = rows.filter((row) => row.kept && row.name.trim());
  const names = kept.map((row) => row.name.trim().toLocaleLowerCase("tr"));
  const repeated = names.find((name, index) => names.indexOf(name) !== index);
  const dropped = (state.dropped ?? []).filter((name) => !rows.some((row) => row.name === name));

  async function send() {
    setSending(true);
    await onAnswer({
      step: "parts",
      answer: kept.map((row) => ({ name: row.name.trim(), function: row.function, relations: row.relations, evidence: row.evidence })),
    });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        Metinde <strong>{state.candidates?.length ?? 0} unsur</strong> buldum. Parça olmayanların işaretini kaldırın, eksikleri ekleyin.
        İşlevi yanlış yazılmışsa <strong>kanıt cümlesine</strong> bakıp düzeltin.
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th><span className="sr-only">Seç</span></th><th>Unsur</th><th>TUSAŞ’taki kullanımı</th><th>Ne yapıyor?</th><th>Kanıt cümlesi</th></tr></thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index} className={row.kept ? "" : "off"}>
                <td><input type="checkbox" aria-label={`${row.name || "Yeni unsur"} kullanılsın`} checked={row.kept} onChange={(e) => change(index, { kept: e.target.checked })} /></td>
                <td><input aria-label="Unsur adı" value={row.name} onChange={(e) => change(index, { name: e.target.value })} /></td>
                <td className="term"><Term term={terms[row.name]} original={state.candidates?.[index]?.name} known={terms}
                  onRename={(name) => change(index, { name, relations: row.relations.length ? row.relations : [row.evidence] })} /></td>
                <td><textarea aria-label={`${row.name} işlevi`} rows={2} value={row.function} onChange={(e) => change(index, { function: e.target.value })} /></td>
                <td className="evidence">{row.evidence || "Uzman ekledi"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button type="button" className="secondary" onClick={() => add("")}>+ Unsur ekle</button>
      {dropped.length > 0 && (
        <details className="dropped">
          <summary>Elenen {dropped.length} ad (birleşik okunan, metinde bulunamayan veya malzeme olan)</summary>
          <div className="chips">{dropped.map((name) => <button key={name} type="button" className="chip" onClick={() => add(name)}>+ {name}</button>)}</div>
        </details>
      )}
      {repeated && <p className="problem">“{repeated}” iki kez yazılmış.</p>}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || kept.length === 0 || !!repeated} onClick={() => void send()}>
          {kept.length} unsuru onayla, tanım öner
        </button>
      </footer>
    </section>
  );
}
