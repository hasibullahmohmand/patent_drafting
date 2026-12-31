"use client";

import { Fragment, useEffect, useState } from "react";
import { api, type Answer } from "@/lib/api";
import type { DraftState, Part, Role, TermStatus } from "@/lib/types";
import { reportLabel, reportRole } from "@/lib/research";

const VERDICT: Record<Role, string> = { new: "yeni", dependent: "yeni, buluş basamağı yok", known: "bilinen", "": "" };

interface Row extends Part {
  kept: boolean;
}

function firstRows(state: DraftState, revision: boolean): Row[] {
  if (revision) return (state.revised ?? []).map((part) => ({ ...part, kept: !state.revised_left_out?.[part.name] }));
  const approved = new Map((state.elements ?? []).map((part) => [part.text_name || part.name, part])); // the expert may have changed the name
  const found = state.candidates ?? [];
  const known = new Set(found.map((part) => part.text_name || part.name));
  return [
    ...found.map((part) => ({ ...part, ...approved.get(part.text_name || part.name), kept: approved.size === 0 ? !state.left_out?.[part.name] : approved.has(part.text_name || part.name) })),
    ...[...approved.values()].filter((part) => !known.has(part.text_name || part.name)).map((part) => ({ ...part, kept: true })),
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
      {term.patents > 0 ? <span className="badge good">{term.patents} patentte var</span> : <span className="badge" title="Bu ad eski patentlerde geçmiyor. Parçayı çıkarmak için bir sebep değildir, yeni parçalar genellikle böyledir.">Yeni ad</span>}
      {term.patents < 3 && term.alternatives.slice(0, 2).map((other) => (
        <button key={other.name} type="button" className="link small" title="Bu adı kullan" onClick={() => onRename(other.name)}>
          {other.name} mi? ({other.patents})
        </button>
      ))}
    </>
  );
}

interface Props {
  id: string;
  state: DraftState;
  revision?: boolean; // the second time, with the answers of the inventor
  onAnswer: (answer: Answer) => Promise<void>;
}

export function PartsStep({ id, state, revision = false, onAnswer }: Props) {
  const [rows, setRows] = useState(() => firstRows(state, revision));
  const found = (revision ? state.revised : state.candidates) ?? [];
  const fromReport = found.filter((part) => part.report_numbers?.length).length;
  const hasReport = !!state.report?.length;
  const renamed = revision ? 0 : found.filter((part) => part.text_name).length;
  const leftOut = (revision ? state.revised_left_out : state.left_out) ?? {};
  const inText = (index: number) => found[index]?.text_name || found[index]?.name || "";
  const changed = new Set(revision ? state.changed : []);
  const before = new Map((state.elements ?? []).map((part) => [part.name, part]));
  const [open, setOpen] = useState(-1); // the row that shows its source, only one at a time
  const [sending, setSending] = useState(false);
  const [terms, setTerms] = useState<Record<string, TermStatus>>({});

  useEffect(() => {  // only a help for the expert, so an error here does not stop the work
    api.terms(id).then((list) => setTerms(Object.fromEntries(list.map((term) => [term.name, term]))), () => undefined);
  }, [id]);

  const change = (index: number, values: Partial<Row>) =>
    setRows((old) => old.map((row, i) => (i === index ? { ...row, ...values } : row)));
  const add = (name: string) => setRows((old) => [...old, { name, function: "", relations: [], evidence: "", kept: true }]);

  /** The verdict of the report follows the elements that the expert connects with the part. */
  function link(row: Row, number: number, on: boolean): Partial<Row> {
    const numbers = [...(row.report_numbers ?? []).filter((other) => other !== number), ...(on ? [number] : [])].sort((x, y) => x - y);
    const verdicts = (state.report ?? []).filter((item) => numbers.includes(item.number)).map(reportRole);
    if (row.role && verdicts.includes(row.role)) return { report_numbers: numbers };
    const added = (state.report ?? []).find((item) => item.number === number);
    return { report_numbers: numbers, role: on && added ? reportRole(added) : "" };
  }

  const kept = rows.filter((row) => row.kept && row.name.trim());
  const names = kept.map((row) => row.name.trim().toLocaleLowerCase("tr"));
  const repeated = names.find((name, index) => names.indexOf(name) !== index);
  const dropped = (state.dropped ?? []).filter((name) => !rows.some((row) => row.name === name));

  async function send() {
    setSending(true);
    await onAnswer({
      step: revision ? "revision" : "parts",
      answer: rows.map((row, index) => ({ row, index })).filter(({ row }) => row.kept && row.name.trim()).map(({ row, index }) => ({
        name: row.name.trim(), text_name: inText(index) !== row.name.trim() ? inText(index) : "", function: row.function, relations: row.relations, evidence: row.evidence, role: row.role ?? "", report_numbers: row.report_numbers ?? [] })),
    });
    setSending(false);
  }

  return (
    <section>
      {revision ? (
        <p className="says">
          Buluşçunun cevaplarına göre <strong>{changed.size} unsur</strong> değişti. Değişenler işaretli. Eski ve yeni bilgiyi karşılaştırın, gerekiyorsa düzeltin.
          {Object.keys(leftOut).length > 0 && ` Gereksiz görünen ${Object.keys(leftOut).length} yeni unsurun işaretini kaldırdım.`}
        </p>
      ) : (
        <p className="says">
          {fromReport > 0
            ? <><strong>{found.length} unsur</strong> buldum ve rapor maddelerine bağladım. Doğruysa onaylayın. Neyin savunulacağına daha sonra <strong>İstem planı</strong> adımında karar vereceksiniz.{" "}</>
            : <>Metinde <strong>{found.length} unsur</strong> buldum. Doğruysa onaylayın, parça olmayanın işaretini kaldırın.{" "}</>}
          {(renamed > 0 || Object.keys(leftOut).length > 0) && <>Ben {[renamed > 0 && `${renamed} adı Türkçeleştirdim`, Object.keys(leftOut).length > 0 && `gereksiz görünen ${Object.keys(leftOut).length} satırın işaretini kaldırdım`].filter(Boolean).join(", ")}. Yanlışsa düzeltin.</>}
        </p>
      )}
      {!revision && (state.report?.length ?? 0) > 0 && (
        <details className="dropped report">
          <summary>Araştırma raporundaki {state.report?.length} unsur ve uzman kararı</summary>
          <ol>{state.report?.map((item) => (
            <li key={item.number}>{item.number}. {item.text} <span className="badge">{reportLabel(item)}</span>
              {!!item.combination?.length && <p className="small">{item.combination.join(", ")}. maddelerle birlikte değerlendirilmiş; parçalara ayrı yenilik kararı aktarılmaz.</p>}
              {item.verdict && <p className="quote">{item.verdict}</p>}
              {item.conflicts?.map((text, index) => <p key={index} className="warning">Çelişen değerlendirme: {text}</p>)}
            </li>
          ))}</ol>
        </details>
      )}
      {state.report_review_note && <p className="warning">{state.report_review_note}</p>}
      {!revision && (
        <p className="hint"><strong>Nasıl seçeceğim?</strong> Buluşun parçasıysa kalsın. Madde (yağ, hava), kavram ve aracın kendisi (hava aracı) çıksın.</p>
      )}
      {!revision && !!state.report_unclear?.length && (
        <p className="warning">Raporun {state.report_unclear.join(", ")}. maddesinde bu parçaların hiçbiri geçmiyor. Eksik parça varsa ekleyin.</p>
      )}
      <div className="table-wrap">
        <table className="grid sheet">
          <thead><tr><th><span className="sr-only">Seç</span></th><th>No</th><th>Unsur</th><th>Belgedeki adı</th><th className="wide">Ne yapıyor?</th>{hasReport && <th>Rapor</th>}<th>Not</th><th><span className="sr-only">Ayrıntı</span></th></tr></thead>
          <tbody>
            {rows.map((row, index) => {
              const name = found[index]?.name ?? "";
              const reason = row.kept ? "" : leftOut[name] ?? "";
              const news = !changed.has(name) ? "" : before.has(name) ? "Cevapla güncellendi" : "Yeni";
              const old = revision ? before.get(row.name)?.function : undefined;
              return (
                <Fragment key={index}>
                  <tr className={`${row.kept ? "" : "off"} ${changed.has(name) ? "changed" : ""}`}>
                    <td><input type="checkbox" aria-label={`${row.name || "Yeni unsur"} kullanılsın`} checked={row.kept} onChange={(e) => change(index, { kept: e.target.checked })} /></td>
                    <td className="number">{index + 1}</td>
                    <td><input aria-label="Unsur adı" value={row.name} title={row.name} onChange={(e) => change(index, { name: e.target.value })} /></td>
                    <td className="cut muted" title={inText(index)}>{inText(index) !== row.name.trim() ? inText(index) : ""}</td>
                    <td className="wide"><input aria-label={`${row.name} işlevi`} value={row.function} title={row.function} onChange={(e) => change(index, { function: e.target.value })} /></td>
                    {hasReport && <td className="cut">{row.report_numbers?.join(", ")}{row.role && <em className={row.role === "new" ? "new" : ""}> {row.role === "dependent" ? "bağımlı" : VERDICT[row.role]}</em>}</td>}
                    <td className="cut muted" title={reason || news}>{reason || news}</td>
                    <td><button type="button" className="link" aria-expanded={open === index} aria-label={`${row.name} ayrıntısı`} onClick={() => setOpen(open === index ? -1 : index)}>{open === index ? "Kapat" : "Ayrıntı"}</button></td>
                  </tr>
                  {open === index && (
                    <tr className="more"><td colSpan={hasReport ? 8 : 7}>
                      {reason && <p>{reason}</p>}
                      <textarea aria-label={`${row.name} işlevi, tamamı`} rows={1} value={row.function} onChange={(e) => change(index, { function: e.target.value })} />
                      {old !== undefined && old !== found[index]?.function && <p className="muted"><strong>Önceki:</strong> {old}</p>}
                      <p className="muted"><strong>Kaynağı:</strong> {row.evidence || "Uzman ekledi"}</p>
                      <div className="term"><Term term={terms[row.name]} original={name} known={terms}
                        onRename={(other) => change(index, { name: other, relations: row.relations.length ? row.relations : [row.evidence] })} /></div>
                      {hasReport && <fieldset>
                        <legend>İlgili rapor maddeleri</legend>
                        {state.report?.map((item) => (
                          <label key={item.number} className="check"><input type="checkbox" checked={(row.report_numbers ?? []).includes(item.number)}
                            onChange={(e) => change(index, link(row, item.number, e.target.checked))} /> {item.number}. {item.text.slice(0, 90)}</label>
                        ))}
                      </fieldset>}
                    </td></tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <button type="button" className="secondary" onClick={() => add("")}>+ Unsur ekle</button>
      {dropped.length > 0 && (
        <details className="dropped">
          <summary>Elenen {dropped.length} ad (başka bir unsurla aynı olan, metinde bulunamayan, madde veya araç adı)</summary>
          <div className="chips">{dropped.map((name) => <button key={name} type="button" className="chip" onClick={() => add(name)}>+ {name}</button>)}</div>
        </details>
      )}
      {repeated && <p className="problem">“{repeated}” iki kez yazılmış.</p>}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || kept.length === 0 || !!repeated} onClick={() => void send()}>
          {kept.length} unsuru onayla, {revision ? "benzer patentleri bul" : "ek soruları hazırla"}
        </button>
      </footer>
    </section>
  );
}
