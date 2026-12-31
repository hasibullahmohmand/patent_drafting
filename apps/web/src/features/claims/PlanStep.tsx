"use client";

import { useState } from "react";
import type { Answer } from "@/lib/api";
import type { ClaimStyle, DraftState } from "@/lib/types";
import { reportLabel, reportRole } from "@/lib/research";

type Role = "known" | "new" | "dependent";
const ROLES: { key: Role; label: string }[] = [
  { key: "known", label: "İstem 1 · bilinen" },
  { key: "new", label: "İstem 1 · yeni" },
  { key: "dependent", label: "Bağımlı istem" },
];

export function PlanStep({ state, onAnswer }: { state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const names = [...new Set((state.definitions ?? []).map((item) => item.name))];
  const [roles, setRoles] = useState<Record<string, Role>>(() => Object.fromEntries(names.map((name) => [
    name, state.plan?.new.includes(name) ? "new" : state.plan?.independent.includes(name) ? "known" : "dependent"])));
  const [style, setStyle] = useState<ClaimStyle>(state.style ?? "characterized");
  const [sending, setSending] = useState(false);
  const [reason, setReason] = useState(state.plan_decision_reason ?? "");
  const proposal = state.general?.members?.length ? state.general : state.general_proposal;
  const members = proposal?.members ?? [];
  const [general, setGeneral] = useState({ use: members.length > 1, name: proposal?.name ?? "", text: proposal?.text ?? "" });
  const covered = general.use ? members : [];
  const role = (name: string): Role => (covered.includes(name) ? "dependent" : roles[name]);
  const independent = names.filter((name) => role(name) !== "dependent");
  const fresh = names.filter((name) => role(name) === "new");
  const defended = fresh.length > 0 || covered.length > 0;
  const overrides = [...fresh, ...covered].filter((name) => {
    const numbers = state.elements?.find((part) => part.name === name)?.report_numbers ?? [];
    return !!state.report?.length && !numbers.some((number) => {
      const feature = state.report?.find((item) => item.number === number);
      return feature && reportRole(feature) === "new";
    });
  }).filter((name, _, all) => !covered.includes(name) || covered.every((other) => all.includes(other)));

  async function send() {
    setSending(true);
    await onAnswer({ step: "plan", answer: { independent, new: fresh, style, decision_reason: reason.trim(), general: covered.length ? { name: general.name.trim(), text: general.text.trim(), members } : null } });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        Şimdi hangi unsurun <strong>korunacağına</strong> karar verin. {state.report?.length
          ? <>İlk seçimler araştırma raporundan geldi, isterseniz değiştirin.</>
          : <>İlk seçimler bir <strong>öneri</strong>, karar sizin.</>} İstem 1’de ne kadar az unsur olursa koruma o kadar geniş olur.
      </p>
      {state.report_review_note && <p className="warning">{state.report_review_note}</p>}
      {!!state.plan_warnings?.length && <details className="dropped"><summary>{state.plan_warnings.length} not: neden önerildi?</summary>
        {state.plan_warnings.map((warning) => <p key={warning} className="warning">{warning}</p>)}</details>}
      {!!state.report?.length && <details className="dropped report"><summary>Araştırma raporundaki {state.report.length} madde</summary>
        <ol>{state.report.map((item) => <li key={item.number}>{item.number}. {item.text} <span className="badge">{reportLabel(item)}</span></li>)}</ol></details>}
      {members.length > 1 && (
        <fieldset className="styles">
          <legend>İstem 1 için ortak ad</legend>
          <label><input type="checkbox" checked={general.use} onChange={(event) => setGeneral({ ...general, use: event.target.checked })} />{" "}
            Belgeye göre <strong>{members.join(", ")}</strong> birbirinin yerine geçebiliyor. İstem 1’e tek tek değil, ortak adla girsin; her biri bağımlı istem olsun.</label>
          {general.use && <>
            <label className="field"><span>Ortak ad</span><input value={general.name} maxLength={200} onChange={(event) => setGeneral({ ...general, name: event.target.value })} /></label>
            <label className="field"><span>Tanımı (ortak adla bitmeli)</span><textarea rows={2} value={general.text} maxLength={2000} onChange={(event) => setGeneral({ ...general, text: event.target.value })} /></label>
            <p className="small muted">Koruma genişler ama eski patentlere de yaklaşır. Kararı patent uzmanı vermeli.</p>
          </>}
        </fieldset>
      )}
      <div className="table-wrap"><table className="grid sheet">
        <thead><tr><th>No</th><th className="wide">Unsur</th>{!!state.report?.length && <th>Rapor maddesi</th>}{ROLES.map((role) => <th key={role.key}>{role.label}</th>)}</tr></thead>
        <tbody>{names.map((name, index) => {
          const items = (state.report ?? []).filter((item) => state.elements?.find((part) => part.name === name)?.report_numbers?.includes(item.number));
          return (
            <tr key={name} className={role(name) === "new" ? "picked" : ""}>
              <td className="number">{index + 1}</td>
              <td className="wide"><strong>{name}</strong></td>
              {!!state.report?.length && <td title={items.map((item) => `${item.number}. ${item.text} (${reportLabel(item)})`).join("\n")}>{items.map((item) => item.number).join(", ")}</td>}
              {ROLES.map((item) => (
                <td key={item.key} className={`pick ${role(name) === item.key ? "on" : ""}`}>
                  <label><input type="radio" name={`role-${name}`} aria-label={`${name}: ${item.label}`} checked={role(name) === item.key} disabled={covered.includes(name)}
                    onChange={() => setRoles((old) => ({ ...old, [name]: item.key }))} /></label>
                </td>
              ))}
            </tr>
          );
        })}</tbody>
      </table></div>
      <fieldset className="styles">
        <legend>İstem kalıbı</legend>
        <label><input type="radio" name="style" checked={style === "characterized"} onChange={() => setStyle("characterized")} /> … içeren, … <strong>ile karakterize edilen</strong> bir sistem (1).</label>
        <label><input type="radio" name="style" checked={style === "two_part"} onChange={() => setStyle("two_part")} /> … içeren bir sistem (1) olup, <strong>özelliği;</strong> … içermesidir.</label>
      </fieldset>
      {!defended && <p className="problem">Savunulacak unsur belirlenmedi. Uzman kararı verilene kadar istemler kurulmayacak.</p>}
      {overrides.length > 0 && <label className="field">
        <span>Rapordan farklı veya raporda eşlenmemiş savunma tercihinizin gerekçesi: {overrides.join(", ")}</span>
        <textarea rows={3} value={reason} maxLength={2000} onChange={(event) => setReason(event.target.value)}
          placeholder="Uzman kararınızı ve dayanağını açıklayın. Raporun özgün kararı korunur." />
      </label>}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || !defended || (overrides.length > 0 && reason.trim().length < 10)} onClick={() => void send()}>İstemleri kur</button>
      </footer>
    </section>
  );
}
