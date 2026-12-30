"use client";

import { useState } from "react";
import type { Answer } from "@/lib/api";
import type { ClaimStyle, DraftState } from "@/lib/types";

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
  const independent = names.filter((name) => roles[name] !== "dependent");
  const fresh = names.filter((name) => roles[name] === "new");

  async function send() {
    setSending(true);
    await onAnswer({ step: "plan", answer: { independent, new: fresh, style } });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        Hangi unsur nerede savunulacak? Bu bir <strong>model önerisi</strong>, karar sizin. İstem 1’de ne kadar az unsur olursa koruma o kadar geniş olur.
      </p>
      <ul className="roles">
        {names.map((name) => (
          <li key={name}>
            <strong>{name}</strong>
            <div className="segments" role="radiogroup" aria-label={name}>
              {ROLES.map((role) => (
                <label key={role.key} className={roles[name] === role.key ? `segment on ${role.key}` : "segment"}>
                  <input type="radio" name={`role-${name}`} checked={roles[name] === role.key} onChange={() => setRoles((old) => ({ ...old, [name]: role.key }))} />
                  {role.label}
                </label>
              ))}
            </div>
          </li>
        ))}
      </ul>
      <fieldset className="styles">
        <legend>İstem kalıbı</legend>
        <label><input type="radio" name="style" checked={style === "characterized"} onChange={() => setStyle("characterized")} /> … içeren, … <strong>ile karakterize edilen</strong> bir sistem (1).</label>
        <label><input type="radio" name="style" checked={style === "two_part"} onChange={() => setStyle("two_part")} /> … içeren bir sistem (1) olup, <strong>özelliği;</strong> … içermesidir.</label>
      </fieldset>
      {fresh.length === 0 && <p className="problem">En az bir unsuru “İstem 1 · yeni” yapın.</p>}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || fresh.length === 0} onClick={() => void send()}>İstemleri kur</button>
      </footer>
    </section>
  );
}
