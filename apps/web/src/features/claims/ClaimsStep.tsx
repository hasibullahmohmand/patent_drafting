"use client";

import { useState } from "react";
import type { Answer } from "@/lib/api";
import type { DraftState } from "@/lib/types";

export function ClaimsStep({ state, onAnswer }: { state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const [claims, setClaims] = useState(state.claims ?? []);
  const [sending, setSending] = useState(false);
  const problems = state.problems ?? [];

  async function send() {
    setSending(true);
    await onAnswer({ step: "claims", answer: claims });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        İstemleri onayladığınız tanımlardan <strong>kelimelerini değiştirmeden</strong> kurdum ve numaraları ekledim. Son düzeltmeleri burada yapabilirsiniz.
      </p>
      {problems.length > 0 && (
        <div className="card stopped">
          <h2>{problems.length} uyarı</h2>
          <ul className="problem-list">{problems.map((problem) => <li key={problem}>{problem}</li>)}</ul>
        </div>
      )}
      {claims.map((claim, index) => (
        <label key={claim.number} className="field claim">
          <span>İstem {claim.number} · {claim.depends_on ? `bağımlı → ${claim.depends_on}` : "bağımsız"}</span>
          <textarea rows={Math.min(14, Math.max(3, Math.ceil(claim.text.length / 85)))} value={claim.text}
            onChange={(e) => setClaims((old) => old.map((item, i) => (i === index ? { ...item, text: e.target.value } : item)))} />
        </label>
      ))}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || claims.some((claim) => !claim.text.trim())} onClick={() => void send()}>
          İstemleri onayla, tarifname yaz
        </button>
      </footer>
    </section>
  );
}
